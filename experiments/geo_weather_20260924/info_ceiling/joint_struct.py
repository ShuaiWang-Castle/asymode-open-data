"""J3 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): structural generator. Same rows, marginals, regions, pseudo-regions, metrics and
bootstrap as J2 / J2r. The dependence template is the linearized stochastic AsymODE restoration flow: each county's restoration
clock runs at rate exp(eta_i(t)), eta_i(t) = s_s F(x_i, t) + s_c E_i(t), F a spatial field (corr exp(-d / ell)), F and E
Ornstein-Uhlenbeck in time (time scale theta); the template at lag L is the clock shift int_0^L eta_i dt plus unit white noise
(new outages, reporting):
  Cov(T_iL, T_jL') = (s_s^2 K_ij + s_c^2 delta_ij) G(L, L') + delta_ij delta_LL',  G(L, L') = int_0^L int_0^L' exp(-|t - t'| / theta)
(G scaled to G(48, 48) = 1). Scenarios reorder each county's IND residual draws lag by lag by the template ranks (ensemble copula
coupling), so SEP and STR keep IND's draws exactly at every county and lag.
  IND  independent (= J1, J2, J2r)
  COP  J2's stationary copula on the slowness rank (reproduces J2)
  SEP  static template, G = 1 (a rate shock that does not accumulate), same reordering and fitting
  STR  structural template above
Parameters: pairwise Gaussian composite likelihood of training-fold normal scores (rank of each residual within its pool, lag by
lag) over same-county lag pairs and within-storm county pairs <= 300 km at all lag combinations (at most PAIR_CAP county pairs
per fold). No forecasting model is trained.
  python joint_struct.py smoke   first 300 storms, few steps: shapes and checks only, no readings
  python joint_struct.py         -> results/v1/info_ceiling/joint_struct.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_dyn import profile  # noqa: E402
from joint_field import GAP_MAX, STEPS, boot_gain, boot_ratio, fit, pairs, regions, rows, strata  # noqa: E402
from joint_gap import EVAL, MAIN_L, MDRAW, SEED, cover, crps, spread_skill  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "COP", "SEP", "STR")
PAIR_CAP, T_STEPS, T_LR = 300_000, 300, 0.05
T_INIT = dict(ss=0.3, sc=0.5, ell=100.0, theta=24.0)
OUTS = RES / "joint_struct.json"


def gmat_np(theta):
    L = np.array(EVAL, float); lo, hi = np.minimum.outer(L, L), np.maximum.outer(L, L)
    G = 2 * theta * lo - 2 * theta ** 2 * (1 - np.exp(-lo / theta)) + theta ** 2 * (1 - np.exp(-lo / theta)) * (1 - np.exp(-(hi - lo) / theta))
    return G / G[-1, -1]


def lag_scores(R, elig):
    """Per fold: normal scores [rows, lags] of each training residual within its (fold, stratum) pool, lag by lag."""
    Y, pred, fl, lags = R["Y"], R["pred"], R["fold"], R["lags"]
    jev = [lags.index(L) for L in EVAL]; j12 = lags.index(12); res = Y - pred
    jit = np.random.default_rng(SEED + 5).random((len(Y), len(jev))) * 1e-12; zl = {}
    for f in np.unique(fl):
        tr = fl != f
        q = np.quantile(pred[tr, j12], [1 / 3, 2 / 3]); st = R["bcls"] * 3 + np.digitize(pred[:, j12], q)
        z = np.full((len(Y), len(jev)), np.nan)
        for s in np.unique(st[tr & elig]):
            m = np.flatnonzero(tr & elig & (st == s))
            for k, j in enumerate(jev):
                r = np.argsort(np.argsort(res[m, j] + jit[m, k], kind="stable"), kind="stable"); z[m, k] = ndtri((r + 0.5) / len(m))
        zl[f] = z
    return zl


def fit_template(kind, z, pi, pj, dd, steps):
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(2)
    w = np.flatnonzero(np.isfinite(z).all(1))
    zw, zi, zj = (torch.tensor(v, dtype=torch.float64) for v in (z[w], z[pi], z[pj])); d = torch.tensor(dd, dtype=torch.float64)
    p = {k: torch.tensor(np.log(v), dtype=torch.float64, requires_grad=True) for k, v in T_INIT.items() if kind == "STR" or k != "theta"}
    Lg = torch.tensor(EVAL, dtype=torch.float64); lo, hi = torch.minimum(Lg[:, None], Lg[None, :]), torch.maximum(Lg[:, None], Lg[None, :])
    iu = torch.triu_indices(len(EVAL), len(EVAL), 1); opt = torch.optim.Adam(list(p.values()), lr=T_LR); hist = []

    def nll2(r, a, b):
        r = r.clamp(-0.999, 0.999)
        return 0.5 * torch.log1p(-r ** 2) + (a ** 2 - 2 * r * a * b + b ** 2) / (2 * (1 - r ** 2))
    for t in range(steps):
        ss, sc, ell = torch.exp(p["ss"]), torch.exp(p["sc"]), torch.exp(p["ell"])
        if kind == "STR":
            th = torch.exp(p["theta"])
            G = 2 * th * lo - 2 * th ** 2 * (1 - torch.exp(-lo / th)) + th ** 2 * (1 - torch.exp(-lo / th)) * (1 - torch.exp(-(hi - lo) / th))
            G = G / G[-1, -1]
        else:
            G = torch.ones(len(EVAL), len(EVAL), dtype=torch.float64)
        V = (ss + sc) * torch.diagonal(G) + 1.0; sq = torch.sqrt(V[:, None] * V[None, :])
        tw = nll2(((ss + sc) * G / sq)[iu[0], iu[1]][None, :], zw[:, iu[0]], zw[:, iu[1]])
        tx = nll2((ss * G / sq)[None, :, :] * torch.exp(-d / ell)[:, None, None], zi[:, :, None], zj[:, None, :])
        nll = (tw.sum() + tx.sum()) / (tw.numel() + tx.numel())
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    out = {k: float(torch.exp(v.detach())) for k, v in p.items()}; out["nll"] = hist
    return out


def implied(p, kind, d=60.0):
    """Template correlations: same-county lag correlations and county-pair correlation at distance d, by lag."""
    G = gmat_np(p["theta"]) if kind == "STR" else np.ones((len(EVAL), len(EVAL)))
    V = (p["ss"] + p["sc"]) * np.diag(G) + 1.0; sq = np.sqrt(np.outer(V, V))
    return dict(same_county=((p["ss"] + p["sc"]) * G / sq).round(3).tolist(), pair_at_60km=(p["ss"] * np.exp(-d / p["ell"]) * np.diag(G) / V).round(3).tolist())


def base_draws(R, sid, pools, params):
    """IND and COP pool rows [rows, MDRAW], exactly as J2 (same random numbers)."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; n = len(g); DR = {a: np.full((n, MDRAW), -1, np.int32) for a in ("IND", "COP")}
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); assert (fl[m] == f).all()
        xi = np.random.default_rng([SEED, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)); Zc = xi
        if len(m) > 1:
            C = params[f]["COP"]["a"] * np.exp(-np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1) / params[f]["COP"]["ell"])
            np.fill_diagonal(C, 1.0); Zc = np.linalg.cholesky(C + 1e-9 * np.eye(len(m))) @ xi
        for a, Z in (("IND", xi), ("COP", Zc)):
            Uu = ndtr(Z)
            for k, i in enumerate(m):
                pool = pools[(f, sid[i])]; DR[a][i] = pool[np.minimum((Uu[k] * len(pool)).astype(np.int64), len(pool) - 1)]
    for a in DR:
        assert (DR[a] >= 0).all() and (fl[DR[a]] != fl[:, None]).all()
    return DR


def reorder(R, DR, params):
    """SEP and STR residual draws [rows, MDRAW, lags]: IND's draws reordered lag by lag by the template ranks."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]
    E = {a: np.empty((len(g), MDRAW, len(jev)), np.float32) for a in ("SEP", "STR")}; nl = len(jev)
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]])
        srt = np.sort(rj[DR["IND"][m]], axis=1)
        rs = np.random.default_rng([SEED, int(s) % (2 ** 31), 3])
        Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1)
        for a in ("SEP", "STR"):
            p = params[f][a]
            Lsp = np.linalg.cholesky(p["ss"] * np.exp(-d / p["ell"]) + (p["sc"] + 1e-9) * np.eye(len(m)))
            if a == "STR":
                S = np.einsum("ij,jmk,lk->iml", Lsp, Xi, np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
            else:
                S = np.repeat((Lsp @ Xi[:, :, 0])[:, :, None], nl, axis=2)
            rk = np.argsort(np.argsort(S + Nu, axis=1), axis=1); E[a][m] = np.take_along_axis(srt, rk, axis=1)
    return E


def scenarios(origin, smoke):
    """Rows, residual draws per arm [rows, MDRAW, lags] (float32), fitted parameters (also used by D1, joint_decision.py)."""
    R = rows(origin, smoke); slow, elig, sid, pools, zs = strata(R); zl = lag_scores(R, elig)
    params = {}; steps = 30 if smoke else STEPS["COP"]; tsteps = 30 if smoke else T_STEPS
    for f in np.unique(R["fold"]):
        pi, pj, dd = pairs(R, (R["fold"] != f) & elig)
        cop, _ = fit("COP", zs[f], pi, pj, dd, None, dict(a=0.2, ell=100.0), steps)
        if len(pi) > PAIR_CAP:
            k = np.sort(np.random.default_rng([SEED, int(f)]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[k], pj[k], dd[k]
        assert np.isfinite(zl[f][pi]).all() and np.isfinite(zl[f][pj]).all()
        sep, st_ = fit_template("SEP", zl[f], pi, pj, dd, tsteps), fit_template("STR", zl[f], pi, pj, dd, tsteps)
        params[f] = {"COP": cop, "SEP": sep, "STR": st_, "pairs_template": int(len(pi))}
        if smoke:
            print(f"origin {origin} fold {f}: template pairs {len(pi)} | fits finite"
                  f" {all(np.isfinite([v for k_, v in p.items() if k_ != 'nll']).all() for p in (cop, sep, st_))}", flush=True)
        else:
            print(f"origin {origin} fold {f}: COP a {cop['a']:.3f} ell {cop['ell']:.0f} | SEP {json.dumps({k_: round(v, 3) for k_, v in sep.items() if k_ != 'nll'})}"
                  f" | STR {json.dumps({k_: round(v, 3) for k_, v in st_.items() if k_ != 'nll'})}", flush=True)
    DR = base_draws(R, sid, pools, params); E = reorder(R, DR, params)
    rj = (R["Y"] - R["pred"])[:, [R["lags"].index(L) for L in EVAL]]
    for a in ("IND", "COP"):
        E[a] = rj[DR[a]].astype(np.float32)
    return R, E, params, DR


def one_lag(R, E, L, rng_seed):
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = np.flatnonzero(np.isfinite(obs)); y = obs[v]; st0 = R["stock"][v]
    members, r_storm, pseudo, storms = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    res, rc, SS = {}, {}, {}
    mem = np.zeros(len(v), bool)
    for mm in members:
        mem[mm] = True
    for a in ARMS:
        S = np.clip(R["pred"][v, j][:, None] + E[a][v, :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]; SS[a] = S
        c90, c50 = cover(S, y)
        TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members])
        T0 = np.array([st0[mm].sum() for mm in members])
        r90, r50 = cover(TS, TY); cr = crps(TS, TY); rcr = cr / np.maximum(T0, 1.0)
        PSm = [p for p in pseudo if p is not None]
        PS = np.array([S[p].sum(0) for p in PSm]); PY = np.array([y[p].sum() for p in PSm]); p90, p50 = cover(PS, PY)
        STS = np.array([S[mm].sum(0) for mm in storms]); STY = np.array([y[mm].sum() for mm in storms]); s90, s50 = cover(STS, STY)
        rc[a] = dict(rcrps=ps(rcr), acrps=ps(cr))
        res[a] = dict(
            coverage90=dict(county_members=float(c90[mem].mean()), region=float(r90.mean()), region_paired=float(r90[has_p].mean()),
                            pseudo=float(p90.mean()), storm=float(s90.mean())),
            coverage50=dict(county_members=float(c50[mem].mean()), region=float(r50.mean()), pseudo=float(p50.mean()), storm=float(s50.mean())),
            gap90_vs_pseudo=boot_ratio(ps(p90.astype(float), has_p), ps(np.ones(has_p.sum()), has_p),
                                       ps(r90[has_p].astype(float), has_p), ps(np.ones(has_p.sum()), has_p), np.random.default_rng(rng_seed + 1)),
            rcrps_region=float(rcr.mean()), acrps_region=float(cr.mean()), acrps_storm=float(crps(STS, STY).mean()),
            spread_skill=dict(region=spread_skill(TS, TY), storm=spread_skill(STS, STY)))
    gains = {}
    for x, y_ in (("STR", "IND"), ("STR", "COP"), ("STR", "SEP"), ("SEP", "IND"), ("COP", "IND")):
        gains[f"{x}_vs_{y_}"] = dict(rcrps=boot_gain(rc[x]["rcrps"], rc[y_]["rcrps"], np.random.default_rng(rng_seed + 2)),
                                     acrps=boot_gain(rc[x]["acrps"], rc[y_]["acrps"], np.random.default_rng(rng_seed + 2)))
    return dict(L=L, regions=len(members), pseudo_regions=int(has_p.sum()), storm_totals=len(storms), arms=res, gains=gains,
                pair_correlation=profile(SS, y, members, np.random.default_rng(rng_seed + 3)))


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J3)", "pair_cap": PAIR_CAP}
    for origin in (0, 12):
        R, E, params, DR = scenarios(origin, smoke)
        if smoke:
            base = np.sort((R["Y"] - R["pred"])[:, [R["lags"].index(L) for L in EVAL]][DR["IND"]].astype(np.float32), axis=1)
            for a in ARMS:
                same = bool(np.array_equal(np.sort(E[a], axis=1), base)) if a != "COP" else None
                print(f"  smoke {a}: finite {bool(np.isfinite(E[a]).all())} | draws equal IND's at every county and lag {same}"
                      f" | positions changed vs IND {float((E[a] != E['IND']).mean()):.2f}", flush=True)
            r = one_lag(R, E, MAIN_L, SEED)
            print("  smoke one_lag keys ok:", sorted(r["pair_correlation"]) == sorted(["pairs", "observed", *ARMS]), flush=True)
            continue
        out[f"origin_{origin}"] = dict(
            fits={str(f): params[f] for f in params},
            implied={str(f): {a: implied(params[f][a], a) for a in ("SEP", "STR")} for f in params},
            lags={f"L{L}": one_lag(R, E, L, SEED + 100 * origin + L) for L in EVAL})
        m = out[f"origin_{origin}"]["lags"][f"L{MAIN_L}"]
        print(f"  L={MAIN_L}: gains {json.dumps({k: v['rcrps'] for k, v in m['gains'].items()})}", flush=True)
        print("  gap vs pseudo:", {a: m["arms"][a]["gap90_vs_pseudo"] for a in ARMS}, flush=True)
        for L in EVAL:
            print(f"  pair correlation L{L}:", out[f"origin_{origin}"]["lags"][f"L{L}"]["pair_correlation"], flush=True)
        del R, E, DR
    if smoke:
        return
    m = {o: out[f"origin_{o}"]["lags"][f"L{MAIN_L}"] for o in (0, 12)}
    a_ = all(m[o]["gains"]["STR_vs_IND"]["rcrps"][1] > 0 and m[o]["arms"]["STR"]["gap90_vs_pseudo"][0] < GAP_MAX for o in (0, 12))
    b_ = all(m[o]["gains"]["STR_vs_COP"]["rcrps"][1] > 0 for o in (0, 12))
    c_ = all(m[o]["gains"]["STR_vs_SEP"]["rcrps"][1] > 0 for o in (0, 12))
    out["decision"] = {"J3a_structural_layer": bool(a_), "J3b_beats_static_copula": bool(b_), "J3c_accumulation_beats_static_template": bool(c_),
                       "next": "run D1 with STR" if a_ else "report to PI"}
    OUTS.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTS, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
