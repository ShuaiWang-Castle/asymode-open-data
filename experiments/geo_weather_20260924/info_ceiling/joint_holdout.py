"""J4 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): confirmation of the structural dependence (Proposition 16) on held-out years.
Marginals, residual pools and dependence parameters come from 2018-2022 only (joint_holdout_gbm.py: out-of-fold LightGBM on the
training years); every reading is on the 2023-2025 storms, predicted by the model fitted on all training years.
Arms, all with the same county marginals (each county's IND draws, reordered lag by lag for the template arms):
  IND   independent pool draws
  COP   J2's copula on the slowness rank
  SEP   static template (J3)
  STR   structural template (J3; Proposition 16)
  PERM  STR with the counties' locations permuted within each storm (same parameters; information-scrambled NULL)
Two scenario seeds (E2). Readings J4-a..f as registered; descriptive splits by regional burden; E6 = drop of the two storms with
the largest contribution to the gain.
  python joint_holdout.py smoke   smoke-mode predictions, few steps: shapes and checks only, no readings
  python joint_holdout.py         -> results/v1/info_ceiling/joint_holdout.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_dyn import profile  # noqa: E402
from joint_field import STEPS, boot_gain, boot_ratio, fit, pairs, regions, rows  # noqa: E402
from joint_gap import B, EVAL, MDRAW, NMIN, SEED, cover, crps, spread_skill  # noqa: E402
from joint_holdout_gbm import OUTH  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np, implied  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "COP", "SEP", "STR", "PERM")
SEEDS, TEST, MAIN = (0, 1), 5, (24, 48)
OUTJ4 = RES / "joint_holdout.json"


def rows_h(origin, smoke):
    """J2/J3 rows with the temporal-split predictions and folds (0-4 training out-of-fold, 5 test)."""
    R = rows(origin, False); z = np.load(OUTH(origin, smoke))
    if smoke:
        R = {k: (v[z["sel"]] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
    assert list(z["lags"]) == R["lags"] and z["pred"].shape == R["Y"].shape
    R["pred"], R["fold"] = z["pred"], z["fold"]
    jev = [R["lags"].index(L) for L in EVAL]; assert np.isfinite(R["pred"][:, jev]).all()
    return R


def strata_h(R):
    """Strata from training predictions; pools of training rows for the test strata; training normal scores (slowness, lags)."""
    Y, pred, fl, lags = R["Y"], R["pred"], R["fold"], R["lags"]; n = len(Y)
    jev = [lags.index(L) for L in EVAL]; j12 = lags.index(12); res = Y - pred
    tr, te = fl < TEST, fl == TEST; elig = np.isfinite(Y[:, jev]).all(1)
    slow = np.where(elig, np.nan_to_num(res[:, jev]).mean(1), np.nan)
    q = np.quantile(pred[tr, j12], [1 / 3, 2 / 3]); st = R["bcls"] * 3 + np.digitize(pred[:, j12], q)
    pools = {}
    for s in np.unique(st[te]):
        pool = np.flatnonzero(tr & elig & (st == s))
        if len(pool) == 0:
            pool = np.flatnonzero(tr & elig & (R["bcls"] == s // 3))
        pools[s] = pool[np.argsort(slow[pool], kind="stable")]
    zs, zl = np.full(n, np.nan), np.full((n, len(jev)), np.nan); jit = np.random.default_rng(SEED + 5).random((n, len(jev))) * 1e-12
    for s in np.unique(st[tr & elig]):
        m = np.flatnonzero(tr & elig & (st == s)); rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable")  # noqa: E731
        zs[m] = ndtri((rk(slow[m]) + 0.5) / len(m))
        for k, j in enumerate(jev):
            zl[m, k] = ndtri((rk(res[m, j] + jit[m, k]) + 0.5) / len(m))
    return elig, st, pools, zs, zl


def generate(R, st, pools, params, seed):
    """Residual draws [test rows, MDRAW, lags] per arm for the test storms."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te)); nl = len(jev)
    E = {a: np.empty((len(te), MDRAW, nl), np.float32) for a in ARMS}; base = SEED + seed
    for s in np.unique(g[te]):
        m = np.flatnonzero(g == s); assert (fl[m] == TEST).all(); p_ = pos[m]
        xi = np.random.default_rng([base, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1); Zc = xi
        if len(m) > 1:
            C = params["COP"]["a"] * np.exp(-d / params["COP"]["ell"]); np.fill_diagonal(C, 1.0); Zc = np.linalg.cholesky(C + 1e-9 * np.eye(len(m))) @ xi
        dr = {}
        for a, Z in (("IND", xi), ("COP", Zc)):
            Uu = ndtr(Z); dr[a] = np.empty((len(m), MDRAW), np.int64)
            for k, i in enumerate(m):
                pool = pools[st[i]]; dr[a][k] = pool[np.minimum((Uu[k] * len(pool)).astype(np.int64), len(pool) - 1)]
            assert (fl[dr[a]] < TEST).all()
            E[a][p_] = rj[dr[a]]
        srt = np.sort(rj[dr["IND"]], axis=1)
        rs = np.random.default_rng([base, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        perm = np.random.default_rng([base, int(s) % (2 ** 31), 5]).permutation(len(m)); dp = d[np.ix_(perm, perm)]
        for a, dd in (("SEP", d), ("STR", d), ("PERM", dp)):
            p = params["SEP" if a == "SEP" else "STR"]
            Lsp = np.linalg.cholesky(p["ss"] * np.exp(-dd / p["ell"]) + (p["sc"] + 1e-9) * np.eye(len(m)))
            if a == "SEP":
                S = np.repeat((Lsp @ Xi[:, :, 0])[:, :, None], nl, axis=2)
            else:
                S = np.einsum("ij,jmk,lk->iml", Lsp, Xi, np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
    return E, te, pos


def region_class(R, members, v):
    """Median burden class of each region's counties."""
    return np.array([int(np.median(R["bcls"][v[mm]])) for mm in members])


def one_lag(R, E, pos, te, L, rng_seed, extra=False):
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]
    v = te[np.isfinite(obs[te])]; y = obs[v]; st0 = R["stock"][v]; pv = pos[v]
    members, r_storm, pseudo, storms = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    res, rc, SS = {}, {}, {}
    for a in ARMS:
        S = np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]; SS[a] = S
        TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members])
        T0 = np.array([st0[mm].sum() for mm in members])
        r90, _ = cover(TS, TY); cr = crps(TS, TY); rcr = cr / np.maximum(T0, 1.0)
        PSm = [p for p in pseudo if p is not None]
        p90, _ = cover(np.array([S[p].sum(0) for p in PSm]), np.array([y[p].sum() for p in PSm]))
        rc[a] = dict(rcrps=ps(rcr), per_region=rcr)
        res[a] = dict(coverage90_region=float(r90.mean()), coverage90_pseudo=float(p90.mean()),
                      gap90_vs_pseudo=boot_ratio(ps(p90.astype(float), has_p), ps(np.ones(has_p.sum()), has_p),
                                                 ps(r90[has_p].astype(float), has_p), ps(np.ones(has_p.sum()), has_p), np.random.default_rng(rng_seed + 1)),
                      rcrps_region=float(rcr.mean()), spread_skill_region=spread_skill(TS, TY))
    pairs_ = (("STR", "IND"), ("STR", "SEP"), ("STR", "PERM"), ("STR", "COP"), ("SEP", "IND"), ("COP", "IND"), ("PERM", "IND"))
    gains = {f"{x}_vs_{y_}": boot_gain(rc[x]["rcrps"], rc[y_]["rcrps"], np.random.default_rng(rng_seed + 2)) for x, y_ in pairs_}
    out = dict(L=L, regions=len(members), pseudo_regions=int(has_p.sum()), storms=len(bs), arms=res, gains=gains)
    if extra:
        out["pair_correlation"] = profile(SS, y, members, np.random.default_rng(rng_seed + 3))
        cls = region_class(R, members, v); out["by_burden_class"] = {}
        for c in range(3):
            mk = cls == c
            if mk.sum() >= 30:
                bsc = np.unique(r_storm[mk]); bic = np.searchsorted(bsc, r_storm[mk])
                agg = lambda a: np.bincount(bic, rc[a]["per_region"][mk], minlength=len(bsc))  # noqa: E731
                out["by_burden_class"][str(c)] = dict(regions=int(mk.sum()), STR_vs_SEP=boot_gain(agg("STR"), agg("SEP"), np.random.default_rng(rng_seed + 4)),
                                                      STR_vs_IND=boot_gain(agg("STR"), agg("IND"), np.random.default_rng(rng_seed + 4)))
        out["drop_two_most_influential_storms"] = {}
        for x in ("IND", "SEP"):
            contrib = rc[x]["rcrps"] - rc["STR"]["rcrps"]; keep_s = np.ones(len(bs), bool); keep_s[np.argsort(-contrib, kind="stable")[:2]] = False
            out["drop_two_most_influential_storms"][f"STR_vs_{x}"] = dict(
                regions_dropped=int(np.isin(bi, np.flatnonzero(~keep_s)).sum()),
                gain=boot_gain(rc["STR"]["rcrps"][keep_s], rc[x]["rcrps"][keep_s], np.random.default_rng(rng_seed + 6)))
    return out


def observed_rise(R, E, pos, te, rng_seed):
    """E1 on the held-out years: same-region pair correlation of observed PIT normal scores (PIT within the IND draws, clipped and
    scaled as the scenarios), 48 h minus 6 h, on rows observed at all four lags; overall and by the region's median burden class
    (classes with >= 30 regions); storm-cluster bootstrap."""
    jev = [R["lags"].index(L) for L in EVAL]; v = te[np.isfinite(R["Y"][te][:, jev]).all(1)]; rng = np.random.default_rng(rng_seed)
    key = pd.MultiIndex.from_arrays([R["g"][v], R["cx"][v], R["cy"][v]]); rid, _ = pd.factorize(key)
    I, J, C = [], [], []
    for r in np.flatnonzero(np.bincount(rid) >= NMIN):
        mm = np.flatnonzero(rid == r); i, j = np.triu_indices(len(mm), 1); I.append(mm[i]); J.append(mm[j])
        C.append(np.full(len(i), int(np.median(R["bcls"][v][mm]))))
    I, J, C = np.concatenate(I), np.concatenate(J), np.concatenate(C); sg = R["g"][v][I]
    z = {}
    for L in (6, 48):
        k = EVAL.index(L); j = R["lags"].index(L)
        Sv = np.clip(R["pred"][v, j][:, None] + E["IND"][pos[v], :, k].astype(np.float64), 0, 1.5); yv = R["Y"][v, j]
        lo, eq = (Sv < yv[:, None]).sum(1), (Sv == yv[:, None]).sum(1)
        z[L] = ndtri((lo + rng.random(len(v)) * (eq + 1)) / (MDRAW + 1))

    def corr(S):
        n = S[5]; ma, mb = S[1] / n, S[2] / n
        return (S[0] / n - ma * mb) / np.sqrt((S[3] / n - ma ** 2) * (S[4] / n - mb ** 2))

    def block(mask):
        us, si = np.unique(sg[mask], return_inverse=True); st = {}
        for L in (6, 48):
            a, b = z[L][I[mask]], z[L][J[mask]]
            st[L] = np.stack([np.bincount(si, w, minlength=len(us)) for w in (a * b, a, b, a * a, b * b, np.ones_like(a))])
        pt = {L: float(corr(st[L].sum(1))) for L in (6, 48)}; d = np.empty(B)
        for t in range(B):
            kk = rng.integers(0, len(us), len(us)); d[t] = corr(st[48][:, kk].sum(1)) - corr(st[6][:, kk].sum(1))
        return dict(pairs=int(mask.sum()), storms=int(len(us)), rho6=pt[6], rho48=pt[48],
                    diff=[pt[48] - pt[6], float(np.quantile(d, .025)), float(np.quantile(d, .975))])
    out = block(np.ones(len(I), bool)); out["by_burden_class"] = {}
    for c in range(3):
        nreg = len({(int(R["g"][v][i]), int(R["cx"][v][i]), int(R["cy"][v][i])) for i in I[C == c]})
        if nreg >= 30:
            out["by_burden_class"][str(c)] = dict(regions=nreg, **block(C == c))
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J4)", "train_years": "2018-2022", "test_years": "2023-2025"}
    for origin in (0, 12):
        R = rows_h(origin, smoke); elig, st, pools, zs, zl = strata_h(R); tr = (R["fold"] < TEST) & elig
        pi, pj, dd = pairs(R, tr); steps = 30 if smoke else STEPS["COP"]; tsteps = 30 if smoke else T_STEPS
        cop, _ = fit("COP", zs, pi, pj, dd, None, dict(a=0.2, ell=100.0), steps)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        assert np.isfinite(zl[pi]).all() and np.isfinite(zl[pj]).all()
        params = {"COP": cop, "SEP": fit_template("SEP", zl, pi, pj, dd, tsteps), "STR": fit_template("STR", zl, pi, pj, dd, tsteps)}
        te_rows = int((R["fold"] == TEST).sum())
        if smoke:
            print(f"origin {origin}: training rows {int((R['fold'] < TEST).sum())} | test rows {te_rows} | fits finite"
                  f" {all(np.isfinite([v for k_, v in p.items() if k_ != 'nll']).all() for p in params.values())}", flush=True)
        else:
            print(f"origin {origin}: training rows {int((R['fold'] < TEST).sum())} | test rows {te_rows} | " + " | ".join(
                f"{a} " + json.dumps({k_: round(v, 3) for k_, v in params[a].items() if k_ != 'nll'}) for a in params), flush=True)
        res_o = dict(fits=params, implied={a: implied(params[a], a) for a in ("SEP", "STR")}, seeds={})
        for sd in SEEDS:
            E, te, pos = generate(R, st, pools, params, sd)
            if smoke:
                ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("SEP", "STR", "PERM"))
                print(f"  smoke seed {sd}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | template arms keep IND's draws {ok}"
                      f" | PERM differs from STR {float((E['PERM'] != E['STR']).mean()):.2f}", flush=True)
                r = one_lag(R, E, pos, te, 48, SEED, extra=True); o = observed_rise(R, E, pos, te, SEED)
                print("  smoke keys ok:", sorted(r) == sorted(["L", "regions", "pseudo_regions", "storms", "arms", "gains", "pair_correlation",
                                                               "by_burden_class", "drop_two_most_influential_storms"]), "| observed_rise keys", sorted(o),
                      "| burden classes", sorted(o["by_burden_class"]), flush=True)
                break
            lags = {f"L{L}": one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=(sd == 0)) for L in EVAL}
            res_o["seeds"][str(sd)] = lags
            if sd == 0:
                res_o["observed_rise_6_to_48"] = observed_rise(R, E, pos, te, SEED + 100 * origin + 7)
            print(f"  seed {sd}: " + " | ".join(f"L{L} " + json.dumps({k_: [round(100 * x, 2) for x in v] for k_, v in lags[f'L{L}']['gains'].items()
                                                                       if k_ in ('STR_vs_IND', 'STR_vs_SEP', 'STR_vs_PERM')}) for L in EVAL), flush=True)
            del E
        if smoke:
            continue
        out[f"origin_{origin}"] = res_o
        print(f"  observed rise 6 -> 48 h: {json.dumps(res_o['observed_rise_6_to_48'])}", flush=True)
        del R
    if smoke:
        return
    O = {o: out[f"origin_{o}"] for o in (0, 12)}
    G = lambda o, sd, L, k: O[o]["seeds"][str(sd)][f"L{L}"]["gains"][k]  # noqa: E731
    a_ = all(G(o, sd, L, "STR_vs_IND")[1] > 0 for o in (0, 12) for sd in SEEDS for L in MAIN)
    b_ = all(G(o, sd, 48, "STR_vs_SEP")[1] > 0 for o in (0, 12) for sd in SEEDS)
    c_ = all(G(o, sd, 48, "STR_vs_PERM")[1] > 0 for o in (0, 12) for sd in SEEDS)
    d_ = all(O[o]["observed_rise_6_to_48"]["diff"][1] > 0 for o in (0, 12))
    e_ = all(O[o]["seeds"]["0"]["L48"]["drop_two_most_influential_storms"][k]["gain"][0] > 0 for o in (0, 12) for k in ("STR_vs_IND", "STR_vs_SEP"))
    f_ = all(O[o]["fits"]["STR"]["theta"] < 2.0 and 0.2 <= O[o]["fits"]["STR"]["ss"] / (O[o]["fits"]["STR"]["ss"] + O[o]["fits"]["STR"]["sc"]) <= 0.6
             and 50.0 <= O[o]["fits"]["STR"]["ell"] <= 250.0 for o in (0, 12))
    out["decision"] = {"J4a_beats_independent_24_48h": bool(a_), "J4b_beats_static_template_48h": bool(b_),
                       "J4c_beats_permuted_locations_48h": bool(c_), "J4d_observed_dependence_rises_6_to_48h": bool(d_),
                       "J4e_survives_dropping_two_most_influential_storms": bool(e_), "J4f_structure_stable_out_of_time": bool(f_),
                       "established": bool(a_ and b_ and c_ and d_ and e_ and f_)}
    OUTJ4.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ4, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
