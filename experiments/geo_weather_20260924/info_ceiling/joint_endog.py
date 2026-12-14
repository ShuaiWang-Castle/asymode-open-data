"""J6 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): endogenous sharing (Proposition 16, item 4) as a non-stationary template, on J4's
split (marginals, pools and parameters from 2018-2022; readings on 2023-2025).
Under RK the log-scale coupling of county i to its neighbours sums to w_i kappa b_i / (1 + kappa b_i): zero without regional
burden, saturating in heavy events. To first order in the coupling C, delta_L = sum_s [I + (L - s) C] D zeta_s, so county-specific
shocks spread to neighbours as a shared random slope: their cross-covariance grows as L L' (not min(L, L')). The template adds
this endogenous part to J4's exogenous one,
  Cov(T_iL, T_jL') = (s_s K_ij + s_c delta_ij) G(L, L') + s_e sqrt(g_i g_j) K_ij H(L, L') + delta_ij delta_LL',
  K_ij = exp(-d_ij / ell),  g = b / (b + b_h),  H(L, L') = L L' / 48^2,
with b the county's regional burden (b150) at the peak. Six parameters (s_s, s_c, s_e, b_h, ell, theta), same composite likelihood.
Arms, all over the same county marginals (IND pool draws reordered lag by lag):
  IND    independent pool draws (J4)
  STR    J4's structural template (the established component; BASE)
  STRB   the endogenous-sharing template above
  STRBP  STRB fitted and generated with b permuted across all rows (information-scrambled NULL)
Two scenario seeds.
  python joint_endog.py smoke   smoke-mode predictions, few steps: shapes and checks only, no readings
  python joint_endog.py         -> results/v1/info_ceiling/joint_endog.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from cohort_kernel import data  # noqa: E402
from joint_dyn import profile  # noqa: E402
from joint_field import boot_gain, boot_ratio, pairs, regions  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from joint_holdout import TEST, rows_h, strata_h  # noqa: E402
from joint_holdout_gbm import OUTH  # noqa: E402
from joint_struct import PAIR_CAP, T_LR, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "STR", "STRB", "STRBP")
SEEDS = (0, 1)
B_INIT = dict(ss=0.2, se=0.3, sc=0.5, ell=100.0, theta=24.0, bh=0.02)
OUTJ6 = RES / "joint_endog.json"


def hmat_np():
    """Endogenous time kernel H(L, L') = L L' / 48^2 (first-order coupling = a shared random slope)."""
    h = np.array(EVAL, float) / EVAL[-1]
    return np.outer(h, h)


def fit_endog(z, b, pi, pj, dd, steps):
    """Pairwise Gaussian composite likelihood of the endogenous-sharing template (same pairs and terms as fit_template)."""
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(2)
    w = np.flatnonzero(np.isfinite(z).all(1))
    zw, zi, zj, bw, bi, bj, d = (torch.tensor(v, dtype=torch.float64) for v in (z[w], z[pi], z[pj], b[w], b[pi], b[pj], dd))
    p = {k: torch.tensor(np.log(v), dtype=torch.float64, requires_grad=True) for k, v in B_INIT.items()}
    Lg = torch.tensor(EVAL, dtype=torch.float64); lo, hi = torch.minimum(Lg[:, None], Lg[None, :]), torch.maximum(Lg[:, None], Lg[None, :])
    iu = torch.triu_indices(len(EVAL), len(EVAL), 1); opt = torch.optim.Adam(list(p.values()), lr=T_LR); hist = []
    Hm = torch.tensor(hmat_np(), dtype=torch.float64)

    def nll2(r, a, c):
        r = r.clamp(-0.999, 0.999)
        return 0.5 * torch.log1p(-r ** 2) + (a ** 2 - 2 * r * a * c + c ** 2) / (2 * (1 - r ** 2))
    for t in range(steps):
        ss, se, sc, ell, th, bh = (torch.exp(p[k]) for k in ("ss", "se", "sc", "ell", "theta", "bh"))
        G = 2 * th * lo - 2 * th ** 2 * (1 - torch.exp(-lo / th)) + th ** 2 * (1 - torch.exp(-lo / th)) * (1 - torch.exp(-(hi - lo) / th))
        G = G / G[-1, -1]; dG = torch.diagonal(G); dH = torch.diagonal(Hm)
        gw, gi, gj = bw / (bw + bh), bi / (bi + bh), bj / (bj + bh)
        Vw, Vi, Vj = ((ss + sc) * dG[None, :] + se * gg[:, None] * dH[None, :] + 1.0 for gg in (gw, gi, gj))
        cw = (ss + sc) * G[iu[0], iu[1]][None, :] + se * gw[:, None] * Hm[iu[0], iu[1]][None, :]
        tw = nll2(cw / torch.sqrt(Vw[:, iu[0]] * Vw[:, iu[1]]), zw[:, iu[0]], zw[:, iu[1]])
        K = torch.exp(-d / ell)
        cx = (ss * K)[:, None, None] * G[None, :, :] + (se * torch.sqrt(gi * gj + 1e-12) * K)[:, None, None] * Hm[None, :, :]   # b = 0 occurs
        tx = nll2(cx / torch.sqrt(Vi[:, :, None] * Vj[:, None, :]), zi[:, :, None], zj[:, None, :])
        nll = (tw.sum() + tx.sum()) / (tw.numel() + tx.numel())
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    out = {k: float(torch.exp(v.detach())) for k, v in p.items()}; out["nll"] = hist
    return out


def template_nll(kind, prm, z, b, pi, pj, dd):
    """Composite likelihood of fitted parameters on the given rows / pairs (STR: s_e = 0), for a like-for-like fit comparison."""
    if kind == "STR":
        prm = dict(ss=prm["ss"], se=0.0, sc=prm["sc"], ell=prm["ell"], theta=prm["theta"], bh=1.0)
    G, H = gmat_np(prm["theta"]), hmat_np(); dG, dH = np.diag(G), np.diag(H); iu = np.triu_indices(len(EVAL), 1)
    w = np.flatnonzero(np.isfinite(z).all(1)); g = lambda x: x / (x + prm["bh"])  # noqa: E731

    def nll2(r, a, c):
        r = np.clip(r, -0.999, 0.999)
        return 0.5 * np.log1p(-r ** 2) + (a ** 2 - 2 * r * a * c + c ** 2) / (2 * (1 - r ** 2))
    gw, gi, gj = g(b[w]), g(b[pi]), g(b[pj])
    Vw, Vi, Vj = ((prm["ss"] + prm["sc"]) * dG[None, :] + prm["se"] * gg[:, None] * dH[None, :] + 1.0 for gg in (gw, gi, gj))
    cw = (prm["ss"] + prm["sc"]) * G[iu][None, :] + prm["se"] * gw[:, None] * H[iu][None, :]
    tw = nll2(cw / np.sqrt(Vw[:, iu[0]] * Vw[:, iu[1]]), z[w][:, iu[0]], z[w][:, iu[1]])
    K = np.exp(-dd / prm["ell"])
    cx = (prm["ss"] * K)[:, None, None] * G[None] + (prm["se"] * np.sqrt(gi * gj) * K)[:, None, None] * H[None]
    tx = nll2(cx / np.sqrt(Vi[:, :, None] * Vj[:, None, :]), z[pi][:, :, None], z[pj][:, None, :])
    return float((tw.sum() + tx.sum()) / (tw.size + tx.size))


def generate(R, st, pools, params, bvals, seed):
    """Residual draws [test rows, MDRAW, lags] per arm for the test storms (IND pool draws; template arms reorder them)."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te)); nl = len(jev)
    E = {a: np.empty((len(te), MDRAW, nl), np.float32) for a in ARMS}; base = SEED + seed
    for s in np.unique(g[te]):
        m = np.flatnonzero(g == s); assert (fl[m] == TEST).all(); p_ = pos[m]
        xi = np.random.default_rng([base, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)); Uu = ndtr(xi)
        dr = np.empty((len(m), MDRAW), np.int64)
        for k, i in enumerate(m):
            pool = pools[st[i]]; dr[k] = pool[np.minimum((Uu[k] * len(pool)).astype(np.int64), len(pool) - 1)]
        assert (fl[dr] < TEST).all()
        E["IND"][p_] = rj[dr]; srt = np.sort(rj[dr], axis=1)
        rs = np.random.default_rng([base, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1)
        Xs = np.random.default_rng([base, int(s) % (2 ** 31), 7]).standard_normal((len(m), MDRAW)); hv = np.array(EVAL, float) / EVAL[-1]
        for a in ("STR", "STRB", "STRBP"):
            p = params[a]; Lg = np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)); K = np.exp(-d / p["ell"])
            Lsp = np.linalg.cholesky(p["ss"] * K + (p["sc"] + 1e-9) * np.eye(len(m)))
            S = np.einsum("ij,jmk,lk->iml", Lsp, Xi, Lg)
            if a != "STR":                                            # endogenous shared random slope
                gg = np.sqrt(bvals[a][m] / (bvals[a][m] + p["bh"]))
                Le = np.linalg.cholesky(p["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(len(m)))
                S = S + (Le @ Xs)[:, :, None] * hv[None, None, :]
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
    return E, te, pos


def one_lag(R, E, pos, te, L, rng_seed, extra=False):
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]
    v = te[np.isfinite(obs[te])]; y = obs[v]; st0 = R["stock"][v]; pv = pos[v]
    members, r_storm, pseudo, _ = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
    PSm = [p for p in pseudo if p is not None]; PY = np.array([y[p].sum() for p in PSm])
    res, rc, per, SS = {}, {}, {}, {}
    for a in ARMS:
        S = np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]; SS[a] = S
        TS = np.array([S[mm].sum(0) for mm in members]); r90, _ = cover(TS, TY); rcr = crps(TS, TY) / np.maximum(T0, 1.0)
        p90, _ = cover(np.array([S[p].sum(0) for p in PSm]), PY)
        rc[a] = ps(rcr); per[a] = rcr
        res[a] = dict(coverage90_region=float(r90.mean()), rcrps_region=float(rcr.mean()),
                      gap90_vs_pseudo=boot_ratio(ps(p90.astype(float), has_p), ps(np.ones(has_p.sum()), has_p),
                                                 ps(r90[has_p].astype(float), has_p), ps(np.ones(has_p.sum()), has_p), np.random.default_rng(rng_seed + 1)))
    gains = {f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], np.random.default_rng(rng_seed + 2))
             for x, y_ in (("STRB", "STR"), ("STRB", "STRBP"), ("STRB", "IND"), ("STR", "IND"), ("STRBP", "STR"))}
    out = dict(L=L, regions=len(members), storms=len(bs), arms=res, gains=gains)
    if extra:
        cls = np.array([int(np.median(R["bcls"][v[mm]])) for mm in members]); out["by_burden_class"] = {}
        for c in range(3):
            mk = cls == c
            if mk.sum() >= 30:
                bsc = np.unique(r_storm[mk]); bic = np.searchsorted(bsc, r_storm[mk])
                agg = lambda a: np.bincount(bic, per[a][mk], minlength=len(bsc))  # noqa: E731
                out["by_burden_class"][str(c)] = dict(
                    regions=int(mk.sum()), STRB_vs_STR=boot_gain(agg("STRB"), agg("STR"), np.random.default_rng(rng_seed + 4)),
                    pair_correlation=profile(SS, y, [members[q] for q in np.flatnonzero(mk)], np.random.default_rng(rng_seed + 5)))
        out["pair_correlation"] = profile(SS, y, members, np.random.default_rng(rng_seed + 3))
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J6)", "train_years": "2018-2022", "test_years": "2023-2025"}
    for origin in (0, 12):
        R = rows_h(origin, smoke); elig, st, pools, zs, zl = strata_h(R); tr = (R["fold"] < TEST) & elig
        b = data(origin, False)[0].b150.to_numpy(float)
        if smoke:
            b = b[np.load(OUTH(origin, True))["sel"]]
        assert len(b) == len(R["g"]) and np.isfinite(b).all()
        bperm = b[np.random.default_rng([SEED, 77, origin]).permutation(len(b))]
        pi, pj, dd = pairs(R, tr)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        assert np.isfinite(zl[pi]).all() and np.isfinite(zl[pj]).all()
        tsteps = 30 if smoke else T_STEPS
        params = {"STR": fit_template("STR", zl, pi, pj, dd, tsteps), "STRB": fit_endog(zl, b, pi, pj, dd, tsteps),
                  "STRBP": fit_endog(zl, bperm, pi, pj, dd, tsteps)}
        fitnll = {"STR": template_nll("STR", params["STR"], zl, b, pi, pj, dd), "STRB": template_nll("STRB", params["STRB"], zl, b, pi, pj, dd),
                  "STRBP": template_nll("STRBP", params["STRBP"], zl, bperm, pi, pj, dd)}
        bv = {"STRB": b, "STRBP": bperm}
        if smoke:
            print(f"origin {origin}: fits finite {all(np.isfinite([v for k_, v in p.items() if k_ != 'nll']).all() for p in params.values())}"
                  f" | training nll finite {all(np.isfinite(list(fitnll.values())))}", flush=True)
        else:
            print(f"origin {origin}: " + " | ".join(f"{a} " + json.dumps({k_: round(v, 4) for k_, v in params[a].items() if k_ != 'nll'}) for a in params)
                  + " | training nll " + json.dumps({a: round(v, 6) for a, v in fitnll.items()}), flush=True)
        res_o = dict(fits=params, training_nll=fitnll, seeds={})
        for sd in SEEDS:
            E, te, pos = generate(R, st, pools, params, bv, sd)
            if smoke:
                ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("STR", "STRB", "STRBP"))
                r = one_lag(R, E, pos, te, 48, SEED, extra=True)
                print(f"  smoke seed {sd}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | template arms keep IND's draws {ok}"
                      f" | STRB differs from STR {float((E['STRB'] != E['STR']).mean()):.2f} | keys {sorted(r)}", flush=True)
                break
            lags = {f"L{L}": one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=(sd == 0)) for L in EVAL}
            res_o["seeds"][str(sd)] = lags
            print(f"  seed {sd}: " + " | ".join(f"L{L} " + json.dumps({k_: [round(100 * x, 2) for x in v] for k_, v in lags[f'L{L}']['gains'].items()
                                                                       if k_ in ('STRB_vs_STR', 'STRB_vs_STRBP')}) for L in EVAL), flush=True)
            del E
        if not smoke:
            out[f"origin_{origin}"] = res_o
        del R
    if smoke:
        return
    G = lambda o, sd, k: out[f"origin_{o}"]["seeds"][str(sd)]["L48"]["gains"][k]  # noqa: E731
    a_ = all(G(o, sd, "STRB_vs_STR")[1] > 0 for o in (0, 12) for sd in SEEDS)
    b_ = all(G(o, sd, "STRB_vs_STRBP")[1] > 0 for o in (0, 12) for sd in SEEDS)
    out["decision"] = {"J6a_beats_stationary_template_48h": bool(a_), "J6b_beats_permuted_burden_48h": bool(b_), "established": bool(a_ and b_)}
    OUTJ6.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ6, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
