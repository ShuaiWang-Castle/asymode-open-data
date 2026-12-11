"""Main-table direct baselines for the 90% restoration time (notes/MAIN_TABLE_BASELINES_SCOPE_20261211_ZH.md, registered
before computing): LightGBM with the L1 objective and AFT survival models (log-normal / log-logistic / Weibull; hourly
interval censoring, right-censored beyond 48 h), each without and with the regional burden, pooled over the four
origins, inputs and settings chosen by nested CV (outer: the event folds; inner: 4 folds by storm family).

    python baselines.py fit            -> evidence_cache/base_<model>.npy + results/v1/info_ceiling/baselines_fit.json
    python baselines.py compare 0      -> preview against RKM seed 0 (no reading)
    python baselines.py compare 0 1 2  -> the registered comparison (RKM averaged over seeds 0-2) -> baselines_main.json
"""
from __future__ import annotations

import json
import sys

import lightgbm  # noqa: F401  (must load before torch: two OpenMP runtimes crash on macOS when torch comes first)
import numpy as np

from evidence import BCUTS, CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, tables
from post_onset import b_block
from probe import OUT, folds

SEED = 20261211
GBM_GRID = [(nl, md) for nl in (4, 8, 16) for md in (10, 30, 60)]
GBM_ROUNDS = (50, 100, 200, 400)
AFT_DISTS = ("lognormal", "loglogistic", "weibull")
AFT_LAMBDAS = (0.01, 0.1, 1.0, 10.0)
SETS = {"none": (("S",), ("S", "H"), ("S", "H", "W")), "burden": (("S", "B"), ("S", "B", "H"), ("S", "B", "H", "W"))}


def features(ctx):
    """Pooled (4n) feature blocks: S (size, customers, regime, month, origin), B (burden rings), H (history), W (weather)."""
    import screen
    s, F0, n = ctx["s"], ctx["F0"], ctx["n"]
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    cols = list(s["Bcols"].astype(str)); blk = {k: [] for k in "SBHW"}
    for j, d in enumerate(ORIGINS):
        hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool))
        Bn = b_block(s, hist).astype(float); y0 = ctx["org"][j]["y0"]
        oh = np.zeros((n, 4)); oh[:, j] = 1
        blk["S"].append(np.column_stack([y0, np.log(np.clip(y0, 1e-4, None)), Bn[:, [cols.index(c) for c in ("log_cust", "reg_tropical", "reg_winter",
                                         "reg_synoptic_wind", "reg_convective", "reg_heavy_rain", "month_sin", "month_cos")]], oh]))
        blk["B"].append(np.log1p(100.0 * np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float))))
        blk["H"].append(Bn[:, [cols.index(c) for c in ("prefix_p_max_prefix", "prefix_p_mean_66_71", "prefix_p_trend_65_71", "prefix_prefix_active_share")]])
        wl = []
        for L in (24, 48):
            seg = Wh[:, d:d + L]
            wl += [seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1), np.log1p(np.clip(seg[:, :, wc.index("gust_excess_energy")].max(1), 0, None)),
                   np.log1p(np.clip(seg[:, :, wc.index("precip")].sum(1), 0, None)), np.log1p(np.clip(seg[:, :, wc.index("snowfall")].sum(1), 0, None)),
                   seg[:, :, wc.index("t2m_c")].min(1)]
        blk["W"].append(np.column_stack(wl))
    return {k: np.concatenate(v).astype(float) for k, v in blk.items()}


def design(blk, groups):
    return np.column_stack([blk[g] for g in groups])


# ---------------------------------------------------------------- LightGBM, L1 objective
def gbm_fit_predict(Xtr, Ttr, wtr, Xte, nl, md):
    import lightgbm as lgb
    p = dict(objective="l1", learning_rate=0.05, num_leaves=nl, min_data_in_leaf=md, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=1.0, seed=SEED, num_threads=2, verbose=-1)
    bst = lgb.train(p, lgb.Dataset(Xtr, Ttr, weight=wtr), max(GBM_ROUNDS))
    return {r: np.clip(np.rint(bst.predict(Xte, num_iteration=r)), 1, 49) for r in GBM_ROUNDS}   # median of an hourly target, nearest hour


# ---------------------------------------------------------------- AFT with hourly interval censoring
def _logS_logh(z, dist):
    """log survival and log hazard of the standard error distribution (numpy; torch is not used here because LightGBM and
    torch carry separate OpenMP runtimes that crash in one process on macOS)."""
    from scipy.special import log_ndtr
    if dist == "lognormal":
        lS = log_ndtr(-z); return lS, -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - lS
    if dist == "loglogistic":
        return -np.logaddexp(0.0, z), -np.logaddexp(0.0, -z)
    ez = np.exp(np.minimum(z, 50.0)); return -ez, z                  # weibull: standard minimum-extreme-value error


def _log1mexp(x):
    x = np.minimum(x, -1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):          # np.where evaluates both branches
        return np.where(x > -0.6931, np.log(-np.expm1(x)), np.log1p(-np.exp(x)))


def aft_nll(p, X, T, wn, dist, lam):
    """Weight-normalised mean negative log-likelihood + 0.01 lambda |b|^2 and its gradient. T in 1..48 is observed in
    (T-1, T]; T = 49 means T* > 48."""
    mu = p[0] + X @ p[1:-1]; sg = np.exp(p[-1]); cen = T >= 49; first = T <= 1
    zb = (np.log(np.minimum(T, 48.0)) - mu) / sg; za = (np.log(np.clip(T - 1.0, 1e-12, None)) - mu) / sg
    lSb, lhb = _logS_logh(zb, dist); lSa, lha = _logS_logh(za, dist)
    lSa = np.where(first, 0.0, lSa); lfa = np.where(first, -np.inf, lSa + lha); lfb = lSb + lhb
    lL = lSa + _log1mexp(lSb - lSa)                                   # log(S(za) - S(zb))
    ll = np.where(cen, lSb, lL)
    ra, rb = np.exp(lfa - lL), np.exp(lfb - lL)                        # f(za)/L, f(zb)/L
    hb = np.exp(lhb)
    dmu = np.where(cen, hb / sg, (ra - rb) / sg)                       # d ll / d mu
    ds = np.where(cen, hb * zb, np.where(first, 0.0, ra * np.where(first, 0.0, za)) - rb * zb)   # d ll / d log sigma
    beta = p[1:-1]
    f = -float(np.sum(wn * ll)) + 0.01 * lam * float(beta @ beta)
    g = np.concatenate([[-np.sum(wn * dmu)], -(X.T @ (wn * dmu)) + 0.02 * lam * beta, [-np.sum(wn * ds)]])
    return f, g


def aft_fit(X, T, w, dist, lam):
    """Weighted MLE of log T* = b0 + X b + sigma e (scipy L-BFGS-B with the analytic gradient)."""
    from scipy.optimize import minimize
    p0 = np.zeros(X.shape[1] + 2); p0[0] = float(np.average(np.log(np.minimum(T, 48.0)), weights=w))
    r = minimize(aft_nll, p0, args=(X, T, w / w.sum(), dist, lam), jac=True, method="L-BFGS-B", options=dict(maxiter=2000))
    return r.x, bool(r.success)


def aft_predict(p, X, dist):
    mu = p[0] + X @ p[1:-1]; sg = np.exp(p[-1])
    med = mu + (sg * np.log(np.log(2.0)) if dist == "weibull" else 0.0)
    return np.clip(np.ceil(np.exp(np.minimum(med, 10.0)) - 1e-9), 1, 49)


def standardise(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-9] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


# ---------------------------------------------------------------- nested CV
def inner_splits(units_tr, fam_u, k_outer):
    """4 inner folds over the training units, by storm family (families balanced by unit count, fixed seed)."""
    fams = np.unique(fam_u[units_tr]); rng = np.random.default_rng(SEED + k_outer); rng.shuffle(fams)
    size = {f: int((fam_u[units_tr] == f).sum()) for f in fams}; load = np.zeros(4); grp = {}
    for f in sorted(fams, key=lambda f: -size[f]):
        g = int(np.argmin(load)); grp[f] = g; load[g] += size[f]
    return np.array([grp[f] for f in fam_u[units_tr]])


def wmae(pred, T, w):
    return float(np.sum(w * np.abs(pred - T)) / np.sum(w))


def fit() -> None:
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W4 = ctx["W4"]; fam_u = ctx["fam"]
    blk = features(ctx); U4 = np.tile(np.arange(n), 4)
    print("features", {k: v.shape for k, v in blk.items()}, flush=True)
    out = {f"{m}_{c}": np.full(4 * n, np.nan) for m in ("GBM", "AFT") for c in SETS}; chosen = {k: {} for k in out}
    for k, dev, held in folds():
        tr_u = np.isin(U4, dev) & SEL; te = np.isin(U4, held) & SEL
        g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, k); g4 = g_u[U4]
        for c, sets in SETS.items():
            # LightGBM: inner MAE for every (inputs, leaves, min leaf, rounds)
            sc = {}
            for si, gs in enumerate(sets):
                X = design(blk, gs)
                for nl, md in GBM_GRID:
                    err = {r: [0.0, 0.0] for r in GBM_ROUNDS}
                    for gi in range(4):
                        a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                        P = gbm_fit_predict(X[a], To[a], W4[a], X[b], nl, md)
                        for r in GBM_ROUNDS:
                            err[r][0] += float(np.sum(W4[b] * np.abs(P[r] - To[b]))); err[r][1] += float(W4[b].sum())
                    for r in GBM_ROUNDS:
                        sc[(si, nl, md, r)] = err[r][0] / err[r][1]
            print(f"  fold {k} {c}: LightGBM grid done", flush=True)
            best = min(sc, key=sc.get); si, nl, md, r = best; X = design(blk, sets[si])
            out[f"GBM_{c}"][te] = gbm_fit_predict(X[tr_u], To[tr_u], W4[tr_u], X[te], nl, md)[r]
            chosen[f"GBM_{c}"][f"fold{k}"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r, "inner_mae_w": sc[best]}
            # AFT: inner MAE for every (inputs, distribution, lambda)
            sc = {}; conv = 0; tot = 0
            for si, gs in enumerate(sets):
                X = design(blk, gs)
                for dist in AFT_DISTS:
                    for lam in AFT_LAMBDAS:
                        e0 = e1 = 0.0
                        for gi in range(4):
                            a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                            Xa, Xb = standardise(X[a], X[b]); p, ok = aft_fit(Xa, To[a], W4[a], dist, lam); conv += ok; tot += 1
                            e0 += float(np.sum(W4[b] * np.abs(aft_predict(p, Xb, dist) - To[b]))); e1 += float(W4[b].sum())
                        sc[(si, dist, lam)] = e0 / e1
            best = min(sc, key=sc.get); si, dist, lam = best; X = design(blk, sets[si])
            Xa, Xb = standardise(X[tr_u], X[te]); p, ok = aft_fit(Xa, To[tr_u], W4[tr_u], dist, lam)
            out[f"AFT_{c}"][te] = aft_predict(p, Xb, dist)
            chosen[f"AFT_{c}"][f"fold{k}"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "inner_mae_w": sc[best],
                                              "converged_inner": f"{conv}/{tot}", "converged_final": ok}
            print(f"fold {k} {c}: GBM {chosen[f'GBM_{c}'][f'fold{k}']} | AFT {chosen[f'AFT_{c}'][f'fold{k}']}", flush=True)
    CACHE.mkdir(exist_ok=True)
    for m, v in out.items():
        np.save(CACHE / f"base_{m}.npy", v)
    (RES / "baselines_fit.json").write_text(json.dumps({"chosen": chosen, "rows_predicted": {m: int(np.isfinite(v).sum()) for m, v in out.items()}}, indent=1) + "\n")


def compare(*seeds) -> None:
    seeds = seeds or ("0",); final = tuple(seeds) == ("0", "1", "2")
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; w = ctx["w"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    T = {"EMP0": [], "EMPm": [], "EMPb": []}
    for o in ctx["org"]:
        bc = np.digitize(np.nan_to_num(zb["rings"][:, c0 + o["d"] - 1, 1].astype(float)), BCUTS)
        rc = np.unique(ctx["reg"], return_inverse=True)[1]
        T["EMP0"].append(tables(o["To"], o["y0"], o["sel"], None, w)); T["EMPb"].append(tables(o["To"], o["y0"], o["sel"], bc, w))
        T["EMPm"].append(tables(o["To"], o["y0"], o["sel"], rc, w, ncls=5))
    T = {k: np.concatenate(v) for k, v in T.items()}
    for m in ("GBM_none", "GBM_burden", "AFT_none", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    for a in ("hostM", "RKM"):
        for sd in seeds:
            T[f"{a}_s{sd}"] = ode(ctx, a, sd)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    for a in ("hostM", "RKM"):
        AE[a] = np.mean([AE[f"{a}_s{sd}"] for sd in seeds], 0)
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    base = ("GBM_none", "GBM_burden", "AFT_none", "AFT_burden", "EMPb")
    res = {"seeds": list(seeds), "final": final, "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in ("EMP0", "EMPm", "EMPb", "GBM_none", "GBM_burden", "AFT_none", "AFT_burden", "hostM", "RKM")},
           "RKM_vs": {b: both("RKM", b) for b in base}, "hostM_vs": {b: both("hostM", b) for b in base},
           "burden_in_direct": {m: both(f"{m}_burden", f"{m}_none") for m in ("GBM", "AFT")}}
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res["reading"] = {b: lab(res["RKM_vs"][b]["weighted"]) for b in base}
    res["model_sufficient"] = all(r != "direct model more accurate" for r in res["reading"].values())
    # descriptive (added before any comparison was run): the 2109 model at its own training origin (+48 h only)
    from evidence import t90_of
    from post_onset import collect
    j48 = ORIGINS.index(48); n = ctx["n"]; Tz = np.full(4 * n, np.nan)
    Tz[j48 * n:(j48 + 1) * n] = t90_of(collect("v1r48_zhu_s0", n)[0], ctx["org"][j48]["y0"])
    AE["Zhu"] = np.abs(Tz - To); oz = ok & (ctx["O4"] == j48) & ~np.isnan(Tz)
    res["zhu_48"] = {"rows": int(oz.sum()), "mae_h": {k: {"w": mae(AE[k], oz, W), "u": mae(AE[k], oz, U)} for k in ("Zhu", "EMPb", "GBM_burden", "AFT_burden", "hostM", "RKM")},
                     "RKM_vs_Zhu": {"weighted": ci(AE["RKM"], AE["Zhu"], oz, ctx), "unweighted": ci(AE["RKM"], AE["Zhu"], oz, ctx_u)}}
    print("rows", res["rows"], "| RKM seeds", seeds, "(registered)" if final else "(preview, no reading)")
    print(f"  +48 h only ({res['zhu_48']['rows']} rows): " + ", ".join(f"{k} {v['w']:.2f}/{v['u']:.2f}" for k, v in res["zhu_48"]["mae_h"].items())
          + f" | RKM vs Zhu w {fmt(res['zhu_48']['RKM_vs_Zhu']['weighted'])}")
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    for b in base:
        print(f"  RKM vs {b}: w {fmt(res['RKM_vs'][b]['weighted'])} u {fmt(res['RKM_vs'][b]['unweighted'])} | hostM vs {b}: w {fmt(res['hostM_vs'][b]['weighted'])}")
    for m, v in res["burden_in_direct"].items():
        print(f"  {m} with vs without burden: w {fmt(v['weighted'])} u {fmt(v['unweighted'])}")
    if final:
        print("reading:", res["reading"], "| model sufficient:", res["model_sufficient"])
    (RES / ("baselines_main.json" if final else f"baselines_preview_s{'_'.join(seeds)}.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"fit": fit, "compare": compare}[sys.argv[1]](*sys.argv[2:])
