"""SHPW (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): within the same storm cluster, is the restoration shape
log(T90/T50) still set by the regional burden, and not by the county's own size? Storm fixed effects (within-storm
demeaning), coefficients per within-storm SD, storm-cluster bootstrap.

    python shape_within_storm.py          -> results/v1/info_ceiling/shape_within_storm.json
    python shape_within_storm.py robust   SHPW-R: the same test on a per-curve least-squares Weibull shape (all 12 lags)
                                          -> results/v1/info_ceiling/shape_within_storm_robust.json
    python shape_within_storm.py gran     SHPG: does the arrival shape J1 predict the shape and absorb the burden / size effects
                                          -> results/v1/info_ceiling/shape_within_storm_gran.json
"""
from __future__ import annotations

import sys

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]       # restoration_curves parses sys.argv at import

import json  # noqa: E402

import numpy as np  # noqa: E402

from restoration_curves import LAGS, RES, S, U, curve_times, load  # noqa: E402

X_COLS = ["g1_d0", "g0_d0", "g2_d0", "logpeak", "logcust"]
B, SEED, MIN_EP = 1000, 20261212, 5


def fe_ols(y, X, g, boot=True):
    """Within-storm OLS; returns standardized coefficients (per within-storm SD of each regressor) and bootstrap draws."""
    _, gi = np.unique(g, return_inverse=True); G = gi.max() + 1
    def demean(a):
        s = np.zeros((G,) + a.shape[1:]); np.add.at(s, gi, a); n = np.bincount(gi, minlength=G).astype(float)
        return a - (s / n.reshape((-1,) + (1,) * (a.ndim - 1)))[gi]
    yd, Xd = demean(y), demean(X)
    n_g = np.bincount(gi, minlength=G).astype(float)
    XX = np.zeros((G, X.shape[1], X.shape[1])); Xy = np.zeros((G, X.shape[1])); S2 = np.zeros((G, X.shape[1]))
    np.add.at(XX, gi, Xd[:, :, None] * Xd[:, None, :]); np.add.at(Xy, gi, Xd * yd[:, None]); np.add.at(S2, gi, Xd ** 2)

    def solve(w):
        b = np.linalg.solve(np.tensordot(w, XX, 1), np.tensordot(w, Xy, 1))
        sd = np.sqrt(np.tensordot(w, S2, 1) / np.dot(w, n_g))
        return b * sd
    est = solve(np.ones(G))
    if not boot:
        return est, None
    rng = np.random.default_rng(SEED); draws = np.array([solve(np.bincount(rng.integers(0, G, G), minlength=G).astype(float)) for _ in range(B)])
    return est, draws


def summarize(est, draws):
    return {c: [float(est[i]), float(np.quantile(draws[:, i], .025)), float(np.quantile(draws[:, i], .975))] for i, c in enumerate(X_COLS)}


def sample():
    """SHPW sample: complete curves with T50 and T90 inside 72 h, storm clusters with at least MIN_EP such curves."""
    D = load(); Y = D[U].to_numpy(float)
    T = curve_times(np.nan_to_num(Y, nan=1.0)); t50, t90 = T[:, 0], T[:, 1]
    ok = np.isfinite(Y).all(1) & (t50 < 72) & (t90 < 72)
    D, Y, t50, t90 = D[ok].reset_index(drop=True), Y[ok], t50[ok], t90[ok]
    keep = D.groupby("storm").storm.transform("size").to_numpy() >= MIN_EP
    return D[keep].reset_index(drop=True), Y[keep], t50[keep], t90[keep]


K_GRID = np.exp(np.linspace(np.log(.2), np.log(10.0), 41))
S_GRID = np.exp(np.linspace(np.log(.05), np.log(500.0), 121))


def weibull_ls(Y, chunk=4000):
    """Per-curve least-squares fit of exp(-(t/s)^k) on the 12 lags, by grid search over (k, s)."""
    t = np.array(LAGS, float)
    kk, ss = np.meshgrid(K_GRID, S_GRID, indexing="ij"); kk, ss = kk.ravel(), ss.ravel()
    R = np.exp(-(t[None, :] / ss[:, None]) ** kk[:, None])                # (grid, 12)
    R2 = (R ** 2).sum(1)
    best = np.empty(len(Y), int)
    for a in range(0, len(Y), chunk):
        y = Y[a:a + chunk]
        sse = (y ** 2).sum(1)[:, None] - 2 * y @ R.T + R2[None, :]
        best[a:a + chunk] = sse.argmin(1)
    return kk[best], ss[best]


def robust() -> None:
    D, Y, _, _ = sample()
    g = D.storm.to_numpy(); X = D[X_COLS].to_numpy(float)
    k, s_ = weibull_ls(Y)
    res = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (SHPW-R)", "rows": int(len(D)), "storms": int(len(np.unique(g))),
           "regressors": X_COLS, "k_grid": [float(K_GRID[0]), float(K_GRID[-1]), len(K_GRID)], "s_grid": [float(S_GRID[0]), float(S_GRID[-1]), len(S_GRID)],
           "share_k_at_lower_bound": float(np.mean(k <= K_GRID[0] + 1e-9)), "share_k_at_upper_bound": float(np.mean(k >= K_GRID[-1] - 1e-9)),
           "share_s_at_bounds": float(np.mean((s_ <= S_GRID[0] + 1e-9) | (s_ >= S_GRID[-1] - 1e-9))), "k_median": float(np.median(k))}
    i_g1, i_own = X_COLS.index("g1_d0"), X_COLS.index("logpeak")
    for name, y in (("log_k", np.log(k)), ("log_s", np.log(s_))):
        est, draws = fe_ols(y, X, g)
        r = {"std_coef": summarize(est, draws)}
        if name == "log_k":
            r["Ra_pass"] = bool(np.quantile(draws[:, i_g1], .975) < 0)
            r["Rb_point"] = bool(abs(est[i_own]) < abs(est[i_g1]) / 4)
            r["Rb_share_draws"] = float((np.abs(draws[:, i_own]) < np.abs(draws[:, i_g1]) / 4).mean())
            r["Rb_pass"] = bool(r["Rb_point"] and r["Rb_share_draws"] >= .95)
        res[name] = r
    g1 = D.g1_d0.to_numpy(float); q = np.quantile(g1, [.2, .4, .6, .8]); qi = np.digitize(g1, q)
    res["k_median_by_g1_quintile"] = [[float(np.median(np.expm1(g1[qi == c]) / 100)), float(np.median(k[qi == c]))] for c in range(5)]
    bc = np.digitize(np.expm1(g1) / 100, [.005, .05])
    res["k_median_by_g1_class"] = {nm: float(np.median(k[bc == c])) for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}
    r = res["log_k"]
    print("rows", res["rows"], "storms", res["storms"], "| k at bounds", round(res["share_k_at_lower_bound"], 3), round(res["share_k_at_upper_bound"], 3),
          "| s at bounds", round(res["share_s_at_bounds"], 3), "| k median", round(res["k_median"], 2))
    for nm in ("log_k", "log_s"):
        print(nm, {c: [round(v, 3) for v in vv] for c, vv in res[nm]["std_coef"].items()})
    print("R-a:", r["Ra_pass"], "| R-b:", r["Rb_pass"], "(point", r["Rb_point"], ", share of draws", round(r["Rb_share_draws"], 3), ")")
    print("k median by g1 quintile [burden, k]:", [[round(a, 5), round(b, 2)] for a, b in res["k_median_by_g1_quintile"]], "| by class:", res["k_median_by_g1_class"])
    (RES / "shape_within_storm_robust.json").write_text(json.dumps(res, indent=1) + "\n")


def gran() -> None:
    D, Y, t50, t90 = sample()
    S_EP = [c for c in S if c != "J1_cty"]                      # this episode's arrival block (not the county's mean)
    keep = np.isfinite(D[S_EP].to_numpy(float)).all(1)
    D, Y, t50, t90 = D[keep].reset_index(drop=True), Y[keep], t50[keep], t90[keep]
    cnt = D.groupby("storm").storm.transform("size").to_numpy() >= 2  # a storm needs two rows for within-storm variation
    D, Y, t50, t90 = D[cnt].reset_index(drop=True), Y[cnt], t50[cnt], t90[cnt]
    g = D.storm.to_numpy(); X1 = D[X_COLS].to_numpy(float)
    k, _ = weibull_ls(Y)
    i0, i1, isz = X_COLS.index("g0_d0"), X_COLS.index("g1_d0"), X_COLS.index("logcust")
    res = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (SHPG)", "rows": int(len(D)), "storms": int(len(np.unique(g))),
           "arrival_block": S_EP}
    for yname, y in (("log_k", np.log(k)), ("log_T90_over_T50", np.log(t90 / t50))):
        e1, d1 = fe_ols(y, X1, g)
        out = {"model1": summarize(e1, d1)}
        for tag, cols in (("J1", ["J1"]), ("block", S_EP)):
            X2 = np.c_[X1, D[cols].to_numpy(float)]
            e2, d2 = fe_ols(y, X2, g)
            bg1, bg2 = e1[i0] + e1[i1], e2[i0] + e2[i1]; dg1, dg2 = d1[:, i0] + d1[:, i1], d2[:, i0] + d2[:, i1]
            ab_g = 1 - bg2 / bg1; ab_g_d = 1 - dg2 / dg1
            ab_s = 1 - e2[isz] / e1[isz]; ab_s_d = 1 - d2[:, isz] / d1[:, isz]
            o = {"coef": {c: [float(e2[i]), float(np.quantile(d2[:, i], .025)), float(np.quantile(d2[:, i], .975))] for i, c in enumerate(X_COLS + cols)},
                 "absorb_burden": [float(ab_g), float(np.quantile(ab_g_d, .025)), float(np.quantile(ab_g_d, .975))],
                 "absorb_size": [float(ab_s), float(np.quantile(ab_s_d, .025)), float(np.quantile(ab_s_d, .975))]}
            out[tag] = o
        res[yname] = out
    r = res["log_k"]
    sgn = 1.0                                                     # log k: J1 > 0 means more of the outage in one jump -> larger k
    res["Ga_pass"] = bool(r["J1"]["coef"]["J1"][1] * sgn > 0); res["Gb_pass"] = bool(r["J1"]["absorb_burden"][1] > 0)
    print("rows", res["rows"], "storms", res["storms"])
    for yname in ("log_k", "log_T90_over_T50"):
        o = res[yname]
        print(yname, "| J1 coef", [round(v, 3) for v in o["J1"]["coef"]["J1"]], "| absorb burden", [round(v, 3) for v in o["J1"]["absorb_burden"]],
              "size", [round(v, 3) for v in o["J1"]["absorb_size"]], "|| block: absorb burden", [round(v, 3) for v in o["block"]["absorb_burden"]],
              "size", [round(v, 3) for v in o["block"]["absorb_size"]])
    print("G-a:", res["Ga_pass"], "| G-b:", res["Gb_pass"])
    (RES / "shape_within_storm_gran.json").write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    D, _, t50, t90 = sample()
    g = D.storm.to_numpy(); X = D[X_COLS].to_numpy(float)
    month = (np.round(np.arctan2(D.msin.to_numpy(float), D.mcos.to_numpy(float)) * 12 / (2 * np.pi)).astype(int) - 1) % 12 + 1
    res = {"rows": int(len(D)), "storms": int(len(np.unique(g))), "min_episodes_per_storm": MIN_EP, "regressors": X_COLS}
    for name, y in (("log_T90_over_T50", np.log(t90 / t50)), ("log_T50", np.log(t50))):
        est, draws = fe_ols(y, X, g)
        gi = np.unique(g, return_inverse=True)[1]; ym = (np.bincount(gi, y) / np.bincount(gi))[gi]
        r = {"std_coef": summarize(est, draws), "y_sd_within": float(np.std(y - ym)), "y_sd_total": float(np.std(y))}
        if name == "log_T90_over_T50":
            i_g1, i_own = X_COLS.index("g1_d0"), X_COLS.index("logpeak")
            r["Wa_pass"] = bool(np.quantile(draws[:, i_g1], .025) > 0)
            ratio_ok = np.abs(draws[:, i_own]) < np.abs(draws[:, i_g1]) / 4
            r["Wb_point"] = bool(abs(est[i_own]) < abs(est[i_g1]) / 4); r["Wb_share_draws"] = float(ratio_ok.mean())
            r["Wb_pass"] = bool(r["Wb_point"] and r["Wb_share_draws"] >= .95)
        res[name] = r
    res["by_season"] = {}
    for sn, months in (("Dec-Mar", (12, 1, 2, 3)), ("Jun-Sep", (6, 7, 8, 9))):
        s = np.isin(month, months)
        cnt_s = np.bincount(np.unique(g[s], return_inverse=True)[1]); ks = cnt_s[np.unique(g[s], return_inverse=True)[1]] >= MIN_EP
        idx = np.flatnonzero(s)[ks]
        est, draws = fe_ols(np.log(t90 / t50)[idx], X[idx], g[idx])
        res["by_season"][sn] = {"rows": int(len(idx)), "storms": int(len(np.unique(g[idx]))), "std_coef": summarize(est, draws)}
    r = res["log_T90_over_T50"]
    print("rows", res["rows"], "storms", res["storms"])
    for k in ("log_T90_over_T50", "log_T50"):
        print(k, {c: [round(v, 3) for v in vv] for c, vv in res[k]["std_coef"].items()})
    print("W-a:", r["Wa_pass"], "| W-b:", r["Wb_pass"], "(point", r["Wb_point"], ", share of draws", round(r["Wb_share_draws"], 3), ")")
    for sn, v in res["by_season"].items():
        print(sn, v["rows"], v["storms"], {c: [round(x, 3) for x in v["std_coef"][c]] for c in ("g1_d0", "logpeak")})
    (RES / "shape_within_storm.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"robust": robust, "gran": gran}.get(_ARGS[0] if _ARGS else "", main)()
