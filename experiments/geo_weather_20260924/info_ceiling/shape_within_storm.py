"""SHPW (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): within the same storm cluster, is the restoration shape
log(T90/T50) still set by the regional burden, and not by the county's own size? Storm fixed effects (within-storm
demeaning), coefficients per within-storm SD, storm-cluster bootstrap.

    python shape_within_storm.py     -> results/v1/info_ceiling/shape_within_storm.json
"""
from __future__ import annotations

import sys

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]       # restoration_curves parses sys.argv at import

import json  # noqa: E402

import numpy as np  # noqa: E402

from restoration_curves import RES, U, curve_times, load  # noqa: E402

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


def main() -> None:
    D = load(); Y = D[U].to_numpy(float)
    T = curve_times(np.nan_to_num(Y, nan=1.0)); t50, t90 = T[:, 0], T[:, 1]
    ok = np.isfinite(Y).all(1) & (t50 < 72) & (t90 < 72)
    D = D[ok].reset_index(drop=True); t50, t90 = t50[ok], t90[ok]
    cnt = D.groupby("storm").storm.transform("size").to_numpy()
    keep = cnt >= MIN_EP
    D, t50, t90 = D[keep].reset_index(drop=True), t50[keep], t90[keep]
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
    main()
