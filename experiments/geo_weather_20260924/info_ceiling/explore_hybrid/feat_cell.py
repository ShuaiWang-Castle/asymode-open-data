"""Descriptive, training period only (J4 split: storms 2018-22; peak and +12 h origins). Which county-state features make the host's
within-stratum normal scores predictable (J23's location-scale recalibration), and is the predictable part shared by the counties of
one 2-degree cell across storms (static, territory-level) or within a storm? Per lag, 5-fold storm-grouped out-of-fold location-scale
fits (J23's gradient boosting) with feature sets ALL (J23's 17 features), NOXYZ (without location), XYZ (location only), NOPRED
(without the host's four forecasts). Reports the out-of-fold Gaussian NLL of the scores (N(0,1) = no recalibration), the R2 of the
mean, and the correlation of the scores for county pairs of one cell from different storms (pseudo-region pairs) and from the same
storm (real-region pairs), raw and after standardizing with each feature set's out-of-fold fit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import joint_holdout as jh
import joint_nfc as jn
from joint_endog_nfc import rows_b
from joint_gap import EVAL
from joint_recal import HP

SETS = {"ALL": slice(None), "NOXYZ": np.r_[0:7, 10:17], "XYZ": np.r_[7:10], "NOPRED": np.r_[0:10, 14:17]}


def cell_pairs(R, rw, same_storm, rng, cap=200_000):
    g, cx, cy = R["g"][rw], R["cx"][rw], R["cy"][rw]; cell = cx.astype(np.int64) * 100_000 + cy.astype(np.int64); I, J = [], []
    order = np.argsort(cell, kind="stable"); cs = cell[order]; cut = np.flatnonzero(np.diff(cs)) + 1
    for grp in np.split(order, cut):
        if len(grp) < 2:
            continue
        if len(grp) > 400:
            grp = rng.choice(grp, 400, replace=False)
        a, b = np.triu_indices(len(grp), 1); keep = (g[grp[a]] == g[grp[b]]) if same_storm else (g[grp[a]] != g[grp[b]])
        I.append(grp[a][keep]); J.append(grp[b][keep])
    I, J = np.concatenate(I), np.concatenate(J)
    if len(I) > cap:
        k = rng.choice(len(I), cap, replace=False); I, J = I[k], J[k]
    return I, J


for o in (0, 12):
    R, b = rows_b("J4", o, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    Xn = jn.features(R, tr); assert Xn.shape[1] == 17; rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); Z = zl[rw]; F = fl[rw]
    rng = np.random.default_rng(0); PX = cell_pairs(R, rw, False, rng); PS = cell_pairs(R, rw, True, rng)
    corr = lambda Zs, P: [round(float(np.corrcoef(Zs[P[0], k], Zs[P[1], k])[0, 1]), 3) for k in range(len(EVAL))]  # noqa: E731
    print(f"origin {o}: training rows {len(rw)} | pseudo pairs {len(PX[0])} | same-storm pairs {len(PS[0])} | raw corr pseudo {corr(Z, PX)} same-storm {corr(Z, PS)}", flush=True)
    for name, cols in SETS.items():
        X = Xn[rw][:, cols]; MU, SG = np.zeros_like(Z), np.ones_like(Z)
        for k in range(len(EVAL)):
            oof = np.empty(len(rw))
            for f in np.unique(F):
                a = F != f; oof[~a] = HGB(**HP).fit(X[a], Z[a, k]).predict(X[~a])
            e2 = (Z[:, k] - oof) ** 2; so = np.empty(len(rw))
            for f in np.unique(F):
                a = F != f; so[~a] = HGB(loss="poisson", **HP).fit(X[a], e2[a]).predict(X[~a])
            MU[:, k], SG[:, k] = oof, np.sqrt(np.maximum(so, 1e-3))
        nll0 = (0.5 * Z ** 2).mean(0) + 0.5 * np.log(2 * np.pi); nll = (0.5 * ((Z - MU) / SG) ** 2 + np.log(SG)).mean(0) + 0.5 * np.log(2 * np.pi)
        r2 = 1 - ((Z - MU) ** 2).mean(0) / Z.var(0); Zs = (Z - MU) / SG
        print(f"  {name:6s}: NLL N(0,1) {np.round(nll0, 3)} -> {np.round(nll, 3)} | R2 mean {np.round(r2, 3)} | standardized corr pseudo {corr(Zs, PX)} same-storm {corr(Zs, PS)}", flush=True)
