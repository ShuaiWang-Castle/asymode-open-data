"""Exploratory, training period only (J4 split: storms 2018-22, peak; fit on training folds 0-3, evaluate on fold 4; no test data).
How much of the attention copula's likelihood edge is conditional-marginal structure? The training normal scores are within-stratum
ranks, so given the county's full state they need not be N(0, 1). Fit a location-scale model of each lag's score given the state
(gradient boosting: mean, then E[residual^2] with a Poisson loss) and report fold-4 NLL per variable against N(0, 1); then the
cross-county pair correlation of the raw vs the location-scale-standardized scores (same storm, same 2-degree cell)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import joint_holdout as jh
import joint_nfc as jn
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL

R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
Xn = jn.features(R, tr); ok = tr & np.isfinite(zl).all(1); f = np.flatnonzero(ok & (fl != jn.VAL_FOLD)); v = np.flatnonzero(ok & (fl == jn.VAL_FOLD))
nll = lambda z, m, s: float(np.mean(0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * ((z - m) / s) ** 2))  # noqa: E731
U = np.empty_like(zl); print(f"rows fit {len(f)} | fold 4 {len(v)} | features {Xn.shape[1]}")
for k, L in enumerate(EVAL):
    mu = HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(Xn[f], zl[f, k])
    r2f = (zl[f, k] - mu.predict(Xn[f])) ** 2
    sc = HGB(loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(Xn[f], r2f)
    m_v, s_v = mu.predict(Xn[v]), np.sqrt(np.maximum(sc.predict(Xn[v]), 1e-3))
    U[v, k] = (zl[v, k] - m_v) / s_v; U[f, k] = (zl[f, k] - mu.predict(Xn[f])) / np.sqrt(np.maximum(sc.predict(Xn[f]), 1e-3))
    r2 = 1 - np.mean((zl[v, k] - m_v) ** 2) / np.var(zl[v, k])
    print(f"lag {L:2d} h: fold-4 NLL N(0,1) {nll(zl[v, k], 0, 1):.4f} | location only {nll(zl[v, k], m_v, np.std(zl[v, k] - m_v)):.4f} | "
          f"location-scale {nll(zl[v, k], m_v, s_v):.4f} | R2 of the mean {r2:.3f} | sd of the predicted scale {np.std(s_v):.3f}", flush=True)
for name, rows in (("fit folds", ok & (fl != jn.VAL_FOLD)), ("fold 4", ok & (fl == jn.VAL_FOLD))):
    pi, pj, dd = pairs(R, rows); same = (R["cx"][pi] == R["cx"][pj]) & (R["cy"][pi] == R["cy"][pj])
    pi, pj = pi[same], pj[same]
    print(f"{name}: same-cell county pairs {len(pi)} | pair correlation raw / standardized by lag: " + ", ".join(
        f"{L} h {np.corrcoef(zl[pi, k], zl[pj, k])[0, 1]:.3f} / {np.corrcoef(U[pi, k], U[pj, k])[0, 1]:.3f}" for k, L in enumerate(EVAL)), flush=True)
