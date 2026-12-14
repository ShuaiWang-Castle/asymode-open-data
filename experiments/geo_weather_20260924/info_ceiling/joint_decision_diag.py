"""Post hoc diagnostic after D1 (not a registered test; notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): are the scenario workloads
calibrated in the upper tail that drives the plans? Per arm: share of observed county and region workloads (customer-hours over
48 h) at or below the scenario 90% quantile, median relative excess of that quantile over the observed region workload, and the
within-county correlation between the 6 h and 48 h residual ranks in the scenarios against the observed one (PIT normal scores).
  python joint_decision_diag.py
"""
import sys

sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import ndtri  # noqa: E402

from joint_decision import workloads  # noqa: E402
from joint_gap import MDRAW, NMIN  # noqa: E402
from joint_struct import ARMS, EVAL, scenarios  # noqa: E402

for origin in (0, 12):
    R, E, params = scenarios(origin, False)[:3]
    v, W_obs, W = workloads(R, E); vi = np.flatnonzero(v)
    key = pd.MultiIndex.from_arrays([R["g"][vi], R["cx"][vi], R["cy"][vi]]); rid, _ = pd.factorize(key)
    regs = [vi[rid == r] for r in np.flatnonzero(np.bincount(rid) >= NMIN)]
    print(f"origin {origin}: valid rows {len(vi)} | regions {len(regs)}", flush=True)
    jev = [R["lags"].index(L) for L in EVAL]; res = (R["Y"] - R["pred"])[:, jev]; rng = np.random.default_rng(0)
    zo = {}
    for k in (0, 3):                                                     # observed PIT normal scores within the IND draws
        d = E["IND"][vi, :, k].astype(np.float64); y = res[vi, k]
        zo[k] = ndtri(((d < y[:, None]).sum(1) + rng.random(len(vi)) * ((d == y[:, None]).sum(1) + 1)) / (MDRAW + 1))
    print(f"  observed within-county corr(6 h, 48 h) of PIT normal scores {np.corrcoef(zo[0], zo[3])[0, 1]:.3f}", flush=True)
    ref = ndtri((np.arange(MDRAW) + 0.5) / MDRAW)
    for a in ARMS:
        q_c = np.quantile(W[a][vi], 0.9, axis=1)
        TS = np.array([W[a][m].sum(0) for m in regs]); TY = np.array([W_obs[m].sum() for m in regs]); q_r = np.quantile(TS, 0.9, axis=1)
        Z = {k: ref[np.argsort(np.lexsort((rng.random((len(vi), MDRAW)), E[a][vi, :, k]), axis=1), axis=1)] for k in (0, 3)}
        lagc = float(((Z[0] * Z[3]).mean(1) / (ref ** 2).mean()).mean())
        print(f"  {a}: county W <= q90 {float((W_obs[vi] <= q_c).mean()):.3f} | region W <= q90 {float((TY <= q_r).mean()):.3f}"
              f" | median (q90 - W) / W region {float(np.median((q_r - TY) / TY)):+.3f} | scenario corr(6 h, 48 h) {lagc:.3f}", flush=True)
    del R, E, W
