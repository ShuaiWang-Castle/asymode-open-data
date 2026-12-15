"""Descriptive, training storms only (2018-22 split, peak origin). TX12: same-lead pair correlations fall to ~0 once the two county
peaks are more than about L hours apart, as the calendar-time shared clock predicts (overlap of [t_i, t_i + L] and [t_j, t_j + L']).
Sharper test of the same law: the lead-lag asymmetry. For a pair with t_j - t_i = dt > 0, county i's long window overlaps county j's
short one more than the reverse: overlap(i at L_i, j at L_j) = max(0, min(t_i + L_i, t_j + L_j) - max(t_i, t_j)). Reports, for
same-storm pairs within 150 km, the mean product of normal scores for ordered lead pairs (L_i, L_j) by dt bin, with the random-walk
prediction rho0 * overlap / sqrt(L_i L_j) (rho0 from the simultaneous pairs, |dt| < 3 h, same lead), and the same by storm size."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import joint_holdout as jh
from cohort_kernel import data
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL
R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
D = data(0, False)[0]; assert len(D) == len(R["g"])
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
pi, pj, dd = pairs(R, tr); ok = np.isfinite(zl[pi]).all(1) & np.isfinite(zl[pj]).all(1) & (dd < 150); pi, pj, dd = pi[ok], pj[ok], dd[ok]
dt = tabs[pj] - tabs[pi]; flip = dt < 0; pi2 = np.where(flip, pj, pi); pj2 = np.where(flip, pi, pj); pi, pj, dt = pi2, pj2, np.abs(dt)   # i peaks first
g = R["g"]; ust, cnt = np.unique(g, return_counts=True); nst = dict(zip(ust.tolist(), cnt.tolist())); ssz = np.array([nst[int(x)] for x in g[pi]])
K = {L: EVAL.index(L) for L in EVAL}
sim = dt < 3
rho0 = {L: float(np.mean(zl[pi[sim], K[L]] * zl[pj[sim], K[L]])) for L in EVAL}
print(f"pairs within 150 km: {len(pi)} | simultaneous (|dt| < 3 h) {int(sim.sum())} | rho0 by lead {dict((L, round(v, 3)) for L, v in rho0.items())}", flush=True)
def ov(Li, Lj, d):
    return np.maximum(0.0, np.minimum(Li, d + Lj) - np.maximum(0.0, d))
LP = [(48, 24), (24, 48), (48, 12), (12, 48), (24, 12), (12, 24), (48, 48), (24, 24)]
BINS = [(3, 12), (12, 24), (24, 36), (36, 48), (48, 72)]
for tag, sel0 in (("all storms", np.ones(len(pi), bool)), ("storms < 100 counties", ssz < 100), ("storms >= 100 counties", ssz >= 100)):
    print(f"== {tag}", flush=True)
    for (Li, Lj) in LP:
        cells = []
        for t0, t1 in BINS:
            s = sel0 & (dt >= t0) & (dt < t1)
            if s.sum() < 300:
                cells.append(f"[{t0},{t1}) n<300"); continue
            o = zl[pi[s], K[Li]] * zl[pj[s], K[Lj]]; pred = np.sqrt(rho0[Li] * rho0[Lj]) * np.mean(ov(Li, Lj, dt[s])) / np.sqrt(Li * Lj)
            cells.append(f"[{t0},{t1}) n {int(s.sum())}: obs {o.mean():.3f}±{o.std() / np.sqrt(s.sum()):.3f} pred {pred:.3f}")
        print(f"  i first at {Li} h, j at {Lj} h: " + " | ".join(cells), flush=True)
