"""Descriptive, training period only: same-region county-pair correlation of the training normal scores by lag (regions = storm x
2-degree cell with >= 5 counties), for both splits and both origins. Compare with the test-period observed values in J19."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import joint_holdout as jh
from joint_endog_nfc import rows_b
from joint_field import regions
from joint_gap import EVAL

for sp in ("J4", "J11"):
    for o in (0, 12):
        R, b = rows_b(sp, o, False); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); v = np.flatnonzero((fl < jh.TEST) & elig & np.isfinite(zl).all(1))
        members = regions(R, v, np.random.default_rng(0))[0]; I, J = [], []
        for mm in members:
            i, j = np.triu_indices(len(mm), 1); I.append(v[mm[i]]); J.append(v[mm[j]])
        I, J = np.concatenate(I), np.concatenate(J)
        print(f"{sp} origin {o}: training regions {len(members)} pairs {len(I)} | " + ", ".join(f"{L} h {np.corrcoef(zl[I, k], zl[J, k])[0, 1]:.3f}" for k, L in enumerate(EVAL)), flush=True)
