"""Post hoc (computed after the PH4-PH12 readings, not registered): kind-level coverage against the kind's mean
design effect, prospective calibration, alpha 0.10 and 0.20, 20 points (two test periods x ten aggregate kinds).

Usage: python scc_ext_deslope.py <scc_ext.json> <npz dir with PHX_{J4,J11}.npz> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
X = json.load(open(_ARGS[0]))
NPZ = Path(_ARGS[1])
K10 = ["cell2", "cell4", "storm", "state", "compact5", "corridor5", "compact10", "corridor10", "compact20", "corridor20"]
PER = ["J4", "J11"]
DEm = {}
for sp in PER:
    Z = np.load(NPZ / f"PHX_{sp}.npz")
    DEm[sp] = {k: float(np.mean(Z[f"test|{k}|DE|s0"])) for k in K10}


def rank(a):
    return np.argsort(np.argsort(a))


des = np.array([DEm[sp][k] for sp in PER for k in K10])
out = {"mean_DE_by_kind": DEm, "slopes": {}}
for al in ("0.1", "0.2"):
    for m in ("IND", "C3R", "CONF1", "CONF", "COCQR", "DEC", "C3P", "C3"):
        v = np.array([X[sp]["PH4_PH6"]["prospective"][m][al][k]["cov"][0] for sp in PER for k in K10])
        out["slopes"][f"{m}|{al}"] = dict(spearman=float(np.corrcoef(rank(v), rank(des))[0, 1]),
                                          ols_slope=float(np.polyfit(des, v, 1)[0]), cov_min=float(v.min()), cov_max=float(v.max()))
        print(m, al, {k: round(x, 3) for k, x in out["slopes"][f"{m}|{al}"].items()})
json.dump(out, open(_ARGS[2], "w"), indent=1)
