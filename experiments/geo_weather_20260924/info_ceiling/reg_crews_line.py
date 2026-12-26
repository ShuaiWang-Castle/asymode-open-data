"""Description only (notes/UTILITY_REPORTS_SCOPE_20261223_ZH.md, last lines on part A): the waiting law H = tau + kappa x load, fitted to the major events that one utility reported to its regulator.

python reg_crews_line.py  ->  results/v1/info_ceiling/reg_crews_line.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

OUT = Path(__file__).resolve().parents[1] / "results/v1/info_ceiling"
R = [r for r in json.loads((OUT / "reg_crews_table.json").read_text())["reports"] if r["why_out"] is None]
H, N, A, c = (np.array([float(r[k]) for r in R]) for k in ("H", "N", "A", "c"))
rng = np.random.default_rng(3); q3 = lambda v: [float(np.median(v)), float(v.min()), float(v.max())]  # noqa: E731
D = {"storms": len(H), "hours per customer": q3(H), "repairs": q3(N), "people": q3(c)}
for name, load in (("customers", A), ("repairs", N), ("repairs per person", N / c)):
    def fit(i):
        """two non-negative constants, relative errors; the share of the customer-hours that the law reads as waiting"""
        w = 1 / H[i]; v, _ = nnls(np.c_[np.ones(len(i)), load[i]] * w[:, None], np.ones(len(i))); return v[0], (A[i] * v[1] * load[i]).sum() / (A[i] * (v[0] + v[1] * load[i])).sum(), np.mean(v[1] * load[i] / (v[0] + v[1] * load[i]))
    b = fit(np.arange(len(H))); Z = np.array([fit(rng.integers(0, len(H), len(H))) for _ in range(4000)]); q = np.quantile(Z, [.025, .975], 0)
    D["load: " + name] = {"tau": b[0], "waiting share, by customers": [b[1], q[0, 1], q[1, 1]], "waiting share, mean over storms": [b[2], q[0, 2], q[1, 2]]}
(OUT / "reg_crews_line.json").write_text(json.dumps(D, indent=1)); print(json.dumps(D, indent=1))
