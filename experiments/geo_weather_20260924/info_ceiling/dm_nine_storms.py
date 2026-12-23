"""Data mining (exploratory): the waiting line on nine storms of one US utility, with outages counted one by one. Numbers as printed in Table II of
Pandey, Kandaperumal, Ahmad and Dobson (arXiv 2501.06030v2): outages, crew hours, customers out, customer-hours. The paper assumes that 10% more crews make
every restoration 10% faster and leaves the measurement of that link to future work; crew hours are summed over the storm, so they are longer in longer
storms by construction and do not say how many crews were at work.

usage: python dm_nine_storms.py
"""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.stats import linregress, spearmanr, t

from probe import RES

T = np.array([[1536, 142172, 176929, 1135907], [1126, 49549, 107578, 370417], [1267, 42399, 128132, 282653], [216, 31866, 28724, 31786], [2588, 118405, 208613, 2221044], [850, 75411, 88923, 753380], [457, 30250, 49497, 91268], [347, 30816, 38053, 80027], [1129, 49443, 111156, 576270]], float)


def waiting(n, N, A):
    f = lambda v: (lambda m: float((m - A * np.log(m)).sum() / A.sum()))(N * np.exp(v[0]) * (1 + np.exp(v[1]) * n)); v = min((minimize(f, [np.log(A.sum() / N.sum()) - .5, s], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-12)) for s in (-9, -6)), key=lambda r: r.fun).x; m = N * np.exp(v[0]) * (1 + np.exp(v[1]) * n); return float((m * (1 - 1 / (1 + np.exp(v[1]) * n))).sum() / m.sum())  # noqa: E731


if __name__ == "__main__":
    n, C, N, A = T.T; H = A / N; r = linregress(np.log(n), np.log(H)); q = t.ppf(.975, len(n) - 2); rho = spearmanr(n, H); rng = np.random.default_rng(0); B = []
    while len(B) < 3000:
        i = rng.integers(0, 9, 9)
        if len(np.unique(i)) >= 4: B.append(waiting(n[i], N[i], A[i]))
    w = waiting(n, N, A); lo, hi = map(float, np.quantile(B, [.05, .95])); out = dict(storms=len(n), hours_per_customer=H.round(2).tolist(), outages=n.tolist(), slope=[r.slope, r.slope - q * r.stderr, r.slope + q * r.stderr], rank_correlation=[float(rho.statistic), float(rho.pvalue)], waiting_share=[w, lo, hi], saves={str(m): [v * (1 - 1 / m) for v in (w, lo, hi)] for m in (1.25, 1.5, 2.0)}); (RES / "dm_nine_storms.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"1% more outages: each customer out {out['slope'][0]:.2f}% longer [{out['slope'][1]:.2f}, {out['slope'][2]:.2f}]; rank correlation {rho.statistic:.2f} (p {rho.pvalue:.3f}); waiting share {w:.0%} [{lo:.0%}, {hi:.0%}]; crews x 2 save {50 * w:.0f}% [{50 * lo:.0f}, {50 * hi:.0f}]")
