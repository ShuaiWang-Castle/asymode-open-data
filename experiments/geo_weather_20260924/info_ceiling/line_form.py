"""Does the shape of the curve matter? (exploratory; notes/WAITING_LINE_SCOPE_20261223_ZH.md, addition 4)

The exchange, crews x m = storm / m, holds for any curve H(A) of hours out per customer against storm size. The waiting line takes H = tau + kappa A.
Here the same 20 worlds, the same past storms and the same weights, with two other curves of two constants:
  line    H = tau + kappa A                 crews x m: tau + kappa A / m
  power   H = c A^beta                      crews x m: c (A / m)^beta
  log     H = tau + b log(1 + 100 A)        crews x m: tau + b log(1 + 100 A / m)      (repair time against the logarithm of the number of outages has
                                            been reported for US blackouts)
usage: python line_form.py [name]
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import minimize

import line_worlds as L
from probe import RES
from whatif import OUT

FORMS = {"line": lambda a, v: np.exp(v[0]) + np.exp(v[1]) * a, "power": lambda a, v: np.exp(v[0]) * a ** v[1], "log": lambda a, v: np.exp(v[0]) + np.exp(v[1]) * np.log1p(100 * a)}
START = {"line": [(1, 0), (1, 3), (0, 5)], "power": [(2, .1), (3, .4)], "log": [(1, -1), (0, 1)]}


def fit(kind, a, y, w):
    f = lambda v: (lambda mu: float((w * (mu - y * np.log(mu))).sum() / (w * y).sum()))(np.maximum(a * FORMS[kind](a, v), 1e-12)); r = min((minimize(f, s, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10, maxiter=3000)) for s in START[kind]), key=lambda r: r.fun); return r.x, r.fun  # noqa: E731


if __name__ == "__main__":
    R = {k: [] for k in FORMS}; loss = {k: [] for k in FORMS}
    for s in range(1, 21):
        Z = np.load(OUT / f"line_{s}.npz"); NP = Z["NP"]; wt = np.broadcast_to(NP, Z["past"].shape).ravel(); a, y = Z["size"].ravel(), Z["past"].ravel(); ok = a > 1e-5; A = Z["size_future"]; tr = (Z["plans"] * NP).sum((0, 2)); T3 = 100 * (1 - tr[1:4] / tr[0])
        for k in FORMS: v, l = fit(k, a[ok], y[ok], wt[ok]); tot = lambda m: (A * FORMS[k](A / m, v) * NP).sum(); R[k].append(100 * (1 - np.array([tot(m) for m in L.MS]) / tot(1.0)) - T3); loss[k].append(l)  # noqa: B023, E731
    ci = lambda v: [round(float(np.mean(v)), 2), *[round(float(q), 2) for q in np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975])]]; E = {k: np.abs(np.array(v)).mean(1) for k, v in R.items()}; out = {k: dict(season_error=ci(E[k]), signed=ci(np.array(R[k]).mean(1)), line_minus=ci(E["line"] - E[k]), fits_best_in_worlds=int(sum(min(FORMS, key=lambda q: loss[q][i]) == k for i in range(20)))) for k in FORMS}  # noqa: E731
    for k, v in out.items(): print(k, v)
    if len(sys.argv) > 1: (RES / f"{sys.argv[1]}.json").write_text(json.dumps(out, indent=1) + "\n")
