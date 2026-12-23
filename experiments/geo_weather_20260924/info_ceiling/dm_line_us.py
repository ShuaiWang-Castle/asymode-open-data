"""Data mining (exploratory, public US county outages; no model): the waiting line on real storms.

Hours out per customer after a county's peak = tau_county x (1 + rise . sizes), sizes = the county's own peak and the largest outage in four rings around it.
Poisson pseudo-likelihood on customer-hours, tau profiled out per county, rises >= 0, storms resampled (Bayesian bootstrap). If repairs queue, m times the
crews divide the rises by m. Periods: 2018-25 and, with nothing carried over, 2014-17. "over": only county-storms whose storm has passed at the peak.
Limits: read off net counts; harder repairs in larger storms would count as waiting.

usage: python dm_line_us.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.argv = sys.argv[:1]
import dm_value as D
from congestion_border import BSTEPS
from probe import RES
from scipy.optimize import minimize

COL, MS = ["own", "b0", "b1", "b2", "b3"], (1.25, 1.5, 2.0)


def data(src, over):
    D.SRC[0] = src; E = D.episodes(over=over); return E[E.groupby("cty").cty.transform("size") > 1].reset_index(drop=True)


def fit(E, w, line=True):
    X = E[COL].to_numpy() / 100; base = (E.W / E.H).to_numpy(); y = E.W.to_numpy(); c = np.unique(E.cty, return_inverse=True)[1]; n = c.max() + 1; tot = np.bincount(c, w * y, n); LX = np.log(X + 1e-4)
    g = (lambda k: 1 + X @ np.exp(k)) if line else (lambda k: np.exp(LX @ k))  # noqa: E731
    def f(k): m = base * g(k); mu = m * (tot / np.maximum(np.bincount(c, w * m, n), 1e-9))[c]; r = w * (mu - y); J = X * np.exp(k) / g(k)[:, None] if line else LX; return float((w * (mu - y * np.log(np.maximum(mu, 1e-12)))).sum() / (w * y).sum()), r @ J / (w * y).sum()
    k = min((minimize(f, np.full(5, s), jac=True, method="L-BFGS-B", bounds=[(-12, 8) if line else (-1, 2)] * 5) for s in ((0., 2., -2.) if line else (0., .1))), key=lambda r: r.fun).x; m = base * g(k); return k, m * (tot / np.maximum(np.bincount(c, w * m, n), 1e-9))[c], X, y, base, c


def waiting(w, k, mu, X): q = X @ np.exp(k); return float((w * mu * q / (1 + q)).sum() / (w * mu).sum())


if __name__ == "__main__":
    out = {}; dev = lambda mu, y: 2 * (y * np.log(y / mu) - (y - mu)).sum()  # noqa: E731
    for nm, src in (("2018-25", BSTEPS), ("2014-17", D.OLD)):
        for over in (False, True):
            E = data(src, over); one = np.ones(len(E)); k, mu, X, y, base, c = fit(E, one); mp = fit(E, one, False)[1]; m0 = base * (np.bincount(c, y) / np.bincount(c, base))[c]; w0 = waiting(one, k, mu, X); cl = np.unique(E.cl, return_inverse=True)[1]; rng = np.random.default_rng(0); B = []
            for _ in range(40): w = rng.exponential(1, cl.max() + 1)[cl]; r = fit(E, w); B.append(waiting(w, r[0], r[1], X))
            lo, hi = np.quantile(B, [.05, .95]); key = nm + (", storm over at the peak" if over else ""); out[key] = dict(county_storms=len(E), storms=int(cl.max() + 1), rise_per_percent_out=(np.exp(k) / 100).tolist(), waiting_share=[w0, float(lo), float(hi)], saves={str(m): [v * (1 - 1 / m) for v in (w0, float(lo), float(hi))] for m in MS}, deviance_explained=dict(line=float(1 - dev(mu, y) / dev(m0, y)), power=float(1 - dev(mp, y) / dev(m0, y))))
            print(f"{key}: {len(E)} county-storms, {cl.max() + 1} storms | waiting share {w0:.0%} [{lo:.0%}, {hi:.0%}] | crews x 1.25 / 1.5 / 2 save " + " / ".join(f"{100 * v[0]:.0f} [{100 * v[1]:.0f}, {100 * v[2]:.0f}]" for v in out[key]["saves"].values()) + f"% | deviance explained beyond county means: line {out[key]['deviance_explained']['line']:.3f}, power law {out[key]['deviance_explained']['power']:.3f}", flush=True)
    (RES / "dm_line_us.json").write_text(json.dumps(out, indent=1) + "\n")
