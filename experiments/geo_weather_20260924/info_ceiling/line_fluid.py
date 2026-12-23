"""A rival with crews in it (exploratory, asked for after the registered reading): a fluid queue with finite crews, two constants as well.

Customers of a pool join the queue in the hour in which they are hit; m times the crews serve up to m c of them per hour (share of the pool's customers);
every customer also needs tau hours of repair. Hours after hour 12: W = tau (out at hour 12 + hit later) + sum of the queue over the hours. tau and c are
fitted to the customer-hours of the same 120 past storms with the same likelihood as the line. The model sees more than the line: not only how large a storm
is, but also when its damage arrives (the hourly damage forecast, with the same noise). Judged like the line on the 100 later storms of each of the 20 worlds.

usage: python line_fluid.py <first seed> <last seed>
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import minimize

from line_worlds import BUDGET, FUTURE, H0, OUT, PAST, PLANS, T, evaluate
from probe import RES


def profile(Z):
    """Per storm and pool: share out at hour 12 and share hit in each later hour (expected)."""
    N, pool, NP = Z["N"], Z["pool"], Z["NP"]; e = np.exp(Z["X"].astype(float)); per = lambda v: np.stack([np.tensordot(v[:, pool == q], N[pool == q], (1, 0)) / NP[q] if v.ndim == 3 else (v[:, pool == q] * N[pool == q]).sum(1) / NP[q] for q in range(4)], 1)  # noqa: E731
    return per(Z["Y"][..., H0].astype(float)), np.stack([(e[:, pool == q, H0:H0 + T] * N[pool == q][None, :, None]).sum(1) / NP[q] for q in range(4)], 1)


def hours(start, new, tau, c, m=1.0, h=0.0):
    q = start * (1 - h); W = tau * (1 - h) * (start + new.sum(-1))
    for k in range(new.shape[-1]): q = np.maximum(q + new[..., k] * (1 - h) - c * m, 0.0); W = W + q
    return W


def fit(start, new, y, w):
    ok = start + new.sum(-1) > 1e-5; a, b, y, w = start[ok], new[ok], y[ok], w[ok]
    f = lambda v: (lambda mu: float((w * (mu - y * np.log(mu))).sum() / (w * y).sum()))(np.maximum(hours(a, b, np.exp(v[0]), np.exp(v[1])), 1e-9))  # noqa: E731
    r = min((minimize(f, [t0, c0], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-9, maxiter=600)) for t0 in (1., 2.2) for c0 in (-7., -5.5, -4.)), key=lambda r: r.fun).x; return float(np.exp(r[0])), float(np.exp(r[1]))


def world(s):
    Z = dict(np.load(OUT / f"line_{s}.npz")); NP = Z["NP"]; a, b = profile(Z); wt = np.broadcast_to(NP, (PAST, 4)); tau, c = fit(a[:PAST].ravel(), b[:PAST].reshape(-1, b.shape[-1]), Z["past"].ravel(), wt.ravel()); tot = lambda v: float((v * NP).sum()); W = np.array([tot(Z["plans"][:, i]) for i in range(len(PLANS))]); V = np.array([tot(hours(a[PAST:], b[PAST:], tau, c, m, h)) for m, h in PLANS]); L = np.array([tot(hours(a[:PAST], b[:PAST], tau, c, m, h)) for m, h in PLANS]); g = lambda v: 100 * (1 - v[1:8] / v[0]); B = W[BUDGET]; best = B.min(1); k = L[BUDGET].argmin(1); e = evaluate(Z)  # noqa: E731
    return dict(tau=tau, c=c, true=g(W).tolist(), fluid=g(V).tolist(), line=e["forecast"]["line"], missed=(100 * (B[np.arange(4), k] - best) / (W[0] - best)).tolist(), line_missed=e["budget"]["line"]["missed"], level=float(V[0] / W[0] - 1))


if __name__ == "__main__":
    R = {s: world(s) for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1)}; assert FUTURE == 100
    for s, r in R.items(): print(f"{s:>3} tau {r['tau']:5.1f} h, capacity {100 * r['c']:.2f}% of customers per hour | true {np.round(r['true'][:3])} fluid {np.round(r['fluid'][:3])} line {np.round(r['line'][:3])}", flush=True)
    A = {k: np.array([r[k] for r in R.values()]) for k in ("true", "fluid", "line", "missed", "line_missed")}; ci = lambda v: [float(v.mean()), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; er = lambda k, a, b: np.abs(A[k][:, a:b] - A["true"][:, a:b]).mean(1); S = dict(worlds=len(R), crews=dict(fluid=ci(er("fluid", 0, 3)), line=ci(er("line", 0, 3)), line_minus_fluid=ci(er("line", 0, 3) - er("fluid", 0, 3)), fluid_signed=ci((A["fluid"] - A["true"])[:, :3].mean(1)), line_signed=ci((A["line"] - A["true"])[:, :3].mean(1))), lines=dict(fluid=ci(er("fluid", 3, 7)), line=ci(er("line", 3, 7))), budget_missed=dict(fluid=ci(A["missed"].mean(1)), line=ci(A["line_missed"].mean(1)), line_minus_fluid=ci((A["line_missed"] - A["missed"]).mean(1))))  # noqa: E731
    name = "line_fluid" if len(R) == 20 else f"line_fluid_{sys.argv[1]}_{sys.argv[2]}"; (RES / f"{name}.json").write_text(json.dumps(S | dict(per_world={str(s): r for s, r in R.items()}), indent=1) + "\n"); print(json.dumps(S, indent=1))
