"""One budget, crews or lines? (decision task A; predict, then optimise)

The same money buys twice the crews, or lines that avoid a share H of the damage, or any mix: crews x (1 + t) and (1 - t) H less damage, t = 0, 1/4, 1/2,
3/4, 1; H = 10, 20, 30, 40%. The plan is fixed before the season. A planner has 60 past storms and a forecaster trained on them, predicts the total
customer-hours of these storms under every mix, and takes the mix with the smallest total. The mix is then judged on 100 other storms, repaired fault by
fault. Loss = share of the possible saving that is missed.

  readings     exchange (m times the storm of size (1 - h) / m); crews do nothing; every repair m times faster; crew multiplier inside the load
usage: python budget.py truth <world> | plan <world> | score <world> ...
"""
from __future__ import annotations

import json
import sys

import numpy as np

import whatif as Q
import whatif_confirm as C
from probe import RES

HS, TS = (.1, .2, .3, .4), (0., .25, .5, .75, 1.)
GRID = [(1.0, 0.0)] + [(1 + t, (1 - t) * H) for H in HS for t in TS[:-1]] + [(2.0, 0.0)]    # no plan; the mixes; all crews
IDX = np.array([[1 + 4 * i + j for j in range(4)] + [17] for i in range(4)])                 # [H, t] -> column of GRID
N_FUTURE, SEED = 100, 20261501
WAYS = ("exchange", "no effect", "faster", "inside the load")


def tag(w): return "base" if w == "base" else C.nm(w)


def truth(world):
    import jobsim as J
    F = dict(np.load(J.BANK)); w = dict(Q.WORLDS[world]); c = w.pop("c", J.CREWS); N, pool = J.region(np.random.default_rng(20261222)); K = J.crews(N, pool, c); A = []; k = 0; cut = lambda o: o[:, Q.H0 + 1:Q.H0 + Q.T + 1].sum()  # noqa: E731
    while len(A) < N_FUTURE:
        s = J.storm(N, pool, F, np.random.default_rng([SEED, k])); k += 1; o = J.repair(s, N, pool, K, **w)["out"]
        if o[:, :Q.H0 + 1].max(1).sum() / N.sum() < .003: continue
        A.append([cut(o)] + [cut(J.repair(s, N, pool, K, harden=np.full(len(N), h) if h else None, m=m, **w)["out"]) for m, h in GRID[1:]])
    np.save(Q.OUT / f"budget_truth_{tag(world)}.npy", np.array(A)); print(f"{world}: {len(A)} future storms", flush=True)


def catalogue(world):
    Z = np.load(Q.OUT / f"data_{tag(world)}.npz"); n = len(Z["Y"]) - len(Z["plan0"]); idx = np.random.default_rng([C.S, 5]).permutation(n)[:C.S * 12].reshape(12, C.S)[:C.R] if world == "base" else np.arange(C.R * C.S).reshape(C.R, C.S); return Z, idx


def plan(world):
    """Predicted total customer-hours of the 60 past storms under every mix: [reading, set, mix] per forecaster."""
    import torch
    torch.set_num_threads(2); Z, idx = catalogue(world); N, pool = Z["N"], Z["pool"]; W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); out = {}
    for kind in C.KINDS:
        K = torch.load(Q.OUT / (f"dev_{kind}.pt" if world == "base" else f"fit_{tag(world)}_{kind}.pt"), weights_only=False); P = K.get("P", K); A = np.full((len(WAYS), C.R, len(GRID)), np.nan)
        with torch.no_grad():
            for r in range(C.R):
                p1 = {q: v[r:r + 1] for q, v in P.items()}; B = Q.inputs(dict(X=Z["X"], Y=Z["Y"]), idx[r][None], N, pool); k = kind.split("-")[0]; tot = lambda s, **kw: float((Q.roll(k, p1, C.limit(kind, C.shrink(B, s))[1], W, **kw)[0].sum((0, -1)).numpy() * N).sum())  # noqa: B023, E731
                for g, (m, h) in enumerate(GRID): A[0, r, g] = m * tot((1 - h) / m); A[1, r, g] = tot(1 - h); A[2, r, g] = tot(1 - h, faster=m); A[3, r, g] = tot(1 - h, m=m) if k in ("own", "frozen", "shared") else np.nan
        out[kind] = A
    np.savez(Q.OUT / f"budget_plan_{tag(world)}.npz", **out); print(f"{world}: planned", flush=True)


def direct(world):
    import lightgbm as lgb
    Z, idx = catalogue(world); N, pool = Z["N"], Z["pool"]; W = Q.around(N, pool); h0, T = Q.H0, Q.T; y = Z["Y"][..., h0 + 1:h0 + T + 1].sum(-1).astype(float); eps = 1e-5
    def feat(q, s=1.0):
        e, Y = np.exp(Z["X"][q]), Z["Y"][q]; v = np.stack([Y[..., h0], Y[..., :h0 + 1].max(-1), e[..., :h0].sum(-1), e[..., h0:h0 + T].sum(-1)], -1).astype(float) * s; return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", W, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", W, v[..., 1:2] + v[..., 3:4])], -1).reshape(-1, 10) + eps)
    out = {k: np.full((len(WAYS), C.R, len(GRID)), np.nan) for k in ("loglinear", "boost")}
    for r in range(C.R):
        q = idx[r]; F, g = feat(q), np.log(y[q].ravel() + eps); b = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], g, rcond=None)[0]; G = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=r), lgb.Dataset(F, g), 200)
        f = {"loglinear": lambda s: float((np.exp(np.c_[np.ones(len(F)), feat(q, s)[:, [8, 9, 0]]] @ b).reshape(len(q), -1) @ N).sum()), "boost": lambda s: float((np.exp(G.predict(feat(q, s), num_threads=1)).reshape(len(q), -1) @ N).sum())}  # noqa: B023
        for k in f:
            for g_, (m, h) in enumerate(GRID): out[k][0, r, g_] = m * f[k]((1 - h) / m); out[k][1, r, g_] = f[k](1 - h); out[k][2, r, g_] = f[k](1 - h) / m
    np.savez(Q.OUT / f"budget_direct_{tag(world)}.npz", **out); print(f"{world}: direct forecasters planned", flush=True)


def loss(A, total):
    """Chosen mix per budget line and the share of the possible saving it misses."""
    V = total[IDX]; c = np.nanargmin(A[IDX], 1); best = V.min(1); return c, (V[np.arange(4), c] - best) / (total[0] - best)


def score(*worlds):
    for w in worlds:
        T = np.load(Q.OUT / f"budget_truth_{tag(w)}.npy").sum(0); P = {**np.load(Q.OUT / f"budget_plan_{tag(w)}.npz"), **np.load(Q.OUT / f"budget_direct_{tag(w)}.npz")}; print(f"{w}: true saving of the five mixes (0, 1/4, 1/2, 3/4, all crews): " + " | ".join(f"H {int(100 * H)}%: " + "/".join(f"{100 * (1 - T[j] / T[0]):.0f}" for j in IDX[i]) for i, H in enumerate(HS)))
        for k, A in P.items(): print(f"   {k:10s}" + " | ".join(f"{way}: loss " + "/".join(f"{x:.0f}" for x in 100 * np.mean([loss(A[i, r], T)[1] for r in range(C.R)], 0)) + f" = {100 * np.mean([loss(A[i, r], T)[1] for r in range(C.R)]):.1f}%" for i, way in enumerate(WAYS) if np.isfinite(A[i]).all()))
        for nm, t in (("all lines", 0), ("half and half", 2), ("all crews", 4)): V = T[IDX]; print(f"   {nm}: loss " + "/".join(f"{x:.0f}" for x in 100 * (V[:, t] - V.min(1)) / (T[0] - V.min(1))))


if __name__ == "__main__":
    a = sys.argv[1:]; {"truth": truth, "plan": plan, "direct": direct, "score": score}[a[0]](*a[1:])
