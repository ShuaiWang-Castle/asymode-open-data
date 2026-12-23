"""The size check: crews are worth what the size exponent says, and a forecaster's answer to a smaller storm is corrected by one number.

If repairs queue, the customer-hours of a storm obey W(A, m) = m W(A / m, 1). Across storms repaired with today's crews, let W grow like A^b. Then m times
the crews save 1 - m^(1 - b). For a forecaster f, let g be the exponent that its predictions miss (observed over predicted hours against size, on storms
it was not trained on). Its corrected answer is 1 - m^(1 - g) f(A / m) / f(A). The trivial forecaster f(A) = A gives g = b - 1: the first rule.

  slope      Poisson pseudo-likelihood of the hours, so a storm counts by its hours; unit = one crew pool in one storm
usage: python size_check.py dev <world> ... | show        (exploratory: worlds that were already read)
"""
from __future__ import annotations

import json
import sys

import numpy as np

import whatif as Q
import whatif_confirm as C

MS = np.array([1.25, 1.5, 2.0])
KINDS = C.KINDS + ["loglinear", "boost"]


def slope(size, y, offset=None, it=60):
    """Exponent of size in E[y] = exp(offset) c size^b."""
    o = np.zeros(len(y)) if offset is None else offset; X = np.c_[np.ones(len(y)), np.log(size)]; X[:, 1] -= np.average(X[:, 1], weights=y + 1e-9); b = np.array([np.log(y.sum() / np.exp(o).sum()), 0.0])
    for _ in range(it): mu = np.exp(np.clip(X @ b + o, -50, 50)); b = b + np.clip(np.linalg.solve((X * mu[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - mu)), -1, 1)
    return float(b[1])


def pools(v, pool): return np.stack([v[:, pool == q].sum(1) for q in np.unique(pool)], 1)


def sizes(Z):
    """Damage per pool as a share of its customers: known at the forecast (seen so far or expected, whichever is larger, plus expected), and measured afterwards
    (hourly rises of the net count added up)."""
    Y, N, pool, h = Z["Y"].astype(float), Z["N"], Z["pool"], Q.H0; e = np.exp(Z["X"].astype(float)); D = pools(np.maximum(Y[..., :h + 1].max(-1), e[..., :h].sum(-1)) * N + e[..., h:h + Q.T].sum(-1) * N, pool) / np.bincount(pool, N) + 1e-6; R = pools(np.clip(np.diff(Y[..., :h + Q.T + 1], axis=-1), 0, None).sum(-1) * N, pool) / np.bincount(pool, N) + 1e-6; return D, R


def hours(Z): return Z["Y"][..., Q.H0 + 1:Q.H0 + Q.T + 1].sum(-1).astype(float) * Z["N"]


def predictions(world, Z, tag, reps=C.R, storms=C.S):
    """[set, 1 + three shrunken sizes, storm, county] customer-hours after hour 12 for every storm, by forecaster."""
    import torch
    torch.set_num_threads(1); N, pool = Z["N"], Z["pool"]; W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); B0 = Q.inputs(dict(X=Z["X"], Y=Z["Y"]), np.arange(len(Z["Y"]))[None], N, pool); out = {}
    for kind in C.KINDS:
        K = torch.load(Q.OUT / (f"dev_{kind}.pt" if world == "base" else f"fit_{tag}_{kind}.pt"), weights_only=False); P = K.get("P", K); k = kind.split("-")[0]
        with torch.no_grad(): out[kind] = np.stack([np.stack([Q.roll(k, {q: v[r:r + 1] for q, v in P.items()}, C.limit(kind, C.shrink(B0, 1 / m))[1], W)[0].sum(-1).numpy() * N for m in (1.0, *MS)]) for r in range(reps)]).astype(np.float32)
    return out


def direct(Z, idx):
    import lightgbm as lgb
    N, pool = Z["N"], Z["pool"]; W = Q.around(N, pool); h0, T = Q.H0, Q.T; y = Z["Y"][..., h0 + 1:h0 + T + 1].sum(-1).astype(float); e = np.exp(Z["X"].astype(float)); V = np.stack([Z["Y"][..., h0], Z["Y"][..., :h0 + 1].max(-1), e[..., :h0].sum(-1), e[..., h0:h0 + T].sum(-1)], -1).astype(float)
    def feat(v): return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", W, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", W, v[..., 1:2] + v[..., 3:4])], -1).reshape(-1, 10) + 1e-5)
    out = {k: [] for k in ("loglinear", "boost")}
    for r, q in enumerate(idx):
        F, g = feat(V[q]), np.log(y[q].ravel() + 1e-5); b = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], g, rcond=None)[0]; G = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=r), lgb.Dataset(F, g), 200)
        out["loglinear"].append(np.stack([(np.exp(np.c_[np.ones(len(V) * len(N)), feat(V / m)[:, [8, 9, 0]]] @ b)).reshape(-1, len(N)) * N for m in (1.0, *MS)])); out["boost"].append(np.stack([np.exp(G.predict(feat(V / m), num_threads=1)).reshape(-1, len(N)) * N for m in (1.0, *MS)]))
    return {k: np.array(v, np.float32) for k, v in out.items()}


def answers(Z, idx, cal, test, preds, true):
    """Season savings (all test storms together) and mean error per storm: observed-size rule, forecasters as they are, forecasters after the check."""
    pool = Z["pool"]; D, R = sizes(Z); H = hours(Z); HP = pools(H, pool); wt = H[test].sum(1); wt = wt / wt.sum(); T = 100 * (true[:, 1:].sum(0) * -1 / true[:, 0].sum() + 1); Ts = 100 * (1 - true[:, 1:] / true[:, :1]); out = {"true": T.tolist()}
    e_season = lambda s: float(np.abs(s - T).mean()); e_storm = lambda s: float((np.abs(np.broadcast_to(s, Ts.shape) - Ts).mean(1) * wt).sum())  # noqa: E731
    for nm, S in (("size exponent, expected damage", D), ("size exponent, damage measured afterwards", R)):
        z = [100 * (1 - MS ** (1 - slope(S[c].ravel(), HP[c].ravel()))) for c in cal]; out[nm] = dict(saving=np.mean(z, 0).tolist(), season=float(np.mean([e_season(s) for s in z])), storm=float(np.mean([e_storm(s) for s in z])))
    for k, P in preds.items():
        raw, fix, g_ = [], [], []
        for r, c in enumerate(cal):
            p = P[r].astype(float); g = slope(D[c].ravel(), HP[c].ravel(), np.log(pools(p[0, c], pool).ravel() + 1e-9)); tot = p[:, test].sum(-1); f = MS[None] * (tot[1:] / tot[0]).T; season = MS * tot[1:].sum(1) / tot[0].sum(); raw.append((100 * (1 - season), 100 * (1 - f))); fix.append((100 * (1 - season * MS ** (-g)), 100 * (1 - f * MS[None] ** (-g)))); g_.append(g)
        out[k] = {nm: dict(saving=np.mean([a for a, _ in v], 0).tolist(), season=float(np.mean([e_season(a) for a, _ in v])), storm=float(np.mean([e_storm(b) for _, b in v]))) for nm, v in (("shrunk", raw), ("checked", fix))} | dict(slope=[float(np.mean(g_)), float(np.min(g_)), float(np.max(g_))])
    return out


def dev(*worlds):
    for w in worlds:
        t = "base" if w == "base" else C.nm(w); Z = dict(np.load(Q.OUT / f"data_{t}.npz")); nt = len(Z["plan0"]); n = len(Z["Y"]) - nt; idx = np.random.default_rng([C.S, 5]).permutation(n)[:C.S * 12].reshape(12, C.S)[:C.R] if w == "base" else np.arange(n).reshape(C.R, C.S); cal = [np.concatenate([idx[(r + 1) % C.R], idx[(r + 2) % C.R]]) for r in range(C.R)]; test = np.arange(n, n + nt); cut = lambda v: v[..., Q.H0 + 1:Q.H0 + Q.T + 1].sum(-1).astype(float) @ Z["N"]  # noqa: E731, B023
        true = np.stack([cut(Z["Y"][test])] + [cut(Z[f"plan{i}"]) for i in range(3)], 1); f = Q.OUT / f"size_{t}.npz"
        if sys.argv[1] == "fitdirect": np.savez(Q.OUT / f"size_direct_{t}.npz", **direct(Z, idx)); print(w, "direct", flush=True); continue
        P = predictions(w, Z, t) | dict(np.load(Q.OUT / f"size_direct_{t}.npz")); (Q.OUT / f"size_{t}.json").write_text(json.dumps(answers(Z, idx, cal, test, P, true))); print(w, "done", flush=True)


def show(*worlds):
    s = lambda v: "/".join(f"{x:.0f}" for x in v)  # noqa: E731
    for w in worlds:
        r = json.loads((Q.OUT / f"size_{'base' if w == 'base' else C.nm(w)}.json").read_text()); print(f"{w}: true {s(r['true'])}")
        for k, v in r.items():
            if k == "true": continue
            if "saving" in v: print(f"   {k:42s} {s(v['saving']):10s} season error {v['season']:4.1f}  per storm {v['storm']:4.1f}")
            else: print(f"   {k:10s} shrunk {s(v['shrunk']['saving']):10s} {v['shrunk']['season']:4.1f} {v['shrunk']['storm']:4.1f} | checked {s(v['checked']['saving']):10s} {v['checked']['season']:4.1f} {v['checked']['storm']:4.1f} | slope {v['slope'][0]:+.2f} [{v['slope'][1]:+.2f}, {v['slope'][2]:+.2f}]")


if __name__ == "__main__":
    a = sys.argv[1:]; {"dev": dev, "fitdirect": dev, "show": show}[a[0]](*a[1:])
