"""Exploratory: restoration promises for crew levels that were never seen (base world, development storms of whatif_dev.py).

A promise is an upper bound on the hours until 90% of a county's customers are back (outage at or below a tenth of its peak for good). It is calibrated on
storms repaired with today's crews. For m times the crews, the exchange says T(A, m) = T(A / m, 1): take the promise for the storm shrunk to 1/m.

  today      the promise for today's crews, unchanged
  divided    today's promise divided by m (every repair m times faster)
  shrunk     the promise for the storm of size 1/m, same calibration factor
  shrunk, by size   the same, calibrated on counties of similar predicted size (weights fall with the distance in log size)
  oracle     calibrated on storms that really were repaired with m times the crews (not available in practice)

usage: python promise_dev.py oracle | run <kind> ...
"""
from __future__ import annotations

import sys

import numpy as np

import whatif as Q
import whatif_dev as V

MS, LEVEL, NCAL, MIN = (1.25, 1.5, 2.0), .8, 60, .01


def hours(P):
    """Hours after the origin until the outage stays at or below a tenth of its peak (peak over the whole path, origin included); 109 if never."""
    top = P.max(-1, keepdims=True); late = P > .1 * top; n = P.shape[-1]; last = np.where(late.any(-1), n - 1 - late[..., ::-1].argmax(-1), 0); return np.where(last >= n - 1, 109, last + 1).astype(float)


def oracle():
    """The calibration storms repaired again with m times the crews."""
    import jobsim as J
    F = dict(np.load(J.BANK)); Z = np.load(Q.OUT / "data_base.npz"); N, pool = Z["N"], Z["pool"]; C = J.crews(N, pool, J.CREWS); idx = calibration(); want = set(idx.tolist()); out = {}; n = k = 0
    while len(out) < len(want):
        s = J.storm(N, pool, F, np.random.default_rng([20261222, k])); k += 1; P = J.repair(s, N, pool, C)["out"] / N[:, None]
        if (P[:, :Q.H0 + 1].max(1) * N).sum() / N.sum() < .003: continue
        if n in want: assert np.allclose(P, Z["Y"][n], atol=1e-5); out[n] = [J.repair(s, N, pool, C, m=m)["out"] / N[:, None] for m in MS]
        n += 1
    np.savez_compressed(Q.OUT / "dev_calibration.npz", idx=idx, Z=np.array([out[i] for i in idx], np.float32)); print(len(idx), "calibration storms repaired with more crews")


def calibration():
    n = 1200; return np.random.default_rng([V.S, 5]).permutation(n)[V.S * 12:V.S * 12 + 2 * NCAL]


def bound(score, size, storm, target, level=LEVEL, width=None):
    """Smallest factor whose weighted share of broken promises (storms as units, one worst-case storm added) stays below 1 - level."""
    u, k = np.unique(storm, return_inverse=True); n = np.bincount(k); o = np.argsort(score); s, kk = score[o], k[o]
    if width is None: w = (1 / n[k])[o]; left = w.sum() - np.cumsum(w); g = np.flatnonzero((1 + left) / (len(u) + 1) <= 1 - level); return np.full(len(target), s[g[0]] if len(g) else np.inf)
    out = np.empty(len(target)); lz = np.log(size)[o]
    for q, t in enumerate(np.log(target)):
        w = np.exp(-.5 * ((lz - t) / width) ** 2); big = np.bincount(kk, w, len(u)); top = big.max(); left = w.sum() - np.cumsum(w); g = np.flatnonzero((top + left) / (w.sum() + top) <= 1 - level); out[q] = s[g[0]] if len(g) else np.inf
    return out


def run(kinds):
    import torch
    torch.set_num_threads(2); Z, D, O = np.load(Q.OUT / "data_base.npz"), np.load(Q.OUT / "dev_storms.npz"), np.load(Q.OUT / "dev_calibration.npz"); N, pool = Z["N"], Z["pool"]; idx = calibration(); assert (O["idx"] == idx).all(); W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); h0, h1 = Q.H0, Q.H0 + Q.T + 1
    true = {1.0: hours(D["Y"][..., h0:h1])} | {m: hours(D["Z"][:, i, :, h0:h1]) for i, m in enumerate(MS)}; tc = {1.0: hours(Z["Y"][idx][..., h0:h1])} | {m: hours(O["Z"][:, i, :, h0:h1]) for i, m in enumerate(MS)}; p0, c0 = D["Y"][..., h0], Z["Y"][idx][..., h0]; use = p0 >= MIN; st = np.broadcast_to(np.arange(len(p0))[:, None], p0.shape); cs = np.broadcast_to(np.arange(len(idx))[:, None], c0.shape)
    print(f"{use.sum()} counties in {len(np.unique(st[use]))} storms; true hours to 90%, median: " + ", ".join(f"x{m:g} {np.median(v[use]):.0f}" for m, v in true.items()))
    for kind in kinds:
        P = torch.load(Q.OUT / f"dev_{kind}.pt", weights_only=False)["P"]; res = {}
        for r in range(V.R):
            p1 = {q: v[r:r + 1] for q, v in P.items()}
            def pred(X, Y, m=1.0):
                B = V.inputs(dict(X=X, Y=Y), np.arange(len(Y))[None], N, pool); B = V.shrink(B, 1 / m) if m != 1 else B
                with torch.no_grad(): y = V.roll(V.limit(kind, B)[0], p1, V.limit(kind, B)[1], W)[0].numpy()
                y = np.concatenate([B["p0"][0].numpy()[..., None], y], -1); return hours(y), y.max(-1)
            hc, sc = pred(Z["X"][idx], Z["Y"][idx]); ok = c0 >= MIN / 2; sco = {m: np.log(tc[m][ok] / hc[ok]) for m in tc}; hd, sd = pred(D["X"], D["Y"]); lam = bound(sco[1.0], None, cs[ok], np.ones(1))[0]
            for m in (1.0, *MS):
                hm, sm = pred(D["X"], D["Y"], m); ho, _ = pred(Z["X"][idx], Z["Y"][idx], m); U = {"today": hd * np.exp(lam), "divided": hd * np.exp(lam) / m, "shrunk": hm * np.exp(lam)}; b = np.full(p0.shape, np.nan); b[use] = bound(sco[1.0], sc[ok], cs[ok], sm[use], width=.5); U["shrunk, by size"] = hm * np.exp(b); lo = bound(np.log(tc[m][ok] / ho[ok]), None, cs[ok], np.ones(1))[0]; U["oracle"] = ho_test(hm, lo)
                for q, u in U.items():
                    kept = (true[m] <= np.maximum(u, 1)) | (u >= 109); g = pd_mean(kept[use], st[use]); res.setdefault((q, m), []).append((g, float(np.median(np.minimum(u, 109)[use])), float(np.mean(u[use] >= 109))))
        print(kind)
        for q in ("today", "divided", "shrunk", "shrunk, by size", "oracle"): print(f"   {q:16s}" + " | ".join(f"x{m:g}: kept {100 * np.mean([v[0] for v in res[q, m]]):5.1f}%, median promise {np.mean([v[1] for v in res[q, m]]):5.1f} h" + (f", none {100 * np.mean([v[2] for v in res[q, m]]):.0f}%" if np.mean([v[2] for v in res[q, m]]) > .005 else "") for m in (1.0, *MS)), flush=True)


def direct(levels=(.8, .9)):
    """No dynamics: the hours themselves from the damage seen and expected, own and around; T(A, m) = T(A / m, 1), nothing is multiplied back."""
    import lightgbm as lgb
    Z, D = np.load(Q.OUT / "data_base.npz"), np.load(Q.OUT / "dev_storms.npz"); N, pool = Z["N"], Z["pool"]; idx = calibration(); W = Q.around(N, pool); eps = 1e-5; h0, h1 = Q.H0, Q.H0 + Q.T + 1; fit = np.random.default_rng([V.S, 5]).permutation(1200)[:V.S * 12].reshape(12, V.S)[:V.R]
    def feat(X, Y, m=1.0):
        e = np.exp(X); v = np.stack([Y[..., h0], Y[..., :h0 + 1].max(-1), e[..., :h0].sum(-1), e[..., h0:h0 + Q.T].sum(-1)], -1).astype(float) / m; return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", W, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", W, v[..., 1:2] + v[..., 3:4])], -1) + eps)
    true = {1.0: hours(D["Y"][..., h0:h1])} | {m: hours(D["Z"][:, i, :, h0:h1]) for i, m in enumerate(MS)}; use = D["Y"][..., h0] >= MIN; st = np.broadcast_to(np.arange(len(use))[:, None], use.shape); ok = Z["Y"][idx][..., h0] >= MIN / 2; cs = np.broadcast_to(np.arange(len(idx))[:, None], ok.shape); T = hours(Z["Y"][..., h0:h1])
    for name in ("loglinear", "boost"):
        res = {}
        for r in range(V.R):
            q = fit[r]; k = Z["Y"][q][..., h0] >= MIN / 2; F, t = feat(Z["X"][q], Z["Y"][q])[k], np.log(T[q][k])
            if name == "loglinear": b = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], t, rcond=None)[0]; f = lambda x: x[..., [8, 9, 0]] @ b[1:] + b[0]  # noqa: E731
            else: g = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=r), lgb.Dataset(F, t), 200); f = lambda x: g.predict(x.reshape(-1, 10), num_threads=1).reshape(x.shape[:-1])  # noqa: E731
            sc = T[idx][ok] / np.exp(f(feat(Z["X"][idx], Z["Y"][idx]))[ok])
            for lv in levels:
                lam = bound(np.log(sc), None, cs[ok], np.ones(1), lv)[0]
                for m in (1.0, *MS):
                    h = np.exp(f(feat(D["X"], D["Y"])) + lam)
                    for n_, u in (("today", h), ("divided", h / m), ("shrunk", np.exp(f(feat(D["X"], D["Y"], m)) + lam))): res.setdefault((lv, n_, m), []).append((pd_mean((true[m] <= np.maximum(u, 1))[use] | (u[use] >= 109), st[use]), float(np.median(np.minimum(u[use], 109)))))
        for lv in levels:
            print(f"{name}, level {lv:.0%}")
            for n_ in ("today", "divided", "shrunk"): print(f"   {n_:8s}" + " | ".join(f"x{m:g}: kept {100 * np.mean([v[0] for v in res[lv, n_, m]]):5.1f}%, {np.mean([v[1] for v in res[lv, n_, m]]):5.1f} h" for m in (1.0, *MS)), flush=True)


def ho_test(h, lam): return h * np.exp(lam)


def pd_mean(x, g):
    u, k = np.unique(g, return_inverse=True); return float((np.bincount(k, x) / np.bincount(k)).mean())


if __name__ == "__main__":
    a = sys.argv[1:]; {"oracle": oracle, "direct": direct, "run": lambda: run(a[1:])}[a[0]]()
