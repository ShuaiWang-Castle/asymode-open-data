"""Registered (notes/PROMISE_CREWS_SCOPE_20261223_ZH.md): restoration promises for crew levels that were never seen, in five repair worlds.

A promise bounds the hours until 90% of a county's customers are back. It is calibrated on storms repaired with today's crews (storms as units). For m
times the crews, T(A, m) = T(A / m, 1): the promise of the storm shrunk to 1/m, with the same calibration factor.
Compared: `today` (today's promise unchanged) and `divided` (today's promise divided by m).

Data: the storms of whatif_confirm.py. Training set r (60 storms) fits the forecaster, sets r + 1 and r + 2 calibrate, 200 other storms test.

usage: python promise_confirm.py run <world> | direct <world> | score | smoke
"""
from __future__ import annotations

import json
import sys

import numpy as np

import whatif as Q
import whatif_confirm as C
from probe import RES
from promise_dev import MIN, MS, bound, hours

ALL = (1.0, *MS)
LEVELS = (.8, .9)


def sets(r, reps, storms): return np.concatenate([np.arange(q * storms, (q + 1) * storms) for q in ((r + 1) % reps, (r + 2) % reps)])


def run(world, steps=300, tag=None, reps=C.R, storms=C.S):
    """Fit as in whatif_confirm.dyn (same seeds and settings); predicted hours for the calibration storms (today's crews) and the test storms (all levels)."""
    import torch
    torch.set_num_threads(2); t = tag or C.nm(world); Z = np.load(Q.OUT / f"data_{t}.npz"); N, pool = Z["N"], Z["pool"]; nt = len(Z["plan0"]); idx = np.arange(reps * storms).reshape(reps, storms); W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); inp = lambda i: Q.inputs(dict(X=Z["X"], Y=Z["Y"]), i, N, pool); B0, T0 = inp(idx), inp(np.arange(len(Z["Y"]) - nt, len(Z["Y"]))[None])  # noqa: E731
    for kind in C.KINDS:
        k, B = C.limit(kind, B0); P = {q: v[:reps].detach().clone().requires_grad_() for q, v in Q.init(k, 12, 3).items()}; opt = torch.optim.Adam(P.values(), lr=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, .003)
        for _ in range(steps): loss = (Q.roll(k, P, B, W) - B["y"]).abs().mean((1, 2, 3)); opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step()
        torch.save({q: v.detach() for q, v in P.items()}, Q.OUT / f"fit_{t}_{kind}.pt"); hc, ht = [], []
        with torch.no_grad():
            for r in range(reps):
                p1 = {q: v[r:r + 1].detach() for q, v in P.items()}
                def pred(B):
                    y = Q.roll(k, p1, C.limit(kind, B)[1], W)[0].numpy(); return hours(np.concatenate([B["p0"][0].numpy()[..., None], y], -1))
                hc.append(pred(inp(sets(r, reps, storms)[None]))); ht.append([pred(T0 if m == 1 else C.shrink(T0, 1 / m)) for m in ALL])
        np.savez_compressed(Q.OUT / f"hours_{t}_{kind}.npz", cal=np.array(hc, np.float32), test=np.array(ht, np.float32)); print(f"{world}, {kind}: done", flush=True)


def direct(world, tag=None, reps=C.R, storms=C.S):
    """No dynamics: the hours themselves from the damage seen and expected, own and around (features of whatif.black)."""
    import lightgbm as lgb
    t = tag or C.nm(world); Z = np.load(Q.OUT / f"data_{t}.npz"); N, pool = Z["N"], Z["pool"]; nt = len(Z["plan0"]); W = Q.around(N, pool); h0, h1 = Q.H0, Q.H0 + Q.T + 1; T = hours(Z["Y"][..., h0:h1]); tt = np.arange(len(T) - nt, len(T))
    def feat(q, m=1.0):
        e, Y = np.exp(Z["X"][q]), Z["Y"][q]; v = np.stack([Y[..., h0], Y[..., :h0 + 1].max(-1), e[..., :h0].sum(-1), e[..., h0:h0 + Q.T].sum(-1)], -1).astype(float) / m; return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", W, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", W, v[..., 1:2] + v[..., 3:4])], -1) + 1e-5)
    out = {k: ([], []) for k in ("loglinear", "boost")}
    for r in range(reps):
        q = np.arange(r * storms, (r + 1) * storms); k = Z["Y"][q][..., h0] >= MIN / 2; F, y = feat(q)[k], np.log(T[q][k]); b = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], y, rcond=None)[0]; g = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=r), lgb.Dataset(F, y), 200)
        for name, f in (("loglinear", lambda x: x[..., [8, 9, 0]] @ b[1:] + b[0]), ("boost", lambda x: g.predict(x.reshape(-1, 10), num_threads=1).reshape(x.shape[:-1]))):
            out[name][0].append(np.exp(f(feat(sets(r, reps, storms))))); out[name][1].append([np.exp(f(feat(tt, m))) for m in ALL])
    for k, (c, h) in out.items(): np.savez_compressed(Q.OUT / f"hours_{t}_{k}.npz", cal=np.array(c, np.float32), test=np.array(h, np.float32))
    print(f"{world}: direct forecasters done", flush=True)


def kept(t, kind, reps, storms):
    """Share of promises kept per training set, crew level, storm; median promise. [level][way] -> arrays [reps, crews, storms]"""
    Z = np.load(Q.OUT / f"data_{t}.npz"); nt = len(Z["plan0"]); h0, h1 = Q.H0, Q.H0 + Q.T + 1; T = hours(Z["Y"][..., h0:h1]); true = np.stack([T[-nt:]] + [hours(Z[f"plan{i}"][..., h0:h1]) for i in range(3)]); use = Z["Y"][-nt:, :, h0] >= MIN; n = use.sum(1); H = np.load(Q.OUT / f"hours_{t}_{kind}.npz"); out = {}
    for lv in LEVELS:
        for way in ("today", "divided", "shrunk"):
            K, M = np.full((reps, len(ALL), nt), np.nan), np.zeros((reps, len(ALL)))
            for r in range(reps):
                q = sets(r, reps, storms); ok = Z["Y"][q][..., h0] >= MIN / 2; s = np.broadcast_to(np.arange(len(q))[:, None], ok.shape)[ok]; lam = bound(np.log(T[q][ok] / H["cal"][r][ok]), None, s, np.ones(1), lv)[0]
                for i, m in enumerate(ALL):
                    u = H["test"][r, i if way == "shrunk" else 0] * np.exp(lam) / (m if way == "divided" else 1); k = (true[i] <= np.maximum(u, 1)) | (u >= 109); K[r, i] = np.where(n > 0, (k & use).sum(1) / np.maximum(n, 1), np.nan); M[r, i] = np.median(np.minimum(u[use], 109))
            out[lv, way] = (K, M)
    return out


def score(worlds=C.WORLDS, B=2000, tag=None, reps=C.R, storms=C.S):
    names = C.KINDS + ["loglinear", "boost"]; rng = np.random.default_rng(1); D = {w: {k: kept(tag or C.nm(w), k, reps, storms) for k in names} for w in worlds}; res = dict(levels={}); draws = {}
    for w in worlds:                                                                    # one draw of storms and training sets per world, shared by everything
        ok = np.flatnonzero(~np.isnan(D[w][names[0]][LEVELS[0], "today"][0][0, 0])); draws[w] = (rng.multinomial(reps, np.ones(reps) / reps, B) / reps, rng.multinomial(len(ok), np.ones(len(ok)) / len(ok), B) / len(ok), ok)
    def gap(k, lv, way, i):                                                             # kept with crews x m minus kept today, mean over worlds: value and bootstrap draws
        v, z = [], []
        for w in worlds:
            K = D[w][k][lv, way][0]; cr, cs, ok = draws[w]; d = (K[:, i].mean(1) if np.ndim(i) else K[:, i])[:, ok] - K[:, 0][:, ok]; v.append(d.mean()); z.append(np.einsum("br,rs,bs->b", cr, d, cs))
        return float(np.mean(v)), np.mean(z, 0)
    f = lambda v, z, a=.05: [round(100 * v, 2), *(100 * np.quantile(z, [a, 1 - a])).round(2).tolist()]  # noqa: E731
    for lv in LEVELS:
        out = {}
        for k in names:
            out[k] = {way: dict(kept=[round(100 * float(np.mean([np.nanmean(D[w][k][lv, way][0][:, i]) for w in worlds])), 1) for i in range(len(ALL))], promise=[round(float(np.mean([D[w][k][lv, way][1][:, i].mean() for w in worlds])), 1) for i in range(len(ALL))], change=f(*gap(k, lv, way, [1, 2, 3])), change_x2=f(*gap(k, lv, way, 3))) for way in ("today", "divided", "shrunk")}
            print(f"level {lv:.0%}, {k:12s}" + " | ".join(f"{way}: kept " + "/".join(f"{x:.0f}" for x in v["kept"]) + ", h " + "/".join(f"{x:.0f}" for x in v["promise"]) + f", change {v['change'][0]:+.1f} [{v['change'][1]:+.1f}, {v['change'][2]:+.1f}]" for way, v in out[k].items()), flush=True)
        res["levels"][str(lv)] = out
    res["by_world"] = {w: {k: {way: (100 * np.nanmean(D[w][k][.8, way][0], (0, 2))).round(1).tolist() for way in ("today", "divided", "shrunk")} for k in names} for w in worlds}; c = res["levels"]["0.8"]["shared-w"]["shrunk"]["change"]; res["primary"] = dict(change=c, passed=bool(c[1] > -5 and c[2] < 5)); print("PRIMARY: shared-w, level 80%, shrunk, change of the kept share, mean over the three crew levels and the worlds, 90% interval", c, "->", "within 5 points" if res["primary"]["passed"] else "not shown to stay within 5 points")
    (RES / f"promise_confirm{'_' + tag if tag else ''}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        t = "confirm_smoke"; {"run": lambda: run("base", 5, t, 2, 10), "direct": lambda: direct("base", t, 2, 10), "score": lambda: score(["base"], 200, t, 2, 10)}[a[1]]()
    else: {"run": lambda: run(a[1]), "direct": lambda: direct(a[1]), "score": score}[a[0]]()
