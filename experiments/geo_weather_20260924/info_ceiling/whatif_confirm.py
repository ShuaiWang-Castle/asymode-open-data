"""Registered confirmation (notes/WHATIF_SCOPE_20261222_ZH.md, amendment 1): crews are valued by shrinking the storm, W(A, m) = m W(A / m, 1).

Five worlds never run before (largest first, oldest first, no outside help, half the crews, twice the crews), new storms, 60 training storms, 6 training
sets, 200 test storms each. Seven forecasters; every one is asked in the same way (exchange) and in the ways one would use without the law (alternatives).

  forecasters  none, own, frozen, shared: the restoration network sees the clock and the current damage rate, not the storm's maximum; contagion: the
               full inputs (its better version on the development storms); loglinear, boost: no dynamics
  exchange     crews x m = m times the storm of size 1/m; hardening = a smaller storm; sharing = another pooling matrix
  alternatives crews do nothing; every repair m times faster; the crew multiplier inside the load (own, frozen, shared)

usage: python whatif_confirm.py data <world> | dyn <world> | black <world> | score | smoke
"""
from __future__ import annotations

import json
import sys

import numpy as np

import whatif as Q
from probe import RES

R, S, NT, SEED = 6, 60, 200, 20261401
WORLDS = ["largest first", "oldest first", "no outside help", "half the crews", "twice the crews"]
KINDS = ["none-w", "own-w", "contagion", "frozen-w", "shared-w"]
CREW = [0, 1, 2]


def nm(w): return "confirm_" + w.replace(" ", "_")


def data(world, n_test=NT, n_train=R * S, tag=None):
    import jobsim as J
    F = dict(np.load(J.BANK)); w = dict(Q.WORLDS[world]); c = w.pop("c", J.CREWS); rng = np.random.default_rng(20261222); N, pool = J.region(rng); C = J.crews(N, pool, c); X, Y, Z = [], [], []; k = 0
    while len(Y) < n_train + n_test:
        s = J.storm(N, pool, F, np.random.default_rng([SEED, k])); k += 1; P = J.repair(s, N, pool, C, **w)["out"] / N[:, None]
        if (P[:, :Q.H0 + 1].max(1) * N).sum() / N.sum() < .003: continue
        X.append(s["x"]); Y.append(P)
        if len(Y) > n_train:
            z = []
            for p in Q.PLANS:
                m, h, g = Q.plan(p, pool, N); z.append(J.repair(s, N, pool, C, harden=h, m=m, share=g, **w)["out"] / N[:, None])
            Z.append(z)
    Z = np.array(Z, np.float32); np.savez_compressed(Q.OUT / f"data_{tag or nm(world)}.npz", N=N, pool=pool, X=np.array(X, np.float32), Y=np.array(Y, np.float32), **{f"plan{i}": Z[:, i] for i in range(6)}); print(f"{world}: {len(Y)} storms", flush=True)


def limit(kind, B):
    import torch
    k, *o = kind.split("-"); return k, (dict(B, z=B["z"] * torch.tensor([1., 0., 1., 1.])) if o else B)


def shrink(B, k):
    """The same storm with a share k (one number, or one per county) of the damage, wherever the size of the storm enters the model."""
    import torch
    k = torch.as_tensor(np.broadcast_to(np.asarray(k, np.float32), B["p0"].shape[-1:]).copy()); l = torch.log(k)[:, None]; z = B["z"].clone(); z[..., 0] += l / 3; z[..., 1] += l / 1.5; return dict(B, x=B["x"] + l, z=z, p0=B["p0"] * k, D0=B["D0"] * k)


def dyn(world, steps=300, tag=None, reps=R, storms=S):
    """Fit and ask the dynamic models. Saved: customer share-hours after the origin [reading, set, storm, base + plans], reading 0 = exchange, 1 = the
    crew multiplier inside the load, 2 = every repair m times faster."""
    import torch
    torch.set_num_threads(2); t = tag or nm(world); Z = np.load(Q.OUT / f"data_{t}.npz"); N, pool = Z["N"], Z["pool"]; nt = len(Z["plan0"]); idx = np.arange(reps * storms).reshape(reps, storms); W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); B0 = Q.inputs(dict(X=Z["X"], Y=Z["Y"]), idx, N, pool); T0 = Q.inputs(dict(X=Z["X"][-nt:], Y=Z["Y"][-nt:]), np.arange(nt)[None], N, pool)
    for kind in KINDS:
        k, B = limit(kind, B0); P = {q: v[:reps].detach().clone().requires_grad_() for q, v in Q.init(k, 12, 3).items()}; opt = torch.optim.Adam(P.values(), lr=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, .003); h = []
        for _ in range(steps): loss = (Q.roll(k, P, B, W) - B["y"]).abs().mean((1, 2, 3)); opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step(); h.append(float(loss.detach().mean()))
        A = np.full((3, reps, nt, 7), np.nan); fe = np.zeros((reps, nt))
        with torch.no_grad():
            for r in range(reps):
                p1 = {q: v[r:r + 1].detach() for q, v in P.items()}; run = lambda B, **kw: Q.roll(k, p1, limit(kind, B)[1], W, **kw)[0]; y = run(T0); A[:, r, :, 0] = y.sum(-1).numpy() @ N; fe[r] = np.average((y - T0["y"][0]).abs().mean(-1).numpy(), axis=1, weights=N)  # noqa: E731
                for i, p in enumerate(Q.PLANS):
                    m, h_, g = Q.plan(p, pool, N); tot = lambda B, **kw: run(B, **kw).sum(-1).numpy() @ N  # noqa: E731
                    if m != 1: A[0, r, :, 1 + i] = m * tot(shrink(T0, 1 / m)); A[1, r, :, 1 + i] = tot(T0, m=m); A[2, r, :, 1 + i] = tot(T0, faster=m)
                    else: A[:, r, :, 1 + i] = tot(shrink(T0, 1 - h_)) if h_ is not None else tot(T0, W2=torch.as_tensor(Q.around(N, pool, g), dtype=torch.float32))
        np.savez(Q.OUT / f"ans_{t}_{kind}.npz", A=A, forecast_error=fe); print(f"{world}, {kind}: fitted, last tenth of the steps {h[-max(steps // 10, 1) - 1] - h[-1]:+.1e}", flush=True)


def black(world, tag=None, storms=S):
    """The two forecasters without dynamics (same inputs and settings as whatif.black) on the same training sets; asked by the exchange only."""
    import lightgbm as lgb
    t = tag or nm(world); Z = np.load(Q.OUT / f"data_{t}.npz"); N, pool = Z["N"], Z["pool"]; nt = len(Z["plan0"]); reps = (len(Z["Y"]) - nt) // storms; X, Y = Z["X"], Z["Y"]; e = np.exp(X); V = np.stack([Y[..., Q.H0], Y[..., :Q.H0 + 1].max(-1), e[..., :Q.H0].sum(-1), e[..., Q.H0:Q.H0 + Q.T].sum(-1)], -1).astype(float); y = Y[..., Q.H0 + 1:Q.H0 + Q.T + 1].sum(-1).astype(float); W = Q.around(N, pool); eps = 1e-5; vt = V[-nt:]
    def feat(v, w): return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", w, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", w, v[..., 1:2] + v[..., 3:4])], -1).reshape(-1, 10) + eps)
    A = {k: np.full((3, reps, nt, 7), np.nan) for k in ("loglinear", "boost")}
    for r in range(reps):
        q = np.arange(r * storms, (r + 1) * storms); F, g = feat(V[q], W), np.log(y[q].ravel() + eps); G = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=r), lgb.Dataset(F, g), 200); c = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], g, rcond=None)[0]
        f = {"boost": lambda v, w: np.exp(G.predict(feat(v, w), num_threads=1)).reshape(nt, -1) @ N, "loglinear": lambda v, w: np.exp(np.c_[np.ones(nt * len(N)), feat(v, w)[:, [8, 9, 0]]] @ c).reshape(nt, -1) @ N}
        for k in f:
            A[k][0, r, :, 0] = f[k](vt, W)
            for i, p in enumerate(Q.PLANS): m, h, g_ = Q.plan(p, pool, N); A[k][0, r, :, 1 + i] = m * f[k](vt / m if h is None else vt * (1 - h)[None, :, None], W if g_ is None else Q.around(N, pool, g_))
    for k, v in A.items(): np.savez(Q.OUT / f"ans_{t}_{k}.npz", A=v)
    print(f"{world}: loglinear and boost done", flush=True)


def load(t):
    Z = np.load(Q.OUT / f"data_{t}.npz"); N = Z["N"].astype(float); nt = len(Z["plan0"]); cut = lambda Y: Y[..., Q.H0 + 1:Q.H0 + Q.T + 1].sum(-1).astype(float) @ N; b = cut(Z["Y"][-nt:]); true = 1 - np.stack([cut(Z[f"plan{i}"]) for i in range(6)], 1) / b[:, None]; M = [0, 0, 0]; ms = [Q.plan(p, Z["pool"], N)[0] for p in Q.PLANS]; out = {}
    for k in KINDS + ["loglinear", "boost"]:
        f = np.load(Q.OUT / f"ans_{t}_{k}.npz"); A = f["A"]; s = 1 - A[..., 1:] / A[..., :1]; e = lambda v: np.abs(v - true[None])  # noqa: E731
        alt = {"no effect": e(np.zeros_like(s[0]))[..., CREW], "faster": e(s[2] if np.isfinite(s[2]).all() else np.broadcast_to(1 - 1 / np.array(ms, float), s[0].shape))[..., CREW]}
        if k.split("-")[0] in ("own", "frozen", "shared"): alt["inside the load"] = e(s[1])[..., CREW]
        out[k] = dict(e=e(s[0]), pred=s[0], alt=alt, fe=f["forecast_error"] if "forecast_error" in f else None)
    return b / b.sum(), true, out


def score(worlds=WORLDS, B=2000, tag=None):
    L = {w: load(tag or nm(w)) for w in worlds}; names = KINDS + ["loglinear", "boost"]; rng = np.random.default_rng(1); nr = next(iter(L.values()))[2]["none-w"]["e"].shape[0]; out = dict(worlds={}); D = {k: [] for k in names}; V = {k: [] for k in names}; boots = {}
    def boot(d, w):                                                                     # d [sets, storms]: weighted mean over storms, both drawn again
        cr, cs = rng.multinomial(nr, np.ones(nr) / nr, B) / nr, rng.multinomial(len(w), np.ones(len(w)) / len(w), B) * w; return np.einsum("br,rs,bs->b", cr, d, cs) / cs.sum(1)
    for w, (wt, true, o) in L.items():
        W = dict(true=(100 * wt @ true).round(1).tolist(), models={})
        for k in names:
            alt = {a: float(100 * (v.mean(-1).mean(0) @ wt)) for a, v in o[k]["alt"].items()}; best = min(alt, key=alt.get); d = o[k]["e"][..., CREW].mean(-1) - o[k]["alt"][best].mean(-1); v = o[k]["e"].mean(-1) - o["shared-w"]["e"].mean(-1); D[k].append((d, wt)); V[k].append((v, wt))
            W["models"][k] = dict(crews_exchange=float(100 * (o[k]["e"][..., CREW].mean(-1).mean(0) @ wt)), crews_alternatives=alt, best_alternative=best, predicted=(100 * np.einsum("rsk,s->k", o[k]["pred"], wt) / nr).round(1).tolist(), all_plans=float(100 * (o[k]["e"].mean(-1).mean(0) @ wt)), error_by_plan=(100 * np.einsum("rsk,s->k", o[k]["e"], wt) / nr).round(2).tolist(), forecast_error=None if o[k]["fe"] is None else float(1e4 * o[k]["fe"].mean()))
        out["worlds"][w] = W; print(f"{w}: true saving " + ", ".join(f"{x:.1f}" for x in W["true"]))
        for k, m in W["models"].items(): print(f"   {k:10s} crews: exchange {m['crews_exchange']:5.2f}, " + ", ".join(f"{a} {x:.2f}" for a, x in m["crews_alternatives"].items()) + f" | predicted " + ", ".join(f"{x:.1f}" for x in m["predicted"]) + f" | all six plans {m['all_plans']:.2f}", flush=True)
    for nm_, X in (("exchange minus the best alternative, crew plans", D), ("rival minus shared-w, all six plans, all asked by the exchange", V)):
        r = {}
        for k in names:
            z = np.mean([boot(d, wt) for d, wt in X[k]], 0); r[k] = [float(100 * np.mean([d.mean(0) @ wt for d, wt in X[k]])), *(100 * np.quantile(z, [.025, .975])).tolist()]
        if X is D:                                                                      # one draw of storms and training sets per world, shared by the seven forecasters
            J = joint(X, names, nr, B); z = np.mean([w[k] for w in J for k in names], 0); r["PRIMARY: mean of the seven forecasters"] = [float(np.mean([v[0] for v in r.values()])), *(100 * np.quantile(z, [.025, .975])).tolist()]
        out[nm_] = r; print(nm_ + ": " + " | ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in r.items() if not (k == "shared-w" and X is V)))
    (RES / f"whatif_confirm{'_' + tag if tag else ''}.json").write_text(json.dumps(out, indent=1) + "\n")


def joint(X, names, nr, B):
    """One draw of storms and training sets per world, shared by all forecasters (their errors go together)."""
    rng = np.random.default_rng(2); Z = []
    for w in range(len(X[names[0]])):
        wt = X[names[0]][w][1]; cr, cs = rng.multinomial(nr, np.ones(nr) / nr, B) / nr, rng.multinomial(len(wt), np.ones(len(wt)) / len(wt), B) * wt; Z.append({k: np.einsum("br,rs,bs->b", cr, X[k][w][0], cs) / cs.sum(1) for k in names})
    return Z


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke": {"data": lambda: data("base", 8, 20, "confirm_smoke"), "dyn": lambda: dyn("base", 5, "confirm_smoke", 2, 10), "black": lambda: black("base", "confirm_smoke", 10), "score": lambda: score(["base"], 200, "confirm_smoke")}[a[1]]()
    else: {"data": lambda: data(a[1]), "dyn": lambda: dyn(a[1]), "black": lambda: black(a[1]), "score": score}[a[0]]()
