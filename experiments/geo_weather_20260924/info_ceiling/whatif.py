"""Who answers the what-if questions? (notes/WHATIF_SCOPE_20261222_ZH.md) Storms are repaired fault by fault (jobsim.py). Every model sees only the
hourly net number of customers out, a noisy log damage rate, and which counties are neighbours; it is trained on S storms from hour 12 on (the height of
the storm, about half of the damage still to come), then asked which share of the customer-hours after hour 12 a plan would save. The truth is the same storm repaired again under the plan.

plans    crews x 1.25, 1.5, 2 from hour 12; 20% fewer faults everywhere; 40% fewer faults in one county per pool; two pairs of pools share crews
models   same two small networks (damage, restoration), same training; they differ in where the neighbours enter
  none        counties independent
  own         restoration slowed by the county's own damage so far
  contagion   neighbours' current outage adds to the damage rate
  frozen      restoration slowed by the neighbours' outage at the forecast origin (AsymODE before this change)
  shared      restoration slowed by the storm's damage so far, own and around (AsymODE, this paper)
  boost, loglinear   no dynamics: gradient boosting or a log-linear law for the customer-hours; crews through W(A, m) = m W(A / m, 1)
  twin        contagion with the same net curves as `shared` (theory: they cannot be told apart from net counts)

usage: python whatif.py data <world> | smoke | fit <world> <storms> <model> | black <world> <storms> | score <world> <storms>
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from probe import RES, ROOT

OUT = ROOT / "runs" / "geo_weather_20260924" / "whatif"                                # not in git
H0, T, REPS, POOL_TRAIN, N_TEST, HID = 12, 108, 12, 1200, 200, 4
WORLDS = {"base": {}, "largest first": dict(order="largest first"), "oldest first": dict(order="oldest first"), "no outside help": dict(aid=0.0), "half the crews": dict(c=.5), "twice the crews": dict(c=2.0)}
PLANS = ["crews x 1.25", "crews x 1.5", "crews x 2", "20% fewer faults everywhere", "40% fewer faults in one county per pool", "pools share crews"]
MODELS = ["none", "own", "contagion", "frozen", "shared"]


def plan(name, pool, N):
    """Plan -> (crew multiplier, share of faults removed per county, pool grouping)."""
    I = len(N); one = np.zeros(I); one[[np.flatnonzero(pool == q)[0] for q in np.unique(pool)]] = .4
    return {"crews x 1.25": (1.25, None, None), "crews x 1.5": (1.5, None, None), "crews x 2": (2.0, None, None), "20% fewer faults everywhere": (1.0, np.full(I, .2), None), "40% fewer faults in one county per pool": (1.0, one, None), "pools share crews": (1.0, None, np.array([0, 0, 2, 2]))}[name]


def data(world, n_train=POOL_TRAIN, n_test=N_TEST, tag=None):
    import jobsim as J
    F = dict(np.load(J.BANK)); w = dict(WORLDS[world]); c = w.pop("c", J.CREWS); rng = np.random.default_rng(20261222); N, pool = J.region(rng); C = J.crews(N, pool, c); X, Y, Z = [], [], {p: [] for p in PLANS}; t0 = time.time(); k = 0; ST = []
    while len(Y) < n_train + n_test:
        S = J.storm(N, pool, F, np.random.default_rng([20261222, k])); k += 1
        r = J.repair(S, N, pool, C, **w); P = r["out"] / N[:, None]
        if (P[:, :H0 + 1].max(1) * N).sum() / N.sum() < .003: continue                    # storms that never matter are left out (rule on what is seen by hour 24)
        X.append(S["x"]); Y.append(P); ST.append((len(S["start"]), r["hit"].sum() / N.sum(), r["wait"]))
        if len(Y) > n_train:
            for p in PLANS:
                m, h, g = plan(p, pool, N); Z[p].append(J.repair(S, N, pool, C, harden=h, m=m, share=g, **w)["out"] / N[:, None])
    OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / f"data_{(tag or world).replace(' ', '_')}.npz", N=N, pool=pool, X=np.array(X, np.float32), Y=np.array(Y, np.float32), stats=np.array(ST), **{f"plan{i}": np.array(Z[p], np.float32) for i, p in enumerate(PLANS)}); print(f"{world}: {len(Y)} storms ({k} drawn) in {time.time() - t0:.0f} s; faults {np.quantile([s[0] for s in ST], [.1, .5, .9, 1]).round().tolist()}, customers hit {np.quantile([s[1] for s in ST], [.1, .5, .9, 1]).round(3).tolist()}", flush=True)


def inputs(Z, idx, N, pool):
    """Tensors for storms idx (any leading shape): log rate and clock after the origin, state at the origin."""
    import torch
    X, Y = Z["X"][idx], Z["Y"][idx]; f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32); h = np.arange(H0, H0 + T) % 24; x = X[..., H0:H0 + T]; top = X.max(-1, keepdims=True) + 0 * x; ck = np.broadcast_to(np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], -1), (*x.shape, 2))
    return dict(x=f(x), z=f(np.concatenate([(x[..., None] + 8) / 3, (top[..., None] + 5) / 1.5, ck], -1)), p0=f(Y[..., H0]), D0=f(Y[..., :H0 + 1].max(-1)), y=f(Y[..., H0 + 1:H0 + T + 1]))


def around(N, pool, share=None):
    """Weights of the other counties that count as neighbours: customers-weighted mean over the pool, or over the pools that share."""
    g = pool if share is None else np.asarray(share)[pool]; W = (g[:, None] == g[None]) & ~np.eye(len(N), dtype=bool); W = W * N[None]; return W / W.sum(1, keepdims=True)


def init(kind, R, seed):
    import torch
    g = torch.Generator().manual_seed(seed); n = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * n(R, 4, HID), b1=.5 * n(R, HID), W2=.1 * n(R, HID), b2=torch.full((R,), -2.0), k=torch.full((R, 2), -1.0)); return {k: v.requires_grad_() for k, v in P.items()}


def roll(kind, P, B, W, m=1.0, harden=None, W2=None, faster=1.0):
    """Net share out [R, S, I, T]. harden [I]: rates and states at the origin scaled; W2: neighbour weights when crews are shared."""
    import torch
    e = lambda v, d: v.view(-1, *([1] * d)); F = torch.nn.functional; keep = 1.0 if harden is None else 1 - harden; u = 1 - torch.exp(-torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * B["x"])); q = torch.tanh(torch.einsum("rsith,rhk->rsitk", B["z"], P["W1"]) + e(P["b1"], 0).view(len(P["b1"]), 1, 1, 1, -1)); r = torch.sigmoid(torch.einsum("rsitk,rk->rsit", q, P["W2"]) + e(P["b2"], 3)); r = torch.clamp(r * faster, max=1.0)
    k = 100 * .1 * F.softplus(P["k"]); k0, k1 = e(k[:, 0], 2), e(k[:, 1], 2); p = B["p0"] * keep; D = B["D0"] * keep; B0 = p @ (W if W2 is None else W2).T; out = []
    for t in range(B["x"].shape[-1]):
        ut = u[..., t] * keep
        if kind == "contagion": ut = torch.clamp(ut + .01 * k1 * (p @ W.T), max=1.0)
        hit = ut * (1 - p); f = r[..., t] * p; more = 0.0
        if kind == "own": f = f / (1 + k0 * D / m)
        if kind == "frozen": f = f / ((1 + k0 * f / m) * (1 + k1 * B0 / m))
        if kind == "shared": f = f / (1 + (k0 * D + k1 * (D @ (W if W2 is None else W2).T)) / m)
        if kind == "twin": L = k0 * D + k1 * (D @ W.T); more = f / faster * L / (1 + L)      # the same slowdown written as extra damage; crews and sharing do not enter
        p = p + hit + more - f; D = D + hit; out.append(p)
    return torch.stack(out, -1)


def fit(world, S, kind, steps=300, reps=None, tag=None, verbose=True):
    import torch
    torch.set_num_threads(2); Z = np.load(OUT / f"data_{(tag or world).replace(' ', '_')}.npz"); N, pool = Z["N"], Z["pool"]; n_train = len(Z["Y"]) - len(Z["plan0"]); reps = reps or min(REPS, n_train // S); idx = np.random.default_rng([S, 5]).permutation(n_train)[:S * reps].reshape(reps, S)
    B = inputs(dict(X=Z["X"], Y=Z["Y"]), idx, N, pool); W = torch.as_tensor(around(N, pool), dtype=torch.float32); P = init(kind, reps, 3); opt = torch.optim.Adam(P.values(), lr=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, .003); t0 = time.time(); h = []
    for _ in range(steps):
        loss = (roll(kind, P, B, W) - B["y"]).abs().mean((1, 2, 3)); opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step(); h.append(float(loss.detach().mean()))
    torch.save(dict(P={k: v.detach() for k, v in P.items()}, idx=idx, loss=h), OUT / f"fit_{(tag or world).replace(' ', '_')}_{S}_{kind}.pt")
    if verbose: print(f"{world}, {S} storms, {kind}: {steps} steps in {time.time() - t0:.0f} s, training loss {h[0]:.5f} -> {h[-1]:.5f} (last tenth of the steps {h[-max(steps // 10, 1) - 1] - h[-1]:+.1e})", flush=True)


def answers(world, S, kind, tag=None, reps=None):
    """Predicted customer share-hours after the origin [reps, test storms, base + plans, counties]; second reading for models without crews: every repair
    m times faster."""
    import torch
    torch.set_num_threads(2); nm = (tag or world).replace(" ", "_"); Z = np.load(OUT / f"data_{nm}.npz"); N, pool = Z["N"], Z["pool"]; nt = len(Z["plan0"]); K = torch.load(OUT / f"fit_{nm}_{S}_{kind}.pt", weights_only=False); P = K["P"]; R = len(P["a0"]); W = torch.as_tensor(around(N, pool), dtype=torch.float32); A = np.full((2, R, nt, 1 + len(PLANS), len(N)), np.nan, np.float32); er = np.zeros((R, nt))
    with torch.no_grad():
        for r in range(R):                                                              # one replicate at a time: small memory
            p1 = {k: v[r:r + 1] for k, v in P.items()}; B = inputs(dict(X=Z["X"][-nt:], Y=Z["Y"][-nt:]), np.arange(nt)[None], N, pool); b = roll(kind, p1, B, W); A[:, r, :, 0] = b.sum(-1).numpy()[0]; er[r] = np.average((b - B["y"]).abs().mean(-1).numpy()[0], axis=1, weights=N)
            for i, p in enumerate(PLANS):
                m, h, g = plan(p, pool, N); kw = dict(harden=None if h is None else torch.as_tensor(h, dtype=torch.float32), W2=None if g is None else torch.as_tensor(around(N, pool, g), dtype=torch.float32)); A[0, r, :, 1 + i] = roll(kind, p1, B, W, m=m, **kw).sum(-1).numpy()[0]; A[1, r, :, 1 + i] = roll(kind, p1, B, W, m=1.0, faster=m, **kw).sum(-1).numpy()[0] if m != 1 else A[0, r, :, 1 + i]
    np.savez(OUT / f"ans_{nm}_{S}_{kind}.npz", A=A, forecast_error=er)


def fitted(world, S, tag=None):
    """The contagion twin reads the parameters of `shared`."""
    nm = (tag or world).replace(" ", "_"); (OUT / f"fit_{nm}_{S}_twin.pt").write_bytes((OUT / f"fit_{nm}_{S}_shared.pt").read_bytes()); answers(world, S, "twin", tag)


def black(world, S, tag=None):
    """No dynamics: customer share-hours after the origin per county from the damage seen and expected, own and around. A plan changes the inputs; crews
    x m through W(A, m) = m W(A / m, 1)."""
    import lightgbm as lgb
    nm = (tag or world).replace(" ", "_"); Z = np.load(OUT / f"data_{nm}.npz"); N, pool = Z["N"], Z["pool"]; nt = len(Z["plan0"]); n_train = len(Z["Y"]) - nt; X, Y = Z["X"], Z["Y"]; e = np.exp(X); V = np.stack([Y[..., H0], Y[..., :H0 + 1].max(-1), e[..., :H0].sum(-1), e[..., H0:H0 + T].sum(-1)], -1).astype(float); y = Y[..., H0 + 1:H0 + T + 1].sum(-1).astype(float); W = around(N, pool); eps = 1e-5
    def feat(v, w): return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", w, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", w, v[..., 1:2] + v[..., 3:4])], -1).reshape(-1, 10) + eps)
    rng = np.random.default_rng([S, 5]); reps = min(REPS, n_train // S); idx = rng.permutation(n_train)[:S * reps].reshape(reps, S); vt = V[-nt:]; out = {k: np.zeros((2, reps, nt, 1 + len(PLANS), len(N)), np.float32) for k in ("boost", "loglinear")}
    for r in range(reps):
        F = feat(V[idx[r]], W); t = np.log(y[idx[r]].ravel() + eps); g = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * F.shape[1], num_threads=1, verbose=-1, seed=r), lgb.Dataset(F, t), 200); Q = np.c_[np.ones(len(F)), F[:, [8, 9, 0]]]; b = np.linalg.lstsq(Q, t, rcond=None)[0]
        f = {"boost": lambda v, w: np.exp(g.predict(feat(v, w), num_threads=1)).reshape(nt, -1), "loglinear": lambda v, w: np.exp(np.c_[np.ones(nt * len(N)), feat(v, w)[:, [8, 9, 0]]] @ b).reshape(nt, -1)}
        for k in f:
            out[k][:, r, :, 0] = f[k](vt, W)
            for i, p in enumerate(PLANS):
                m, h, s = plan(p, pool, N); v = vt / m if h is None else vt * (1 - h)[None, :, None]; out[k][:, r, :, 1 + i] = m * f[k](v, W if s is None else around(N, pool, s))
    for k, v in out.items(): np.savez(OUT / f"ans_{nm}_{S}_{k}.npz", A=v, forecast_error=np.full((reps, nt), np.nan))


def score(world, S, B=2000):
    nm = world.replace(" ", "_"); Z = np.load(OUT / f"data_{nm}.npz"); N = Z["N"].astype(float); nt = len(Z["plan0"]); cut = lambda Y: Y[..., H0 + 1:H0 + T + 1].sum(-1).astype(float)  # noqa: E731
    b = cut(Z["Y"][-nt:]); k = np.stack([cut(Z[f"plan{i}"]) for i in range(len(PLANS))], 1); base = b @ N; true = 1 - (k @ N) / base[:, None]; w = base / base.sum(); rng = np.random.default_rng(1); E, F, O = {}, {}, {}
    for q in ["none", "own", "contagion", "twin", "frozen", "shared", "boost", "loglinear"]:
        f = OUT / f"ans_{nm}_{S}_{q}.npz"
        if not f.exists(): continue
        z = np.load(f); h = z["A"].astype(float) @ N; pred = 1 - h[..., 1:] / h[..., :1]; crew = np.array([p.startswith("crews x") for p in PLANS])
        if q in ("none", "contagion", "twin"): pred[0][..., crew] = 0.0                    # no crews in the model: they do nothing, or every repair is m times faster
        e = np.abs(pred - true); m = np.einsum("vrsk,s->vk", e, w) / e.shape[1]; best = np.where((m[1] < m[0]) & crew & np.isin(q, ["none", "contagion", "twin"]), 1, 0); E[q] = np.stack([e[best[i], ..., i] for i in range(len(PLANS))], -1); g = np.stack([pred[best[i], ..., i] for i in range(len(PLANS))], -1); F[q] = z["forecast_error"]
        O[q] = dict(error_pp=dict(zip(PLANS, (100 * np.einsum("rsk,s->k", E[q], w) / len(e[0])).round(2).tolist())), mean_error_pp=float(100 * np.einsum("rsk,s->", E[q], w) / len(e[0]) / len(PLANS)), predicted=dict(zip(PLANS, (100 * np.einsum("rsk,s->k", g, w) / len(e[0])).round(1).tolist())), reading=["faster repairs" if v else "as modelled" for v in best])
        oth = np.asarray(plan(PLANS[4], Z["pool"], N)[1]) == 0; sp = (z["A"][0][:, :, 0] - z["A"][0][:, :, 5])[..., oth] @ N[oth]; ts = (b - k[:, 4])[:, oth] @ N[oth]; O[q]["spillover_predicted_over_true"] = float(sp.sum(1).mean() / ts.sum()); O[q]["forecast_error"] = float(np.einsum("rs->", F[q]) / F[q].size) if np.isfinite(F[q]).all() else None
    O["true"] = dict(zip(PLANS, (100 * (true * w[:, None]).sum(0)).round(1).tolist())); O["test_storms"] = nt; O["effective_test_storms"] = float(1 / (w ** 2).sum()); O["difference_pp"] = {}
    R = len(E["shared"]); cr, cs = rng.multinomial(R, np.ones(R) / R, B) / R, rng.multinomial(nt, np.ones(nt) / nt, B)
    for q in E:
        if q == "shared": continue
        d = E[q].mean(-1) - E["shared"].mean(-1); ww = cs * w; boot = np.einsum("br,rs,bs->b", cr, d, ww) / ww.sum(1); O["difference_pp"][q] = [float(100 * (d @ w).mean()), *(100 * np.quantile(boot, [.025, .975])).tolist()]
        dk = E[q] - E["shared"]; O[q]["difference_by_plan_pp"] = {p: [float(100 * (dk[..., i] @ w).mean()), *(100 * np.quantile(np.einsum("br,rs,bs->b", cr, dk[..., i], ww) / ww.sum(1), [.025, .975])).tolist()] for i, p in enumerate(PLANS)}
    (RES / f"whatif_{nm}_{S}.json").write_text(json.dumps(O, indent=1) + "\n"); print(f"{world}, {S} training storms, {R} training sets, {nt} test storms (effective {O['effective_test_storms']:.0f})\n   true saving, %: " + " | ".join(f"{p} {v}" for p, v in O["true"].items()))
    for q in E: print(f"   {q:10s} mean error {O[q]['mean_error_pp']:.2f} points | predicted " + ", ".join(f"{v:.1f}" for v in O[q]["predicted"].values()) + f" | spillover predicted / true {O[q]['spillover_predicted_over_true']:.2f} | forecast error {O[q]['forecast_error'] and round(1e4 * O[q]['forecast_error'], 3)}" + ("" if q == "shared" else f" | error minus shared {O['difference_pp'][q][0]:+.2f} [{O['difference_pp'][q][1]:+.2f}, {O['difference_pp'][q][2]:+.2f}]"), flush=True)


def smoke():
    import torch
    data("base", 40, 6, "smoke"); Z = np.load(OUT / "data_smoke.npz"); N, pool = Z["N"], Z["pool"]
    for k in MODELS: fit("base", 10, k, steps=12, reps=3, tag="smoke"); answers("base", 10, k, tag="smoke")
    fitted("base", 10, "smoke"); B = inputs(dict(X=Z["X"], Y=Z["Y"]), np.broadcast_to(np.arange(6), (3, 6)), N, pool); W = torch.as_tensor(around(N, pool), dtype=torch.float32)
    P = torch.load(OUT / "fit_smoke_10_shared.pt", weights_only=False)["P"]; h = torch.linspace(0, .5, len(N)); print("twin against shared, largest difference of the net paths:", f"{float((roll('twin', P, B, W) - roll('shared', P, B, W)).abs().max()):.1e}", "| after hardening", f"{float((roll('twin', P, B, W, harden=h) - roll('shared', P, B, W, harden=h)).abs().max()):.1e}")
    for k in MODELS:                                                                    # identities: constants at zero give the uncoupled model; a plan that changes nothing changes nothing
        P = torch.load(OUT / f"fit_smoke_10_{k}.pt", weights_only=False)["P"]; Q = dict(P, k=torch.full_like(P["k"], -60.0)); a, b = roll(k, Q, B, W), roll("none", Q, B, W); c, d = roll(k, P, B, W, m=1.0, harden=torch.zeros(len(N)), W2=W), roll(k, P, B, W); print(k, "constants at zero against none:", f"{float((a - b).abs().max()):.1e}", "| empty plan:", f"{float((c - d).abs().max()):.1e}", "| shares within [0, 1]:", bool((d >= -1e-6).all() and (d <= 1).all()))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"data": lambda: data(a[1]), "smoke": smoke, "smoke-black": lambda: (black("base", 10, "smoke"), print("black boxes ran")), "time": lambda: fit(a[1], int(a[2]), a[3], steps=int(a[4]), tag=None), "fit": lambda: (fit(a[1], int(a[2]), a[3]), answers(a[1], int(a[2]), a[3]), fitted(a[1], int(a[2])) if a[3] == "shared" else None), "black": lambda: black(a[1], int(a[2])), "score": lambda: score(a[1], int(a[2]))}[a[0]]()
