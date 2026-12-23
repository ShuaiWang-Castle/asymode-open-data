"""Development after the registered base-world reading of whatif.py (exploratory; new development storms, not the 200 test storms).

Question: why does `shared` give less than half of the true value of crews? Suspect: the restoration network sees how strong the storm is, so it can
explain slow repair in large storms by itself, and the queue constants are left with the rest. Net curves cannot tell the two apart (theory).
Remedy to try: the size of a storm may reach restoration only through the queue (`-r`: the restoration network sees the clock only).

usage: python whatif_dev.py data | black | fit <kind> | table <kind> ... | ask <kind> ...
"""
from __future__ import annotations

import sys

import numpy as np

import whatif as Q

DEV, S, R = 120, 60, 6


def data():
    import jobsim as J
    F = dict(np.load(J.BANK)); rng = np.random.default_rng(20261222); N, pool = J.region(rng); C = J.crews(N, pool, J.CREWS); X, Y, Z = [], [], []; k = 0
    while len(Y) < DEV:
        s = J.storm(N, pool, F, np.random.default_rng([20261301, k])); k += 1; P = J.repair(s, N, pool, C)["out"] / N[:, None]
        if (P[:, :Q.H0 + 1].max(1) * N).sum() / N.sum() < .003: continue
        X.append(s["x"]); Y.append(P); z = []
        for p in Q.PLANS:
            m, h, g = Q.plan(p, pool, N); z.append(J.repair(s, N, pool, C, harden=h, m=m, share=g)["out"] / N[:, None])
        Z.append(z)
    np.savez_compressed(Q.OUT / "dev_storms.npz", N=N, pool=pool, X=np.array(X, np.float32), Y=np.array(Y, np.float32), Z=np.array(Z, np.float32)); print(len(Y), "development storms")


def roll(kind, P, B, W, m=1.0, harden=None, W2=None, faster=1.0):
    """Q.roll, plus `jobs`: the load counts expected faults (the damage rate added up since the storm began), not customers hit; `both`: customers hit
    before the origin and expected faults are averaged on the log scale."""
    import torch
    if kind not in ("jobs", "both"): return Q.roll(kind, P, B, W, m=m, harden=harden, W2=W2, faster=faster)
    e = lambda v, d: v.view(-1, *([1] * d)); F = torch.nn.functional; keep = 1.0 if harden is None else 1 - harden; rate = lambda x: 1 - torch.exp(-torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * x)); u = rate(B["x"]); q = torch.tanh(torch.einsum("rsith,rhk->rsitk", B["z"], P["W1"]) + e(P["b1"], 0).view(len(P["b1"]), 1, 1, 1, -1)); r = torch.sigmoid(torch.einsum("rsitk,rk->rsit", q, P["W2"]) + e(P["b2"], 3))  # noqa: E731
    k = 10 * F.softplus(P["k"]); k0, k1 = e(k[:, 0], 2), e(k[:, 1], 2); p = B["p0"] * keep; J = rate(B["xh"]).sum(-1); J = (torch.sqrt(torch.clamp(J, min=1e-7) * torch.clamp(B["D0"], min=1e-7)) if kind == "both" else J) * keep; Wn = (W if W2 is None else W2).T; out = []
    for t in range(B["x"].shape[-1]):
        ut = u[..., t] * keep; f = r[..., t] * p / (1 + (k0 * J + k1 * (J @ Wn)) / m); p = p + ut * (1 - p) - f; J = J + ut; out.append(p)
    return torch.stack(out, -1)


def inputs(Z, idx, N, pool):
    import torch
    B = Q.inputs(Z, idx, N, pool); B["xh"] = torch.as_tensor(np.ascontiguousarray(Z["X"][idx][..., :Q.H0]), dtype=torch.float32); return B


def limit(kind, B):
    """`-r`: the restoration network sees the clock only; `-w`: clock and the current damage rate, not the storm's maximum."""
    import torch
    k, *o = kind.split("-"); return k, (dict(B, z=B["z"] * torch.tensor({"r": [0., 0., 1., 1.], "w": [1., 0., 1., 1.]}[o[0]])) if o else B)


def fit(kind, steps=300):
    import torch
    torch.set_num_threads(2); Z = np.load(Q.OUT / "data_base.npz"); N, pool = Z["N"], Z["pool"]; n = len(Z["Y"]) - len(Z["plan0"]); idx = np.random.default_rng([S, 5]).permutation(n)[:S * 12].reshape(12, S)[:R]
    k, B = limit(kind, inputs(dict(X=Z["X"], Y=Z["Y"]), idx, N, pool)); W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); P = {q: v[:R].detach().clone().requires_grad_() for q, v in Q.init(k, 12, 3).items()}; opt = torch.optim.Adam(P.values(), lr=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, .003); h = []
    for _ in range(steps):
        loss = (roll(k, P, B, W) - B["y"]).abs().mean((1, 2, 3)); opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step(); h.append(float(loss.detach().mean()))
    kk = 10 * torch.nn.functional.softplus(P["k"]).detach().numpy(); torch.save(dict(P={q: v.detach() for q, v in P.items()}, loss=h), Q.OUT / f"dev_{kind}.pt"); print(f"{kind}: training loss x 1e4 {1e4 * h[-1]:.3f} (step 200: {1e4 * h[200]:.3f}); constants own {kk[:, 0].round(1).tolist()}, around {kk[:, 1].round(1).tolist()}", flush=True)


def scaled(B, m):
    """The same storm with 1/m of the damage."""
    import torch
    z = B["z"].clone(); z[..., 0] -= np.log(m) / 3; z[..., 1] -= np.log(m) / 1.5; return dict(B, x=B["x"] - float(np.log(m)), xh=B["xh"] - float(np.log(m)), z=z, p0=B["p0"] / m, D0=B["D0"] / m)


def shrink(B, k):
    """The same storm with a share k (one number, or one per county) of the damage, wherever the size of the storm enters the model."""
    import torch
    k = torch.as_tensor(np.broadcast_to(np.asarray(k, np.float32), B["p0"].shape[-1:]).copy()); l = torch.log(k)[:, None]; z = B["z"].clone(); z[..., 0] += l / 3; z[..., 1] += l / 1.5; return dict(B, x=B["x"] + l, xh=B["xh"] + l, z=z, p0=B["p0"] * k, D0=B["D0"] * k)


def ask(kinds):
    """Every plan asked the same way: hardening = a smaller storm; crews x m = m times the storm of size 1/m; sharing = another pooling matrix."""
    import torch
    torch.set_num_threads(2); Z = np.load(Q.OUT / "dev_storms.npz"); N, pool = Z["N"].astype(float), Z["pool"]; cut = lambda Y: Y[..., Q.H0 + 1:Q.H0 + Q.T + 1].sum(-1).astype(float); b = cut(Z["Y"]) @ N; true = 1 - cut(Z["Z"]) @ N / b[:, None]; w = b / b.sum(); W = torch.as_tensor(Q.around(Z["N"], pool), dtype=torch.float32); print(f"{'true saving':14s}" + " ".join(f"{v:6.1f}" for v in 100 * w @ true)); E = {}
    for kind in kinds:
        out = np.zeros((R, len(b), 6))
        if kind in ("boost", "loglinear"):
            z = np.load(Q.OUT / "ans_dev_60_black.npz")[kind].astype(float) @ N; out = 1 - z[..., 1:] / z[..., :1]
        else:
            P = torch.load(Q.OUT / f"dev_{kind.replace('twin', 'shared')}.pt", weights_only=False)["P"]
            with torch.no_grad():
                for r in range(R):
                    p1 = {q: v[r:r + 1] for q, v in P.items()}; B0 = inputs(dict(X=Z["X"], Y=Z["Y"]), np.arange(len(b))[None], Z["N"], pool); run = lambda B, **kw: roll(limit(kind, B)[0], p1, limit(kind, B)[1], W, **kw)[0].sum(-1).numpy() @ N; a = run(B0)
                    for i, p in enumerate(Q.PLANS):
                        m, h, g = Q.plan(p, pool, Z["N"]); out[r, :, i] = 1 - (m * run(shrink(B0, 1 / m)) if m != 1 else run(shrink(B0, 1 - h)) if h is not None else run(B0, W2=torch.as_tensor(Q.around(Z["N"], pool, g), dtype=torch.float32))) / a
        e = 100 * np.einsum("rsk,s->k", np.abs(out - true), w) / R; E[kind] = np.abs(out - true).mean(-1); print(f"{kind:14s}" + " ".join(f"{x:6.1f}" for x in 100 * np.einsum("rsk,s->k", out, w) / R) + " | error " + " ".join(f"{x:5.1f}" for x in e) + f" | mean {e.mean():.2f}", flush=True)
    rng = np.random.default_rng(1); cr, cs = rng.multinomial(R, np.ones(R) / R, 2000) / R, rng.multinomial(len(b), np.ones(len(b)) / len(b), 2000) * w; f = kinds[0]
    for q in kinds[1:]:
        d = E[q] - E[f]; bo = np.einsum("br,rs,bs->b", cr, d, cs) / cs.sum(1); print(f"   {q} minus {f}: {100 * (d @ w).mean():+.2f} [{100 * np.quantile(bo, .025):+.2f}, {100 * np.quantile(bo, .975):+.2f}]")


def black():
    """boost and loglinear of whatif.black, trained on the same training storms, asked on the development storms."""
    Z, V = np.load(Q.OUT / "data_base.npz"), np.load(Q.OUT / "dev_storms.npz"); n = len(Z["Y"]) - len(Z["plan0"]); np.savez(Q.OUT / "data_dev.npz", N=Z["N"], pool=Z["pool"], X=np.concatenate([Z["X"][:n], V["X"]]), Y=np.concatenate([Z["Y"][:n], V["Y"]]), **{f"plan{i}": V["Z"][:, i] for i in range(6)}); Q.black("dev", S); np.savez(Q.OUT / "ans_dev_60_black.npz", **{k: np.load(Q.OUT / f"ans_dev_60_{k}.npz")["A"][0][:R] for k in ("boost", "loglinear")})


def table(kinds):
    import torch
    torch.set_num_threads(2); Z = np.load(Q.OUT / "dev_storms.npz"); N, pool = Z["N"].astype(float), Z["pool"]; cut = lambda Y: Y[..., Q.H0 + 1:Q.H0 + Q.T + 1].sum(-1).astype(float); b = cut(Z["Y"]) @ N; true = 1 - cut(Z["Z"]) @ N / b[:, None]; w = b / b.sum(); W = torch.as_tensor(Q.around(Z["N"], pool), dtype=torch.float32); print(f"{'true saving':24s}" + " ".join(f"{v:6.1f}" for v in 100 * w @ true))
    for kind in kinds:
        src = kind.replace("twin", "shared"); P = torch.load(Q.OUT / f"dev_{src}.pt", weights_only=False)["P"]; out = {q: np.zeros((R, len(b), 6)) for q in ("as modelled", "identity", "faster")}; fe = []
        with torch.no_grad():
            for r in range(R):
                p1 = {q: v[r:r + 1] for q, v in P.items()}; B0 = inputs(dict(X=Z["X"], Y=Z["Y"]), np.arange(len(b))[None], Z["N"], pool); k, B = limit(kind, B0); run = lambda B, **kw: roll(k, p1, B, W, **kw)[0].numpy(); y = run(B); a = y.sum(-1) @ N; fe.append(np.abs(y - B["y"][0].numpy()).mean())
                for i, p in enumerate(Q.PLANS):
                    m, h, g = Q.plan(p, pool, Z["N"]); kw = dict(harden=None if h is None else torch.as_tensor(h, dtype=torch.float32), W2=None if g is None else torch.as_tensor(Q.around(Z["N"], pool, g), dtype=torch.float32)); out["as modelled"][r, :, i] = 1 - run(B, m=m, **kw).sum(-1) @ N / a
                    out["identity"][r, :, i] = 1 - m * (run(limit(kind, scaled(B0, m))[1]).sum(-1) @ N) / a if m != 1 else out["as modelled"][r, :, i]; out["faster"][r, :, i] = 1 - run(B, faster=m).sum(-1) @ N / a if m != 1 else out["as modelled"][r, :, i]
        for q, v in out.items():
            if q == "faster" and k not in ("none", "contagion", "twin"): continue
            e = 100 * np.einsum("rsk,s->k", np.abs(v - true), w) / R; print(f"{kind + ', ' + q:24s}" + " ".join(f"{x:6.1f}" for x in 100 * np.einsum("rsk,s->k", v, w) / R) + " | error " + " ".join(f"{x:5.1f}" for x in e) + f" | mean {e.mean():.2f} | forecast error x 1e4 {1e4 * np.mean(fe):.2f}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; {"data": data, "fit": lambda: fit(a[1]), "table": lambda: table(a[1:]), "ask": lambda: ask(a[1:]), "black": black}[a[0]]()
