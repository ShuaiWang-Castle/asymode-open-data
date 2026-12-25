"""What crews are worth in one storm, one pool, one county of the repair worlds: AsymODE against the two constants of the waiting law.

  python storm_worlds.py truth <first> <last>          the later storms repaired again with 1, 1.25, 1.5 and 2 times the crews, kept by county (pool sums must reproduce line_worlds.py)
  python storm_worlds.py fit <first> <last> [steps]    AsymODE as in counts_worlds.py ("damage", "soft"): customer-hours of every later storm and county under the four crew levels
  python storm_worlds.py read <first> <last> [name]    errors in the share of the customer-hours saved, per season, storm, storm and pool, storm and county

An error is the mean over the three crew levels, weighted by the customer-hours that the unit loses with today's crews (line_worlds.py, "per_storm")."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import jobsim as J
import line_worlds as L
from line_worlds import FUTURE, PAST
from probe import RES
from whatif import H0, OUT, T, around

M4 = (1.0, 1.25, 1.5, 2.0)


def truth(a, b):
    for seed in range(int(a), int(b) + 1):
        w = L.draw(seed); F = dict(np.load(J.BANK)); rng = np.random.default_rng([20261602, seed]); N, pool = J.region(rng); C = J.crews(N, pool, w["c"]); J.NIGHT = w["night"]; NP = np.bincount(pool, N); kw = dict(order=w["order"], local=w["local"], aid=w["aid"]); n, V, k = 0, [], 0; t0 = time.time()
        while n < PAST + FUTURE:
            s = J.storm(N, pool, F, np.random.default_rng([20261603, seed, k])); k += 1; out = J.repair(s, N, pool, C, **kw)["out"]; y = np.stack([out[pool == q].sum(0) / NP[q] for q in range(J.POOLS)])
            if (y[:, :H0 + 1].max(1) * NP).sum() / NP.sum() < .003: continue
            if n >= PAST: V.append([o[:, H0 + 1:H0 + T + 1].sum(1) for o in [out] + [J.repair(s, N, pool, C, harden=None, m=m, **kw)["out"] for m in M4[1:]]])
            n += 1
        V = np.array(V, float); Z = np.load(OUT / f"line_{seed}.npz"); P = np.stack([V[..., pool == q].sum(-1) / NP[q] for q in range(J.POOLS)], -1); bad = np.abs(P - Z["plans"][:, :4]).max(); assert bad < 1e-6 * max(1, P.max()), bad
        np.savez_compressed(OUT / f"storm_truth_{seed}.npz", V=V, N=N, pool=pool); print(seed, "reproduced, largest difference %.1e, %.0f s" % (bad, time.time() - t0), flush=True)


def fit(a, b, steps=400):
    """The training of counts_worlds.fit(info="damage", ceiling="soft"), with the answers kept by storm and county."""
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); Zs = [np.load(OUT / f"line_{s}.npz") for s in seeds]; R = len(seeds); ten = lambda f: torch.as_tensor(np.stack([f(Z) for Z in Zs]).astype(np.float32))  # noqa: E731
    X, Y, N, W = ten(lambda Z: Z["X"][..., H0:H0 + T]), ten(lambda Z: Z["Y"][..., H0:H0 + T + 1]), ten(lambda Z: Z["N"]), ten(lambda Z: around(Z["N"], Z["pool"])); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24; clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3)
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), 2.0)); P = {k: v.requires_grad_() for k, v in P.items()}; e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731

    def roll(x, p0, m=1.0):
        u = 1 - torch.exp(-torch.exp((e(P["a0"], 3) + e(P["a1"], 3) * x).clamp(max=2))); c = clock.expand(*x.shape, 4); z = torch.cat([(0 * x)[..., None], c], -1); r = torch.sigmoid(torch.einsum("rsitk,rk->rsit", torch.tanh(torch.einsum("rsitc,rck->rsitk", z, P["W1"]) + P["b1"][:, None, None, None]), P["W2"]) + e(P["b2"], 3)); k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); p = p0; out = []  # noqa: E731
        for t in range(x.shape[-1]): p = p + u[..., t] * (1 - p) - r[..., t] * p / (1 + (k0 * p + k1 * torch.einsum("rij,rsj->rsi", W, p)) / m); out.append(p)
        return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(steps), .001); t0 = time.time()
    for i in range(int(steps)):
        l_ = (roll(X[:, :PAST], Y[:, :PAST, :, 0]) - Y[:, :PAST, :, 1:]).abs().mean((1, 2, 3)); opt.zero_grad(); l_.sum().backward(); opt.step(); sch.step()
        if i % 100 == 0 or i == int(steps) - 1: print("damage soft by storm", seeds[0], i, "%.6f" % float(l_.mean()), "%.0f s" % (time.time() - t0), flush=True)
    with torch.no_grad(): V = np.stack([(roll(X[:, PAST:], Y[:, PAST:, :, 0], m).sum(-1) * N[:, None]).numpy() for m in M4], 2)
    for j, s in enumerate(seeds): np.savez_compressed(OUT / f"storm_fit_{s}.npz", V=V[j].astype(float))


def errors(seed):
    """{unit: {method: (error, signed error)}} in points of the unit's customer-hours"""
    Z, A, B = np.load(OUT / f"line_{seed}.npz"), np.load(OUT / f"storm_truth_{seed}.npz"), np.load(OUT / f"storm_fit_{seed}.npz"); N, pool, NP = A["N"], A["pool"], Z["NP"]; tau, kap = L.line(Z["size"].ravel(), Z["past"].ravel(), np.broadcast_to(NP, Z["past"].shape).ravel())
    law = np.stack([L.predict(tau, kap, Z["size_future"], m) * NP for m in M4], 1); byp = lambda V: np.stack([V[..., pool == q].sum(-1) for q in range(len(NP))], -1); one = lambda V: V.sum(-1, keepdims=True); share = lambda V: 100 * (1 - V[:, 1:] / np.maximum(V[:, :1], 1e-9)); rule = 100 * (1 - 1 / np.array(M4[1:]))[None, :, None]  # noqa: E731
    units = dict(season=(one(A["V"]).sum(0, keepdims=True), one(B["V"]).sum(0, keepdims=True), one(law).sum(0, keepdims=True)), storm=(one(A["V"]), one(B["V"]), one(law)), pool=(byp(A["V"]), byp(B["V"]), law), county=(A["V"], B["V"], None)); R = {}
    for k, (t, ours, l_) in units.items():
        w, s = t[:, 0], share(t); l_ = share(law)[:, :, pool] if k == "county" else share(l_); f = lambda q: (float((np.abs(q - s).mean(1) * w).sum() / w.sum()), float(((q - s).mean(1) * w).sum() / w.sum())); R[k] = {"AsymODE": f(share(ours)), "waiting law": f(l_), "speed-up rule": f(np.broadcast_to(rule, s.shape))}  # noqa: E731, B023
    return R


def read(a, b, name=None):
    ks = range(int(a), int(b) + 1); E = {s: errors(s) for s in ks}; ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; D = dict(worlds=len(E), per_world={str(s): v for s, v in E.items()})  # noqa: E731
    for u in ("season", "storm", "pool", "county"):
        v = {q: np.array([E[s][u][q] for s in ks]) for q in ("AsymODE", "waiting law", "speed-up rule")}; D[u] = {q: dict(error=ci(x[:, 0]), signed=ci(x[:, 1])) for q, x in v.items()} | {"AsymODE minus " + q: ci(v["AsymODE"][:, 0] - v[q][:, 0]) for q in ("waiting law", "speed-up rule")}
        print("%-7s" % u, " | ".join("%s %.1f [%.1f, %.1f] (%+.1f)" % (q, *D[u][q]["error"], D[u][q]["signed"][0]) for q in v), "| minus the law %+.1f [%+.1f, %+.1f], minus the rule %+.1f [%+.1f, %+.1f]" % (*D[u]["AsymODE minus waiting law"], *D[u]["AsymODE minus speed-up rule"]))
    if name: (RES / f"{name}.json").write_text(json.dumps(D, indent=1) + "\n")


if __name__ == "__main__": {"truth": truth, "fit": fit, "read": read}[sys.argv[1]](*sys.argv[2:])
