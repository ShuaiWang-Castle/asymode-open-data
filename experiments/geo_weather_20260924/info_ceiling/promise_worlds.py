"""Promised restoration times for numbers of crews that were never seen, with AsymODE as the paper prints it (equation 1), in repair worlds drawn at random
(notes/PROMISE_WORLDS_SCOPE_20261226_ZH.md).

A promise bounds the hours until 90% of a county's customers are back. AsymODE learns from 60 past storms with today's crews (hourly counts and a noisy
forecast of the damage), the promises are calibrated on 60 others (storms as units), and tested on 100 later storms, each repaired with 1, 1.25, 1.5 and 2
times the crews. For m times the crews, always with the factor calibrated on today's:

  model      AsymODE is asked with m times the crews
  smaller    AsymODE is asked about the storm of 1/m the size
  divided    today's promise divided by m (every repair m times faster)
  today      today's promise, unchanged

usage: python promise_worlds.py truth <first> <last> | fit <first> <last> [steps] | read <first> <last> [name]
Worlds 101-126 are for development, 81-100 for the registered test."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import jobsim as J
from line_worlds import FUTURE, MS, PAST, draw
from probe import RES
from promise_dev import MIN, bound, hours
from whatif import H0, OUT, T, around

ALL, FIT, WAYS = (1.0, *MS), 60, ("model", "smaller", "divided", "today")


def truth(a, b):
    """The storms of world `seed` as in line_worlds.simulate (same draws), county by county: 120 past ones, and 100 later ones under every number of crews."""
    F = dict(np.load(J.BANK))
    for seed in range(int(a), int(b) + 1):
        t0 = time.time(); w = draw(seed); N, pool = J.region(np.random.default_rng([20261602, seed])); C = J.crews(N, pool, w["c"]); J.NIGHT = w["night"]; NP = np.bincount(pool, N); kw = dict(order=w["order"], local=w["local"], aid=w["aid"]); X, Y, Z, k = [], [], [], 0
        while len(Y) < PAST + FUTURE:
            s = J.storm(N, pool, F, np.random.default_rng([20261603, seed, k])); k += 1; out = J.repair(s, N, pool, C, **kw)["out"]; y = np.stack([out[pool == q].sum(0) / NP[q] for q in range(J.POOLS)])
            if (y[:, :H0 + 1].max(1) * NP).sum() / NP.sum() < .003: continue
            X.append(s["x"].astype(np.float32)); Y.append((out / N[:, None]).astype(np.float32))
            if len(Y) > PAST: Z.append([(J.repair(s, N, pool, C, m=m, **kw)["out"] / N[:, None])[:, H0:H0 + T + 1].astype(np.float32) for m in MS])
        np.savez_compressed(OUT / f"promise_{seed}.npz", X=np.array(X), Y=np.array(Y), Z=np.array(Z), N=N, pool=pool); print(seed, w["order"], "%.0f s" % (time.time() - t0), flush=True)


def fit(a, b, steps=400):
    """AsymODE as in open_worlds.py (absolute error, open outages in the load, repair reads the clock), one model per world, trained on the first 60 storms."""
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); Zs = [np.load(OUT / f"promise_{s}.npz") for s in seeds]; R = len(seeds); ten = lambda f: torch.as_tensor(np.stack([f(Z) for Z in Zs]).astype(np.float32))  # noqa: E731
    X, Y, N, W = ten(lambda Z: Z["X"][..., H0:H0 + T]), ten(lambda Z: Z["Y"][..., H0:H0 + T + 1]), ten(lambda Z: Z["N"]), ten(lambda Z: around(Z["N"], Z["pool"])); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24; clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3)
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), 2.0)); P = {k: v.requires_grad_() for k, v in P.items()}; e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731

    def roll(x, p0, m=1.0):
        u = 1 - torch.exp(-torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * x)); z = torch.cat([torch.zeros(T, 1), clock], -1); r = torch.sigmoid(torch.einsum("rtk,rk->rt", torch.tanh(torch.einsum("tc,rck->rtk", z, P["W1"]) + P["b1"][:, None]), P["W2"]) + e(P["b2"], 1)); k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); p = p0; out = [p0]
        for t in range(T): p = p + u[..., t] * (1 - p) - e(r[:, t], 2) * p / (1 + (k0 * p + k1 * torch.einsum("rij,rsj->rsi", W, p)) / m); out.append(p)
        return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(steps), .001); t0 = time.time()
    for i in range(int(steps)):
        loss = (roll(X[:, :FIT], Y[:, :FIT, :, 0])[..., 1:] - Y[:, :FIT, :, 1:]).abs().mean((1, 2, 3)); opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step()
        if i % 100 == 0 or i == int(steps) - 1: print(seeds[0], i, "%.6f" % float(loss.detach().mean()), "%.0f s" % (time.time() - t0), flush=True)
    with torch.no_grad():
        f = lambda x, p0, m=1.0: hours(roll(x, p0, m).numpy())  # noqa: E731
        cal = f(X[:, FIT:PAST], Y[:, FIT:PAST, :, 0]); x, p0 = X[:, PAST:], Y[:, PAST:, :, 0]; own = np.stack([f(x, p0, m) for m in ALL], 1); small = np.stack([f(x - np.log(m), p0 / m) for m in ALL], 1)
    for j, s in enumerate(seeds): np.savez_compressed(OUT / f"promise_fit_{s}.npz", cal=cal[j].astype(np.float32), model=own[j].astype(np.float32), smaller=small[j].astype(np.float32), k=torch.exp(P["k"][j]).detach().numpy())


def kept(seed, level=.8):
    """Per way and number of crews: the share of promises kept (mean over counties in a storm, then over storms, in %) and the median promise in hours."""
    Z, H = np.load(OUT / f"promise_{seed}.npz"), np.load(OUT / f"promise_fit_{seed}.npz"); Y = Z["Y"][..., H0:H0 + T + 1]; T_ = hours(Y[FIT:PAST]); ok = Y[FIT:PAST, :, 0] >= MIN / 2; st = np.broadcast_to(np.arange(PAST - FIT)[:, None], ok.shape)[ok]; lam = np.exp(bound(np.log(T_[ok] / H["cal"][ok]), None, st, np.ones(1), level)[0]); true = np.stack([hours(Y[PAST:])] + [hours(Z["Z"][:, i]) for i in range(3)]); use = Y[PAST:, :, 0] >= MIN; n = use.sum(1); out = {}
    for way in WAYS:
        K, M = [], []
        for i, m in enumerate(ALL): u = (H[way][i] if way in ("model", "smaller") else H["model"][0]) * lam / (m if way == "divided" else 1); good = (true[i] <= np.maximum(u, 1)) | (u >= 109); K.append(100 * np.mean(((good & use).sum(1) / np.maximum(n, 1))[n > 0])); M.append(float(np.median(np.minimum(u[use], 109))))
        out[way] = dict(kept=K, promise=M)
    return dict(out, factor=float(lam), true=[float(np.median(t[use])) for t in true], storms=int((n > 0).sum()))


def read(a, b, name=None):
    seeds = range(int(a), int(b) + 1); D = {str(s): kept(s) for s in seeds}; rng = np.random.default_rng(1); draws = rng.choice(len(D), (4000, len(D))); ci = lambda v, a=.05: [float(np.mean(v)), *np.quantile(np.array(v)[draws].mean(1), [a, 1 - a]).tolist()]; q = lambda way: np.array([d[way]["kept"] for d in D.values()]); R = dict(worlds=len(D), level=80, by_world=D)  # noqa: E731
    for way in WAYS: k = q(way); R[way] = dict(kept=k.mean(0).tolist(), promise=np.mean([d[way]["promise"] for d in D.values()], 0).tolist(), change90=ci(k[:, 1:].mean(1) - k[:, 0]), change_x2=ci(k[:, 3] - k[:, 0], .025)); print("%-8s kept %s | median promise %s h | change %+.1f [%+.1f, %+.1f] (90%%) | at twice the crews %+.1f [%+.1f, %+.1f]" % (way, " / ".join("%.0f" % v for v in R[way]["kept"]), " / ".join("%.1f" % v for v in R[way]["promise"]), *R[way]["change90"], *R[way]["change_x2"]))
    R["model_minus_divided_x2"] = ci(q("model")[:, 3] - q("divided")[:, 3], .025); c = R["model"]["change90"]; R["passed"] = dict(primary=bool(c[1] > -5 and c[2] < 5), secondary=bool(R["model_minus_divided_x2"][1] > 5)); R["true"] = np.mean([d["true"] for d in D.values()], 0).tolist(); print("kept at twice the crews, model minus divided %.1f [%.1f, %.1f]" % tuple(R["model_minus_divided_x2"]), R["passed"], "| true median hours", np.round(R["true"], 1))
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"truth": truth, "fit": fit, "read": read}[sys.argv[1]](*sys.argv[2:])
