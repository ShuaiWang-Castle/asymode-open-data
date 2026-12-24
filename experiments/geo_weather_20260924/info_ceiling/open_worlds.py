"""One AsymODE for every section: the load is the outages still open, own and around (paper, equation 2), trained on the hourly net counts of the
120 past storms of a random world (line_worlds.py) and asked for crews by the multiplier m under its ceiling. 

    p <- p + u (1 - p) - r p / (1 + (k0 p + k1 W p) / m);   u from the noisy log damage rate, r from the clock

  loss   abs       mean absolute error of the hourly share out (the loss of the first comparison, line_worlds.rivals)
         poisson   Poisson loss of the hourly curve, weighted by customers: right on average, so that customer-hours add up
         total     the same loss on the customer-hours of each storm and pool, as in the waiting law
         both      poisson plus total; every customer-hour counts once in each
  load   open      outages still open
         start     outages of the forecast origin, held fixed (the first comparison)
  rate   clock     repair reads the clock only
         damage    repair also reads the current damage rate (the first comparison)

usage: python open_worlds.py <first world> <last world> <loss> <load> <rate> [steps] | read dev | read worlds [name] | budget [name]
An eighth argument "split" (added after the registered reading, exploratory) trains the same models again and lets them split a budget between
crews and lines on the past storms, as the waiting law does in line_worlds.evaluate; "budget" compares the splits on the later storms.
Worlds 101-106 and 111-115 are for development, 1-20 for the registered tests."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from line_worlds import PAST, PLANS
from probe import RES
from whatif import H0, OUT, T, around


def main(a, b, loss="poisson", load="open", rate="clock", steps=400, split=""):
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); Zs = [np.load(OUT / f"line_{s}.npz") for s in seeds]; R = len(seeds); ten = lambda f: torch.as_tensor(np.stack([f(Z) for Z in Zs]).astype(np.float32))  # noqa: E731
    X, Y, N, W = ten(lambda Z: Z["X"][..., H0:H0 + T]), ten(lambda Z: Z["Y"][..., H0:H0 + T + 1]), ten(lambda Z: Z["N"]), ten(lambda Z: around(Z["N"], Z["pool"])); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24; clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3)
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), 2.0)); P = {k: v.requires_grad_() for k, v in P.items()}; e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731

    def roll(x, p0, m=1.0):
        u = 1 - torch.exp(-torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * x)); c = clock.expand(*x.shape, 4); z = torch.cat([((x + 8) / 3 if rate == "damage" else 0 * x)[..., None], c], -1); r = torch.sigmoid(torch.einsum("rsitk,rk->rsit", torch.tanh(torch.einsum("rsitc,rck->rsitk", z, P["W1"]) + P["b1"][:, None, None, None]), P["W2"]) + e(P["b2"], 3)); k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); p = p0; out = []; ar = lambda q: torch.einsum("rij,rsj->rsi", W, q); start = ar(p0)  # noqa: E731
        for t in range(x.shape[-1]): L = (k0 * p + k1 * (ar(p) if load == "open" else start)) / m; p = p + u[..., t] * (1 - p) - r[..., t] * p / (1 + L); out.append(p)
        return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(steps), .001); wt = (N / N.mean(1, keepdim=True))[:, None, :, None]; t0 = time.time(); H = []
    G = ten(lambda Z: (Z["pool"][None] == np.unique(Z["pool"])[:, None]).astype(float)); add = lambda v: torch.einsum("rgi,rsi->rsg", G, (wt * v).sum(-1)); totals = lambda q, y: (lambda Q, V: (Q - V * torch.log(Q.clamp(min=1e-7))).sum((1, 2)))(add(q), add(y)) / y[0].numel()  # noqa: E731
    for i in range(int(steps)):
        q = roll(X[:, :PAST], Y[:, :PAST, :, 0]); y = Y[:, :PAST, :, 1:]; hourly = lambda: (wt * (q - y * torch.log(q.clamp(min=1e-7)))).mean((1, 2, 3)); L = (q - y).abs().mean((1, 2, 3)) if loss == "abs" else hourly() if loss == "poisson" else totals(q, y) if loss == "total" else hourly() + totals(q, y); opt.zero_grad(); L.sum().backward(); opt.step(); sch.step(); H.append(L.detach().numpy().copy())
        if i % 100 == 0 or i == int(steps) - 1: print(loss, load, rate, seeds[0], i, "%.6f" % H[-1].mean(), "%.0f s" % (time.time() - t0), flush=True)
    O, Q = {}, {}
    with torch.no_grad():
        tot = lambda x, p0, m=1.0: (roll(x, p0, m).sum(-1) * N[:, None]).sum((1, 2)).numpy()  # noqa: E731
        x, p0 = X[:, PAST:], Y[:, PAST:, :, 0]; ms = [m for m, _ in PLANS[1:4]]; base = tot(x, p0); inside = np.stack([100 * (1 - tot(x, p0, m) / base) for m in ms], 1); small = np.stack([100 * (1 - m * tot(x - np.log(m), p0 / m) / base) for m in ms], 1); true0 = (Y[:, PAST:, :, 1:].sum(-1) * N[:, None]).sum((1, 2)).numpy()
        for j, s in enumerate(seeds): w = (Zs[j]["plans"][:, :4] * Zs[j]["NP"]).sum((0, 2)); O[s] = dict(true=(100 * (1 - w[1:] / w[0])).tolist(), inside=inside[j].tolist(), smaller=small[j].tolist(), total=float(base[j] / true0[j]), k=torch.exp(P["k"][j]).tolist(), flat=float(H[max(-41, -len(H))][j] - H[-1][j]))
        if split:
            from line_worlds import BUDGET
            past = np.stack([tot(X[:, :PAST] + np.log(1 - h), Y[:, :PAST, :, 0] * (1 - h), m) for m, h in PLANS], 1)
            for j, s in enumerate(seeds): w = (Zs[j]["plans"] * Zs[j]["NP"]).sum((0, 2)); C = w[BUDGET]; best = C.min(1); c = past[j][BUDGET].argmin(1); Q[str(s)] = dict(choice=c.tolist(), missed=(100 * (C[np.arange(4), c] - best) / (w[0] - best)).tolist(), inside=O[s]["inside"])
    if split: f = OUT / f"split_{loss}_{load}_{rate}.json"; D = json.loads(f.read_text()) if f.exists() else {}; D.update(Q); f.write_text(json.dumps(D)); return
    f = OUT / f"open_{loss}_{load}_{rate}.json"; D = json.loads(f.read_text()) if f.exists() else {}; D.update({str(k): v for k, v in O.items()}); f.write_text(json.dumps(D))


def read(dev="dev", name=None):
    dev = dev == "dev"
    from line_worlds import evaluate
    S = {}; ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; R = {}  # noqa: E731
    for f in sorted(OUT.glob("open_*_*_*.json")):
        D = json.loads(f.read_text()); ks = [k for k in D if (int(k) > 100) == dev]; S.update({k: evaluate(dict(np.load(OUT / f"line_{k}.npz")))["forecast"] for k in ks if k not in S})
        if not ks: continue
        line = np.array([np.abs(np.array(S[k]["line"][:3]) - S[k]["true"][:3]).mean() for k in ks]); er = {q: np.array([np.abs(np.array(D[k][q]) - D[k]["true"]).mean() for k in ks]) for q in ("inside", "smaller")}; rule = np.array([np.abs(100 * (1 - 1 / np.array([m for m, _ in PLANS[1:4]])) - D[k]["true"]).mean() for k in ks]); R[f.stem[5:]] = dict(worlds=len(ks), line=ci(line), rule=ci(rule), inside_minus_rule=ci(er["inside"] - rule), per_world={k: dict(inside=D[k]["inside"], smaller=D[k]["smaller"], true=D[k]["true"], total=D[k]["total"]) for k in ks}, **{q: ci(v) for q, v in er.items()}, **{q + "_minus_line": ci(v - line) for q, v in er.items()}, total=ci([D[k]["total"] for k in ks]), signed=ci([np.mean(np.array(D[k]["inside"]) - D[k]["true"]) for k in ks])); v = R[f.stem[5:]]; r = lambda x: "%.2f [%.2f, %.2f]" % tuple(x); print("%-24s %2d worlds | line %s | repairs m times faster %s | m under the ceiling %s, minus line %s, minus m times faster %s | smaller storm %s | signed %s | total %s" % (f.stem[5:], v["worlds"], r(v["line"]), r(v["rule"]), r(v["inside"]), r(v["inside_minus_line"]), r(v["inside_minus_rule"]), r(v["smaller"]), r(v["signed"]), r(v["total"])))  # noqa: E731
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")


def budget(name=None):
    """The split that AsymODE chooses against the law's and the fixed ones, 20 worlds; "again" = largest change of its crew answers in the second training."""
    D = json.loads((OUT / "split_abs_open_clock.json").read_text()); A = json.loads((RES / "open_worlds.json").read_text())["abs_open_clock"]["per_world"]; L = json.loads((RES / "line_worlds.json").read_text())["worlds"]; ks = sorted(D, key=int); assert ks == [str(i) for i in range(1, 21)]
    ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; own = np.array([np.mean(D[k]["missed"]) for k in ks]); R = dict(worlds=len(ks), missed=ci(own), by_level=np.mean([D[k]["missed"] for k in ks], 0).tolist(), again=float(max(np.abs(np.array(D[k]["inside"]) - A[k]["inside"]).max() for k in ks)))  # noqa: E731
    for q in ("line", "all lines", "all crews", "half and half", "every repair m times faster"): R["minus " + q] = ci(own - np.array([np.mean(L[k]["budget"][q]["missed"]) for k in ks]))
    print(json.dumps(R, indent=1))
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": read(*sys.argv[2:]) if sys.argv[1] == "read" else budget(*sys.argv[2:]) if sys.argv[1] == "budget" else main(*sys.argv[1:])
