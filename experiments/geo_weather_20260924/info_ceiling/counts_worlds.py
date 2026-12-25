"""AsymODE in the repair worlds when only outage counts are known, and with the hard ceiling of a multi-server queue (notes/WHAT_THE_PRICE_NEEDS_SCOPE_20261224_ZH.md).

  python counts_worlds.py fit <first> <last> <info> <ceiling> [steps]     info:    damage   the noisy damage rate of every hour, as in open_worlds.py
                                                                                   counts   nothing but the hourly counts: after the forecast origin the damage
                                                                                            is a curve of the hours since then, scaled by what the counts show there
                                                                          ceiling: soft     repair r p / (1 + L / m), equation (2)
                                                                                   hard     repair r p / max(1, L / m): m c crews serve at most m c faults
                                                                          -> counts_<info>_<ceiling>.json
  python counts_worlds.py read <first> <last> [name]                      errors in the share of a season's customer-hours that 1.25, 1.5 and 2 times the crews save
  python counts_worlds.py restart <first> <last> [start] [name]           descriptive: the hard ceiling fitted from another start (fit ... damage hard 400 <start>)

Training, loss, steps, seed, load and question are those of open_worlds.main (abs, open, clock). With counts only, the later storms are known by their counts
until hour 12, and the waiting law reads the size of a storm off the same counts: the largest share of a pool's customers out by hour 12."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import line_worlds as L
from line_worlds import FUTURE, PAST, PLANS
from probe import RES
from whatif import H0, OUT, T, around


def cues(Z):
    """What the counts show at hour 12, per storm and county: share out now, and its rise over the last three hours; own and pool mean, in logs."""
    Y, N, W = Z["Y"].astype(float), Z["N"], around(Z["N"], Z["pool"]); now, rise = Y[..., H0], np.maximum(Y[..., H0] - Y[..., H0 - 3], 0); ar = lambda v: np.einsum("ij,sj->si", W, v)  # noqa: E731
    return np.stack([np.log(v + 1e-3) + 5 for v in (now, rise, ar(now), ar(rise))], -1)


def fit(a, b, info="counts", ceiling="soft", steps=400, start=2.0):
    """start: log of both load constants before training. 2.0 as registered; another start writes its own file (after the reading, descriptive)."""
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); Zs = [np.load(OUT / f"line_{s}.npz") for s in seeds]; R = len(seeds); ten = lambda f: torch.as_tensor(np.stack([f(Z) for Z in Zs]).astype(np.float32))  # noqa: E731
    X, Y, N, W, Q = ten(lambda Z: Z["X"][..., H0:H0 + T]), ten(lambda Z: Z["Y"][..., H0:H0 + T + 1]), ten(lambda Z: Z["N"]), ten(lambda Z: around(Z["N"], Z["pool"])), ten(cues); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24; clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3); since = torch.arange(T, dtype=torch.float32) / 12
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), float(start)))
    if info == "counts": P |= dict(a0=torch.full((R,), -5.0), a1=torch.zeros(R), c=torch.zeros(R, 4), s=torch.stack([-torch.ones(R), torch.zeros(R)], 1))
    P = {k: v.requires_grad_() for k, v in P.items()}; e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731

    def roll(x, q, p0, m=1.0):
        lu = e(P["a0"], 3) + e(P["a1"], 3) * x if info == "damage" else (e(P["a0"], 2) + torch.einsum("rsik,rk->rsi", q, P["c"]))[..., None] + e(P["s"][:, 0], 3) * since - e(torch.nn.functional.softplus(P["s"][:, 1]), 3) * since ** 2 / 4
        u = 1 - torch.exp(-torch.exp(lu.clamp(max=2))); c = clock.expand(*x.shape, 4); z = torch.cat([(0 * x)[..., None], c], -1); r = torch.sigmoid(torch.einsum("rsitk,rk->rsit", torch.tanh(torch.einsum("rsitc,rck->rsitk", z, P["W1"]) + P["b1"][:, None, None, None]), P["W2"]) + e(P["b2"], 3)); k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); p = p0; out = []; ar = lambda v: torch.einsum("rij,rsj->rsi", W, v)  # noqa: E731
        for t in range(x.shape[-1]): L_ = (k0 * p + k1 * ar(p)) / m; p = p + u[..., t] * (1 - p) - r[..., t] * p / (1 + L_ if ceiling == "soft" else torch.clamp(L_, min=1)); out.append(p)
        return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(steps), .001); t0 = time.time()
    for i in range(int(steps)):
        q = roll(X[:, :PAST], Q[:, :PAST], Y[:, :PAST, :, 0]); y = Y[:, :PAST, :, 1:]; l_ = (q - y).abs().mean((1, 2, 3)); opt.zero_grad(); l_.sum().backward(); opt.step(); sch.step()
        if i % 100 == 0 or i == int(steps) - 1: print(info, ceiling, seeds[0], i, "%.6f" % float(l_.mean()), "%.0f s" % (time.time() - t0), flush=True)
    f = OUT / f"counts_{info}_{ceiling}{'' if float(start) == 2.0 else f'_from_{float(start):g}'}.json"; D = json.loads(f.read_text()) if f.exists() else {}
    with torch.no_grad():
        x, q, p0 = X[:, PAST:], Q[:, PAST:], Y[:, PAST:, :, 0]; tot = lambda m=1.0: (roll(x, q, p0, m).sum(-1) * N[:, None]).sum((1, 2)).numpy(); base = tot(); S = np.stack([100 * (1 - tot(m) / base) for m, _ in PLANS[1:4]], 1); true0 = (Y[:, PAST:, :, 1:].sum(-1) * N[:, None]).sum((1, 2)).numpy()  # noqa: E731
        for j, s in enumerate(seeds): w = (Zs[j]["plans"][:, :4] * Zs[j]["NP"]).sum((0, 2)); D[str(s)] = dict(true=(100 * (1 - w[1:] / w[0])).tolist(), saved=S[j].tolist(), total=float(base[j] / true0[j]), k=torch.exp(P["k"][j]).tolist())
    f.write_text(json.dumps(D))


def lawcounts(s):
    """The waiting law when the size of a storm is the largest share of the pool's customers out by hour 12."""
    Z = np.load(OUT / f"line_{s}.npz"); N, pool, NP = Z["N"], Z["pool"], Z["NP"]; A = np.stack([(Z["Y"][..., :H0 + 1].astype(float) * N[:, None])[:, pool == q].sum(1).max(-1) / NP[q] for q in range(len(NP))], 1); tau, kap = L.line(A[:PAST].ravel(), Z["past"].ravel(), np.broadcast_to(NP, Z["past"].shape).ravel()); V = np.array([(L.predict(tau, kap, A[PAST:], m) * NP).sum() for m, _ in PLANS[:4]]); return 100 * (1 - V[1:] / V[0])


def law(s):
    Z = np.load(OUT / f"line_{s}.npz"); NP = Z["NP"]; tau, kap = L.line(Z["size"].ravel(), Z["past"].ravel(), np.broadcast_to(NP, Z["past"].shape).ravel()); V = np.array([(L.predict(tau, kap, Z["size_future"], m) * NP).sum() for m, _ in PLANS[:4]]); return 100 * (1 - V[1:] / V[0])


def read(a, b, name=None):
    seeds = range(int(a), int(b) + 1); ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; F = {k: json.loads((OUT / f"counts_{k}.json").read_text()) for k in ("damage_soft", "damage_hard", "counts_soft", "counts_hard") if (OUT / f"counts_{k}.json").exists()}; F = {k: v for k, v in F.items() if all(str(s) in v for s in seeds)}; true = {s: np.array(next(iter(F.values()))[str(s)]["true"]) for s in seeds}  # noqa: E731
    A = {k: {s: np.array(v[str(s)]["saved"]) for s in seeds} for k, v in F.items()} | {"law, damage": {s: law(s) for s in seeds}, "law, counts": {s: lawcounts(s) for s in seeds}, "speed-up rule": {s: 100 * (1 - 1 / np.array([m for m, _ in PLANS[1:4]])) for s in seeds}}
    R = dict(worlds=len(true), true=ci(np.array([v[2] for v in true.values()])), per_world={str(s): dict(true=true[s].tolist(), **{k: v[s].tolist() for k, v in A.items()}) for s in seeds}); print("worlds", R["worlds"], "| twice the crews save %.1f [%.1f, %.1f]" % tuple(R["true"]))
    for k, v in A.items(): E = np.array([v[s] - true[s] for s in seeds]); R[k] = dict(error=ci(np.abs(E).mean(1)), signed=ci(E.mean(1)), error_twice=ci(np.abs(E[:, 2])), signed_twice=ci(E[:, 2])); print("  %-14s error %.2f [%.2f, %.2f]  signed %+.2f [%+.2f, %+.2f]  twice the crews: error %.2f, signed %+.2f" % (k, *R[k]["error"], *R[k]["signed"], R[k]["error_twice"][0], R[k]["signed_twice"][0]))
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")



def restart(a, b, start="5", name=None):
    """After the registered reading, descriptive: the queue with a hard ceiling when its fit starts with a ceiling that binds. With the registered start (7.4) some
    fits lower the load until the ceiling never binds, and then no gradient brings the queue back."""
    seeds = [str(s) for s in range(int(a), int(b) + 1)]; F = {k: json.loads((OUT / f"counts_damage_{f}.json").read_text()) for k, f in (("registered start", "hard"), (f"start {np.exp(float(start)):.0f}", f"hard_from_{start}"), ("AsymODE", "soft"))}; ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]  # noqa: E731
    d = {k: np.array([np.array(v[s]["saved"]) - np.array(v[s]["true"]) for s in seeds]) for k, v in F.items()}; e = {k: np.abs(v).mean(1) for k, v in d.items()}; R = dict(worlds=len(seeds))
    for k, v in d.items(): R[k] = dict(error=ci(e[k]), signed=ci(v.mean(1)), twice=ci(np.abs(v[:, 2])), worlds_without_a_queue=[s for s in seeds if F[k][s]["saved"][2] < 1], minus_asymode=ci(e[k] - e["AsymODE"])); print(f"  {k:18s}", {q: (np.round(x, 2).tolist() if q != "worlds_without_a_queue" else x) for q, x in R[k].items()})
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"fit": fit, "read": read, "restart": restart}[sys.argv[1]](*sys.argv[2:])
