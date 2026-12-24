"""What are twice the crews worth if they come late? (notes/LATE_HELP_SCOPE_20261224_ZH.md)

By the waiting law, customer-hours still to come from a share q out are tau q + kappa q^2 / m. So m times the crews from that moment on save
kappa q^2 (1 - 1/m): the value of help falls with the square of the outages still open when it arrives.

  python late_help.py world <first> <last>        repair worlds of line_worlds.draw: 120 past storms, 100 future ones repaired again with twice the
                                                  crews from 0, 12, 24, 48 hours after the forecast origin (hour 12)   -> late_<seed>.npz
  python late_help.py fit <first> <last>          AsymODE as in open_worlds.py (abs, open, clock, 400 steps, same seeds), then asked with m = 2 from
                                                  the hour of arrival                                                  -> late_fit.json
  python late_help.py read <first> <last> [name]  errors in the share of a season's customer-hours that the help saves

No method sees the later storms' damage: AsymODE and the law get the noisy damage forecast of the origin, as in the other price tests."""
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

DELAY, M = (0, 12, 24, 48), 2.0


def world(a, b):
    """line_worlds.simulate with other plans: today's crews, and twice the crews from hour 12 + delay"""
    F = dict(np.load(J.BANK))
    for seed in range(int(a), int(b) + 1):
        f = OUT / f"late_{seed}.npz"
        if f.exists(): continue
        t0 = time.time(); w = L.draw(seed); rng = np.random.default_rng([20261602, seed]); N, pool = J.region(rng); C = J.crews(N, pool, w["c"]); J.NIGHT = w["night"]; NP = np.bincount(pool, N); kw = dict(order=w["order"], local=w["local"], aid=w["aid"]); P = lambda o: np.stack([o[pool == q].sum(0) / NP[q] for q in range(J.POOLS)]); A = dict(size=[], past=[], size_future=[], plans=[], X=[], Y=[]); k = 0  # noqa: E731, B023
        while len(A["past"]) + len(A["plans"]) < PAST + FUTURE:
            s = J.storm(N, pool, F, np.random.default_rng([20261603, seed, k])); k += 1; out = J.repair(s, N, pool, C, **kw)["out"]; y = P(out)
            if (y[:, :H0 + 1].max(1) * NP).sum() / NP.sum() < .003: continue
            A["X"].append(s["x"].astype(np.float32)); A["Y"].append((out / N[:, None]).astype(np.float32)); e = np.exp(s["x"]); d = np.maximum(out[:, :H0 + 1].max(1), e[:, :H0].sum(1) * N) + e[:, H0:H0 + T].sum(1) * N; size = np.array([d[pool == q].sum() / NP[q] for q in range(J.POOLS)])
            if len(A["past"]) < PAST: A["size"].append(size); A["past"].append(y[:, H0 + 1:H0 + T + 1].sum(1))
            else: A["size_future"].append(size); A["plans"].append(np.stack([y[:, H0 + 1:H0 + T + 1]] + [P(J.repair(s, N, pool, C, m=M, since=H0 + q, **kw)["out"])[:, H0 + 1:H0 + T + 1] for q in DELAY]))
        np.savez_compressed(f, **{k_: np.array(v) for k_, v in A.items()}, NP=NP, N=N, pool=pool, **{f"w_{k_}": v for k_, v in w.items()}); print(seed, w["order"], "%.0f s" % (time.time() - t0), flush=True)


def fit(a, b, steps=400):
    """The training of open_worlds.main (abs, open, clock), word for word; only the questions at the end differ."""
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); Zs = [np.load(OUT / f"late_{s}.npz") for s in seeds]; R = len(seeds); ten = lambda f: torch.as_tensor(np.stack([f(Z) for Z in Zs]).astype(np.float32))  # noqa: E731
    X, Y, N, W = ten(lambda Z: Z["X"][..., H0:H0 + T]), ten(lambda Z: Z["Y"][..., H0:H0 + T + 1]), ten(lambda Z: Z["N"]), ten(lambda Z: around(Z["N"], Z["pool"])); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24; clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3)
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), 2.0)); P = {k: v.requires_grad_() for k, v in P.items()}; e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731

    def roll(x, p0, m=None):
        """m: crews per hour [T], today's = 1"""
        u = 1 - torch.exp(-torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * x)); c = clock.expand(*x.shape, 4); z = torch.cat([(0 * x)[..., None], c], -1); r = torch.sigmoid(torch.einsum("rsitk,rk->rsit", torch.tanh(torch.einsum("rsitc,rck->rsitk", z, P["W1"]) + P["b1"][:, None, None, None]), P["W2"]) + e(P["b2"], 3)); k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); p = p0; out = []; ar = lambda q: torch.einsum("rij,rsj->rsi", W, q)  # noqa: E731
        for t in range(x.shape[-1]): L_ = (k0 * p + k1 * ar(p)) / (1.0 if m is None else m[t]); p = p + u[..., t] * (1 - p) - r[..., t] * p / (1 + L_); out.append(p)
        return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(steps), .001); t0 = time.time()
    for i in range(int(steps)):
        q = roll(X[:, :PAST], Y[:, :PAST, :, 0]); y = Y[:, :PAST, :, 1:]; l_ = (q - y).abs().mean((1, 2, 3)); opt.zero_grad(); l_.sum().backward(); opt.step(); sch.step()
        if i % 100 == 0 or i == int(steps) - 1: print(seeds[0], i, "%.6f" % float(l_.mean()), "%.0f s" % (time.time() - t0), flush=True)
    f = OUT / "late_fit.json"; D = json.loads(f.read_text()) if f.exists() else {}
    with torch.no_grad():
        x, p0 = X[:, PAST:], Y[:, PAST:, :, 0]; hours = lambda q: (q * N[:, None, :, None]).sum((1, 2)).numpy()  # noqa: E731
        base = hours(roll(x, p0)); plans = [hours(roll(x, p0, [M if t >= d else 1.0 for t in range(T)])) for d in DELAY]
        for j, s in enumerate(seeds): D[str(s)] = dict(base=base[j].tolist(), plans=[p[j].sum() for p in plans], k=torch.exp(P["k"][j]).tolist())
    f.write_text(json.dumps(D, default=float))


def lawclock(tau, kap, A, h):
    """share still out h hours after a storm of size A under the waiting law: tau ln(A / q) + 2 kappa (A - q) = h"""
    lo, hi = np.zeros_like(A), A.copy()
    for _ in range(60): q = (lo + hi) / 2; late = tau * np.log(np.maximum(A, 1e-12) / np.maximum(q, 1e-300)) + 2 * kap * (A - q) > h; lo, hi = np.where(late, q, lo), np.where(late, hi, q)
    return (lo + hi) / 2


def answers(s, D):
    """share of the season's customer-hours saved by twice the crews, by delay: truth, AsymODE, the law (with its own clock), and two rules that spread today's hours"""
    Z = np.load(OUT / f"late_{s}.npz"); NP = Z["NP"]; tot = lambda v: float((v * NP).sum()); W = np.einsum("spqt,q->pt", Z["plans"], NP); base = W[0].sum(); truth = 100 * (1 - W[1:].sum(1) / base); d = D[str(s)]; own = np.array(d["base"])  # noqa: E731
    tau, kap = L.line(Z["size"].ravel(), Z["past"].ravel(), np.broadcast_to(NP, Z["past"].shape).ravel()); A = Z["size_future"]; H = tot(tau * A + kap * A ** 2); law = np.array([100 * tot(kap * lawclock(tau, kap, A, h) ** 2) * (1 - 1 / M) / H for h in DELAY]); left = np.array([own[h:].sum() / own.sum() for h in DELAY])
    return dict(true=truth, asymode=100 * (1 - np.array(d["plans"]) / own.sum()), law=law, rule=100 * (1 - 1 / M) * left, prorated=law[0] * left, out_at_arrival=np.array([W[0][max(h - 1, 0)] for h in DELAY]) / W[0].max(), left_true=np.array([W[0][h:].sum() / base for h in DELAY]))


def read(a, b, name=None):
    D = json.loads((OUT / "late_fit.json").read_text()); S = {s: answers(s, D) for s in range(int(a), int(b) + 1)}; ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; f = lambda v: "%.2f [%.2f, %.2f]" % tuple(v); Z = lambda k: np.array([v[k] for v in S.values()])  # noqa: E731
    R = dict(worlds=len(S), delay=DELAY, m=M, true=[ci(v) for v in Z("true").T], out_at_arrival=[ci(v) for v in Z("out_at_arrival").T], per_world={str(k): {q: x.tolist() for q, x in v.items()} for k, v in S.items()}); own = np.abs(Z("asymode") - Z("true"))
    print("worlds", len(S), "| saved by twice the crews, by delay:", [f(v) for v in R["true"]], "| still out at arrival", [f(v) for v in R["out_at_arrival"]])
    for k in ("asymode", "law", "rule", "prorated"):
        E = Z(k) - Z("true"); R[k] = dict(error_late=ci(np.abs(E[:, 1:]).mean(1)), signed=[ci(v) for v in E.T], error=[ci(np.abs(v)) for v in E.T], asymode_minus=ci((own[:, 1:] - np.abs(E[:, 1:])).mean(1))); print("%-9s late, mean of three %s | by delay %s | signed %s | AsymODE minus it %s" % (k, f(R[k]["error_late"]), [round(v[0], 1) for v in R[k]["error"]], [round(v[0], 1) for v in R[k]["signed"]], f(R[k]["asymode_minus"])))
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"world": world, "fit": fit, "read": read}[sys.argv[1]](*sys.argv[2:])
