"""Same forecast, other advice? AsymODE and versions without one asymmetry in the repair worlds: the error of the outage forecast with today's crews beside
the error in what more crews save. Everything but the switched-off part is that of counts_worlds.py ("damage", "soft"): data, loss, steps, seed.

  p <- p + damage - repair,   u = 1 - exp(-exp(a0 + a1 x)),  L = k0 p + k1 (mean share out in the pool),  r from the clock

  full          damage u (1 - p),                       repair r p / (1 + L / m)                                  equation (2)
  populations   damage 10 u (p + eps) (1 - p),          repair as in full                                         outages breed outages, beside a spontaneous rate: eps starts at 1% as in the US control;
                                                                                                                  "from 1.0": it starts at 100%, where the form is close to that of full
  inputs        damage (1 - (1 - u) e^{-(k2 p + k3 pool mean)}) (1 - p),   repair as in full; r also reads x      the load causes damage as well
  rates         damage as in full,                      repair m r p, r also reads the load as a plain input      no ceiling: crews can only speed up repair
  none          damage of "populations" with u from a network of x, load and clock; repair of "rates", r also reads x
  twin          not fitted: "full" with the repairs that the load holds up booked as damage (Theorem 1), repair m r p; forecasts equal "full" with m = 1

Every version is asked twice: through its own place for crews ("saved"), and for a storm of 1/m the size with today's crews (Theorem 2, "saved_by_size": damage and
outages at the start divided by m, customer-hours multiplied by m). "rates" and "none" are also asked with m in another place ("saved_by_load"): the load that their networks
read is divided by m, as the load per crew, and nothing multiplies the repair rate. In the other versions this is their own place.

"booked": all damage that the version books in the later storms, over that of the noisy forecast; what it has too much is held-up repairs taken for damage.

usage: python asym_worlds.py fit <first world> <last world> <version> [steps, or "again" for the constants already fitted [another start: of the spontaneous rate, or of the load's constants in the damage]] | read <first> <last> [name]
       (answers in runs/.../whatif/asym_<world>_<version>.json, one file per version, so that versions can be fitted side by side; fitted constants in asym_fit_<version>_<first world>.npz; another
       start than 0.01 is stored under its own name)"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from line_worlds import PAST, PLANS
from probe import RES
from whatif import H0, OUT, T, around

GAIN, MS = 10.0, [m for m, _ in PLANS[1:4]]
VERSIONS = ("full", "twin", "populations", "populations from 1.0", "inputs", "rates", "none")


def fit(a, b, version, steps=400, start=.01):
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); Zs = [np.load(OUT / f"line_{s}.npz") for s in seeds]; R = len(seeds); ten = lambda f: torch.as_tensor(np.stack([f(Z) for Z in Zs]).astype(np.float32))  # noqa: E731
    X, Y, N, W = ten(lambda Z: Z["X"][..., H0:H0 + T]), ten(lambda Z: Z["Y"][..., H0:H0 + T + 1]), ten(lambda Z: Z["N"]), ten(lambda Z: around(Z["N"], Z["pool"])); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24
    clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3); e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), 2.0))
    if version in ("populations", "none"): P |= dict(a0=torch.zeros(R) if float(start) == .01 else torch.full((R,), -float(np.log(GAIN * float(start)))), eps=torch.full((R,), float(np.log(np.expm1(float(start))))))
    if version == "inputs": P |= dict(kd=torch.full((R, 2), -5.0 if float(start) == .01 else float(np.log(float(start)))), V=torch.zeros(R, 6))
    if version in ("rates", "none"): P |= dict(V=torch.zeros(R, 3, 6))
    if version == "none": P |= dict(U1=.5 * torch.randn(R, 7, 6, generator=g), c1=.5 * torch.randn(R, 6, generator=g), U2=.0 * torch.randn(R, 6, generator=g))
    P = {k: v.requires_grad_() for k, v in P.items()}; lg = lambda v: (torch.log(v.clamp(min=0) + 1e-3) + 5) / 2; ar = lambda q: torch.einsum("rij,rsj->rsi", W, q)  # noqa: E731

    def roll(x, p0, m=1.0, twin=False, per_crew=1.0):
        base = torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * x); k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); eps = torch.nn.functional.softplus(P["eps"])[:, None, None] if "eps" in P else None; hid = lambda t: torch.einsum("tc,rck->rtk", clock, P["W1"][:, 1:]) + P["b1"][:, None]  # noqa: E731
        H_ = hid(None); p = p0; out = []; hits = 0
        for t in range(x.shape[-1]):
            z = H_[:, t][:, None, None]; xt = (x[..., t] + 8) / 3; pbar = ar(p)
            if version == "inputs": z = z + xt[..., None] * P["V"][:, None, None]
            if version in ("rates", "none"): z = z + lg(p / per_crew)[..., None] * P["V"][:, 0][:, None, None] + lg(pbar / per_crew)[..., None] * P["V"][:, 1][:, None, None] + (xt[..., None] * P["V"][:, 2][:, None, None] if version == "none" else 0)
            r = torch.sigmoid((torch.tanh(z) * P["W2"][:, None, None]).sum(-1) + e(P["b2"], 2)); hz = base[..., t]
            if version == "none":
                f = torch.stack([xt, lg(p / per_crew), lg(pbar / per_crew), *(clock[t, j].expand_as(p) for j in range(4))], -1); hz = hz * torch.exp((torch.tanh(torch.einsum("rsic,rck->rsik", f, P["U1"]) + P["c1"][:, None, None]) * P["U2"][:, None, None]).sum(-1))
            if version == "inputs": kd = torch.exp(P["kd"]); hz = hz + e(kd[:, 0], 2) * p + e(kd[:, 1], 2) * pbar
            u = 1 - torch.exp(-hz); hit = GAIN * u * (p + eps) * (1 - p) if eps is not None else u * (1 - p)
            if version in ("rates", "none"): rep = (m * r).clamp(max=1) * p
            else:
                L = k0 * p + k1 * pbar
                if twin: hit = hit + r * p * L / (1 + L); rep = (m * r).clamp(max=1) * p
                else: rep = r * p / (1 + L / m)
            hits = hits + hit; p = (p + hit - rep).clamp(0, 1); out.append(p)
        roll.hits = hits; return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1 if steps == "again" else int(steps), .001); t0 = time.time()
    kept = OUT / f"asym_fit_{version}{'' if float(start) == .01 else f' from {start}'}_{seeds[0]}.npz"
    if steps == "again":
        with torch.no_grad(): K = np.load(kept); assert K["worlds"].tolist() == seeds; [P[k].copy_(torch.as_tensor(K[k])) for k in P]
    for i in range(0 if steps == "again" else int(steps)):
        l_ = (roll(X[:, :PAST], Y[:, :PAST, :, 0]) - Y[:, :PAST, :, 1:]).abs().mean((1, 2, 3)); opt.zero_grad(); l_.sum().backward(); opt.step(); sch.step()
        if i % 100 == 0 or i == int(steps) - 1: print(version, seeds[0], i, "%.6f" % float(l_.mean()), "%.0f s" % (time.time() - t0), flush=True)
    with torch.no_grad():
        x, p0, y = X[:, PAST:], Y[:, PAST:, :, 0], Y[:, PAST:, :, 1:]; wt = (N / N.sum(1, keepdim=True))[:, None, :, None]
        if steps != "again": np.savez_compressed(kept, worlds=seeds, **{k: v.numpy() for k, v in P.items()})
        for nm, tw in ((version if float(start) == .01 else f"{version} from {start}", False), *((("twin", True),) if version == "full" else ())):
            q = roll(x, p0, twin=tw); bk = (roll.hits * N[:, None]).sum((1, 2)) / (x.exp().sum(-1) * N[:, None]).sum((1, 2)); mae = (wt * (q - y).abs()).sum((1, 2, 3)) / (wt * y).sum((1, 2, 3)); tot = lambda v: (v.sum(-1) * N[:, None]).sum((1, 2)).numpy(); w0 = tot(q); S = np.stack([100 * (1 - tot(roll(x, p0, m, tw)) / w0) for m in MS], 1); Q = np.stack([100 * (1 - m * tot(roll(x - float(np.log(m)), p0 / m, 1.0, tw)) / w0) for m in MS], 1); C = np.stack([100 * (1 - tot(roll(x, p0, per_crew=m)) / w0) for m in MS], 1) if version in ("rates", "none") else S; st = (q.sum(-1) * N[:, None]).sum(2), (y.sum(-1) * N[:, None]).sum(2)  # noqa: E731, B023
            for j, s in enumerate(seeds):
                w = (Zs[j]["plans"][:, :4] * Zs[j]["NP"]).sum((0, 2)); f = OUT / f"asym_{s}_{nm.replace(' ', '_')}.json"; D = {}
                D[nm] = dict(true=(100 * (1 - w[1:] / w[0])).tolist(), saved=S[j].tolist(), saved_by_size=Q[j].tolist(), saved_by_load=C[j].tolist(), forecast_error=100 * float(mae[j]), storm_error=100 * float((st[0][j] - st[1][j]).abs().sum() / st[1][j].sum()), total=float(w0[j] / float(st[1][j].sum())), booked=float(bk[j]), seed_rate=float(torch.nn.functional.softplus(P["eps"][j])) if "eps" in P else None); f.write_text(json.dumps(D))


def answers(s):
    """All versions of one world (the first development runs kept them in one file)."""
    D = {}
    for f in [OUT / f"asym_{s}.json", *sorted(OUT.glob(f"asym_{s}_*.json"))]: D |= json.loads(f.read_text()) if f.exists() else {}
    return D


def read(a, b, name=None):
    ks = range(int(a), int(b) + 1); D = {s: answers(s) for s in ks}; V = [v for v in VERSIONS if all(v in d for d in D.values())]; ci = lambda v, q=.025: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [q, 1 - q]).tolist()]; f3 = lambda v: "%.1f [%.1f, %.1f]" % tuple(v)  # noqa: E731
    g = {v: np.array([[np.abs(np.array(d[v]["saved"]) - d[v]["true"]).mean(), (np.array(d[v]["saved"]) - d[v]["true"]).mean(), d[v]["forecast_error"], d[v]["storm_error"], d[v]["saved"][2] - d[v]["true"][2], np.abs(np.array(d[v]["saved_by_size"]) - d[v]["true"]).mean(), (np.array(d[v]["saved_by_size"]) - d[v]["true"]).mean(), np.abs(np.array(d[v].get("saved_by_load", d[v]["saved"])) - d[v]["true"]).mean(), (np.array(d[v].get("saved_by_load", d[v]["saved"])) - d[v]["true"]).mean()] for d in D.values()]) for v in V}; rule = np.array([np.abs(100 * (1 - 1 / np.array(MS)) - d["full"]["true"]).mean() for d in D.values()]); R = dict(worlds=len(D), rule=ci(rule))
    print("worlds", len(D), "| speed-up rule", f3(R["rule"]))
    for v in V:
        x = g[v]; R[v] = dict(value_error=ci(x[:, 0]), value_signed=ci(x[:, 1]), signed_twice=ci(x[:, 4]), forecast_error=ci(x[:, 2]), storm_error=ci(x[:, 3]), forecast_ratio=ci(100 * (x[:, 2] / g["full"][:, 2] - 1)), minus_full=ci(x[:, 0] - g["full"][:, 0]), forecast_ratio90=ci(100 * (x[:, 2] / g["full"][:, 2] - 1), .05), by_size=ci(x[:, 5]), by_size_signed=ci(x[:, 6]), by_size_minus_full=ci(x[:, 5] - g["full"][:, 0]), own_minus_by_size=ci(x[:, 0] - x[:, 5]), by_load=ci(x[:, 7]), by_load_signed=ci(x[:, 8]), by_load_minus_full=ci(x[:, 7] - g["full"][:, 0]), by_load_minus_full90=ci(x[:, 7] - g["full"][:, 0], .05), own_minus_by_load=ci(x[:, 0] - x[:, 7]), better_place=ci(np.minimum(x[:, 0], x[:, 7])), better_place_minus_full=ci(np.minimum(x[:, 0], x[:, 7]) - g["full"][:, 0]), booked=ci(100 * (np.array([d[v].get("booked", np.nan) / d["full"].get("booked", np.nan) for d in D.values()]) - 1)))
        print("  %-20s value of crews: error %s signed %+.1f, minus full %s | asked for a smaller storm %s signed %+.1f, own place minus that %s | crews through the load per crew %s signed %+.1f | forecast error %s, against full %+.1f [%+.1f, %+.1f] %% | storm total %.1f | damage booked against full %+.0f %%" % (v, f3(R[v]["value_error"]), R[v]["value_signed"][0], f3(R[v]["minus_full"]), f3(R[v]["by_size"]), R[v]["by_size_signed"][0], f3(R[v]["own_minus_by_size"]), f3(R[v]["by_load"]), R[v]["by_load_signed"][0], f3(R[v]["forecast_error"]), *R[v]["forecast_ratio"], R[v]["storm_error"][0], R[v]["booked"][0]))
    ok = lambda v: R[v]["forecast_ratio"][2] < 2  # noqa: E731
    if all(v in R for v in ("inputs", "none", "rates", "populations")):
        R["readings"] = dict(primary=bool(ok("inputs") and R["inputs"]["minus_full"][1] > 0 and ok("none") and R["none"]["better_place_minus_full"][1] > 0), place=bool(R["rates"]["own_minus_by_load"][1] > 0), form=bool(max(map(abs, R["rates"]["by_load_minus_full90"][1:])) < 2), epidemic=bool(R["populations"]["minus_full"][1] > 0))
        print("registered: primary (no inputs, none of the three: forecast at most 2%% worse, value worse in the better of the two places): %s | inputs %s and %+.1f %% at most, none %s and %+.1f %% at most" % (R["readings"]["primary"], f3(R["inputs"]["minus_full"]), R["inputs"]["forecast_ratio"][2], f3(R["none"]["better_place_minus_full"]), R["none"]["forecast_ratio"][2]))
        print("  place of the crews without a ceiling, speed-up minus shared load: %s %s | shared load minus AsymODE, 90%%, mark +-2: %s %s | epidemic form minus AsymODE: %s %s" % (f3(R["rates"]["own_minus_by_load"]), R["readings"]["place"], f3(R["rates"]["by_load_minus_full90"]), R["readings"]["form"], f3(R["populations"]["minus_full"]), R["readings"]["epidemic"]))
    if name: (RES / f"{name}.json").write_text(json.dumps(R | dict(per_world={str(s): d for s, d in D.items()}), indent=1) + "\n")


if __name__ == "__main__": {"fit": fit, "read": read}[sys.argv[1]](*sys.argv[2:])
