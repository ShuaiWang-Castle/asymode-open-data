"""How good must the forecast of the damage be, and what else must be known, to value crews? (notes/ROBUST_WORLDS_SCOPE_20261226_ZH.md)

The simulated worlds of line_worlds.py, but what the methods are told is worse, or the weather stops crews. Errors of the forecast on top of the noise of 0.4 that
every county has:
  storm   one factor for the whole storm, normal in logs with this standard deviation            hours   the whole storm comes earlier or later, normal, this many hours
  coming  1: only the coming storms have these errors, past damage is on record; 0: past storms were known by forecasts of the same kind
  pools   "mixed": half of the counties of every crew pool are told to belong to another pool; "one": one pool for all
  wind    in the hours in which the damage rate of a pool is above half of its highest value, only half of its crews can work (other truth, same storms)
  form    "us": the repair network reads the forecast of the damage as well as the clock, as the network for US storms reads the weather

  python robust_worlds.py world <first> <last>                        the storms and their repairs, as drawn and with the wind
  python robust_worlds.py fit <first> <last> <variant> [steps]        AsymODE (open_worlds.py: damage, absolute error, open load, clock), its curves for a smaller storm, two forms of the waiting law
  python robust_worlds.py boost <first> <last> <variant>              boosting and a log-linear rule (line_worlds.py direct), asked for a smaller storm
  python robust_worlds.py read <first> <last> [name]"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import jobsim as J
import line_worlds as L
from line_worlds import PAST, line, predict
from probe import RES
from whatif import H0, OUT, T, around

D = OUT / "robust"; D.mkdir(exist_ok=True); MS = (1.25, 1.5, 2.0)
VARIANTS = {"as drawn": {}, "on record, 0.6 and 3 h": dict(storm=.6, hours=3., coming=1), "0.6 and 3 h": dict(storm=.6, hours=3.), "storm 0.3": dict(storm=.3), "storm 0.6": dict(storm=.6), "storm 1.0": dict(storm=1.), "on record, storm 0.6": dict(storm=.6, coming=1), "on record, storm 1.0": dict(storm=1., coming=1),
            "3 hours": dict(hours=3.), "wrong pools": dict(pools="mixed"), "one pool": dict(pools="one"), "wind": dict(wind=1), "US form": dict(form="us"), "US form, wind": dict(form="us", wind=1)}


def able(S, pool):
    """share of a pool's crews that can work: half in the hours in which the damage rate is above half of its highest value"""
    r = np.stack([S["lam"][pool == q].mean(0) for q in range(J.POOLS)], 1); return np.where(r > .5 * r.max(0), .5, 1.0)


def world(a, b):
    plain = J.repair
    for seed in range(int(a), int(b) + 1):
        w = L.draw(seed); t0 = time.time()
        for kind in ("drawn", "wind"):
            J.repair = plain if kind == "drawn" else (lambda S, N, pool, crews, **kw: plain(S, N, pool, crews, able=able(S, pool), **kw)); keep, L.PLANS = L.PLANS, L.PLANS[:4]
            try: Z = L.simulate(seed, w)
            finally: J.repair, L.PLANS = plain, keep
            np.savez_compressed(D / f"{kind}_{seed}.npz", **{k: Z[k] for k in ("X", "Y", "plans", "NP", "N", "pool")})
        print(seed, w["order"], "%.0f s" % (time.time() - t0), flush=True)


def told(Z, seed, storm=0.0, hours=0.0, coming=0, pools="true", **_):
    """what the methods are told: log damage rate [storm, county, hour] and the pool of every county"""
    g = np.random.default_rng([20261605, int(seed)]); X = Z["X"].astype(np.float32).copy(); S = len(X); new = np.arange(S) >= PAST if coming else np.ones(S, bool); e, d = storm * g.normal(size=S) * new, np.rint(hours * g.normal(size=S)).astype(int) * new; pool = Z["pool"].copy(); X += e[:, None, None].astype(np.float32); t = np.arange(X.shape[-1])
    for s in np.flatnonzero(d): X[s] = X[s][:, np.clip(t - d[s], 0, len(t) - 1)]
    if pools == "one": pool = np.zeros_like(pool)
    if pools == "mixed":
        for q in np.unique(Z["pool"]): pool[g.permutation(np.flatnonzero(Z["pool"] == q))[:J.PER // 2]] = (q + 1) % J.POOLS
    return X, pool


def laws(Z, X, pool):
    """hours = tau + kappa size, read off the past storms. "law": the size is what was out at most or was forecast so far, plus the forecast of the rest (line_worlds.py);
    "rescaled": the forecast of the rest is rescaled by what is out so far over what was forecast so far"""
    N, Y = Z["N"], Z["Y"]; q = np.unique(pool); NP = np.bincount(pool, N)[q]; e = np.exp(X); P = lambda v: np.stack([(v * N)[:, pool == p].sum(1) for p in q], 1) / NP; top, so_far, rest = Y[..., :H0 + 1].max(-1), e[..., :H0].sum(-1), e[..., H0:H0 + T].sum(-1); y = P(Y[..., H0 + 1:H0 + T + 1].sum(-1)); out = {}  # noqa: E731
    for k, s in (("law", P(np.maximum(top, so_far) + rest)), ("rescaled", P(top) * (1 + P(rest) / np.maximum(P(so_far), 1e-9)))):
        w = np.broadcast_to(NP, s[:PAST].shape); tau, kap = line(s[:PAST].ravel(), y[:PAST].ravel(), w.ravel()); W = [(predict(tau, kap, s[PAST:], m) * NP).sum() for m in (1, *MS)]; out[k] = [100 * (1 - v / W[0]) for v in W[1:]]
    return out


def truth(Z): w = (Z["plans"][:, :4] * Z["NP"]).sum((0, 2)); return (100 * (1 - w[1:] / w[0])).tolist()


def load(s, variant): V = VARIANTS[variant]; Z = dict(np.load(D / f"{'wind' if V.get('wind') else 'drawn'}_{s}.npz")); return Z, *told(Z, s, **V)


def fit(a, b, variant, steps=400):
    import torch
    torch.set_num_threads(2); torch.manual_seed(0); seeds = list(range(int(a), int(b) + 1)); A = [load(s, variant) for s in seeds]; R = len(seeds); ten = lambda v: torch.as_tensor(np.stack(v).astype(np.float32)); us = VARIANTS[variant].get("form") == "us"  # noqa: E731
    X, Y, N, W = ten([x[..., H0:H0 + T] for _, x, _ in A]), ten([Z["Y"][..., H0:H0 + T + 1] for Z, _, _ in A]), ten([Z["N"] for Z, _, _ in A]), ten([around(Z["N"], p) for Z, _, p in A]); h = 2 * np.pi * (np.arange(H0, H0 + T) % 24) / 24; clock = torch.as_tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1).astype(np.float32)); g = torch.Generator().manual_seed(3); e = lambda v, d: v.view(-1, *([1] * d))  # noqa: E731
    P = dict(a0=torch.zeros(R), a1=torch.ones(R), W1=.5 * torch.randn(R, 5, 6, generator=g), b1=.5 * torch.randn(R, 6, generator=g), W2=.1 * torch.randn(R, 6, generator=g), b2=torch.full((R,), -2.0), k=torch.full((R, 2), 2.0)) | (dict(V=torch.zeros(R, 6)) if us else {}); P = {k: v.requires_grad_() for k, v in P.items()}

    def roll(x, p0, m=1.0):
        u = 1 - torch.exp(-torch.exp(e(P["a0"], 3) + e(P["a1"], 3) * x)); H = torch.einsum("tc,rck->rtk", torch.cat([torch.zeros(T, 1), clock], -1), P["W1"]) + P["b1"][:, None]; k0, k1 = (e(torch.exp(P["k"][:, j]), 2) for j in (0, 1)); p = p0; out = []
        for t in range(T): z = H[:, t][:, None, None] + ((x[..., t] + 8) / 3)[..., None] * P["V"][:, None, None] if us else H[:, t][:, None, None]; r = torch.sigmoid((torch.tanh(z) * P["W2"][:, None, None]).sum(-1) + e(P["b2"], 2)); p = p + u[..., t] * (1 - p) - r * p / (1 + (k0 * p + k1 * torch.einsum("rij,rsj->rsi", W, p)) / m); out.append(p)
        return torch.stack(out, -1)
    opt = torch.optim.Adam([dict(params=[v for k, v in P.items() if k != "k"], lr=.03), dict(params=[P["k"]], lr=.1)]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(steps), .001); t0 = time.time()
    for i in range(int(steps)): l_ = (roll(X[:, :PAST], Y[:, :PAST, :, 0]) - Y[:, :PAST, :, 1:]).abs().mean((1, 2, 3)); opt.zero_grad(); l_.sum().backward(); opt.step(); sch.step()
    with torch.no_grad():
        x, p0 = X[:, PAST:], Y[:, PAST:, :, 0]; tot = lambda x, p0, m=1.0: (roll(x, p0, m).sum(-1) * N[:, None]).sum((1, 2)).numpy(); w0 = tot(x, p0); own = np.stack([100 * (1 - tot(x, p0, m) / w0) for m in MS], 1); small = np.stack([100 * (1 - m * tot(x - float(np.log(m)), p0 / m) / w0) for m in MS], 1)  # noqa: E731
    for j, (s, (Z, x, p)) in enumerate(zip(seeds, A)): (D / f"{variant}_{s}.json").write_text(json.dumps(dict(true=truth(Z), asymode=own[j].tolist(), smaller=small[j].tolist(), **laws(Z, x, p), total=float(w0[j] / (Z["Y"][PAST:, :, H0 + 1:H0 + T + 1].sum(-1) * Z["N"]).sum()))))
    print(variant, seeds[0], "fitted, %.0f s" % (time.time() - t0), flush=True)


def boost(a, b, variant):
    keep = L.OUT; f = D / "told" / variant.replace(" ", "_").replace(",", ""); f.mkdir(parents=True, exist_ok=True)
    for s in range(int(a), int(b) + 1):
        Z, x, p = load(s, variant); np.savez(f / f"line_{s}.npz", X=x, Y=Z["Y"], N=Z["N"], pool=p); L.OUT = f; L.direct(s, s); L.OUT = keep; Q = np.load(f / f"line_direct_{s}.npz"); (D / f"trees_{variant}_{s}.json").write_text(json.dumps({k: [100 * (1 - v / Q[f"{k}|future"][0][0]) for v in Q[f"{k}|future"][0][1:4]] for k in ("boost", "loglinear")})); (f / f"line_{s}.npz").unlink()


ci = lambda v, q=.025: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [q, 1 - q]).tolist()]  # noqa: E731


def read(a, b, name=None):
    S = list(range(int(a), int(b) + 1)); O = dict(worlds=S); f3 = lambda v: "%4.1f [%4.1f, %4.1f]" % tuple(v); err = lambda x, t: float(np.abs(np.array(x) - t).mean()); E = {}  # noqa: E731
    for v in VARIANTS:
        if not all((D / f"{v}_{s}.json").exists() for s in S): continue
        R = [json.loads((D / f"{v}_{s}.json").read_text()) for s in S]; TR = np.array([r["true"] for r in R]); [r.update(json.loads(q.read_text())) for r, s in zip(R, S) if (q := D / f"trees_{v}_{s}.json").exists()]
        e = {k: np.array([err(r[k], r["true"]) for r in R]) for k in ("asymode", "smaller", "law", "rescaled", "boost", "loglinear") if all(k in r for r in R)}; e["rule"] = np.array([err(100 * (1 - 1 / np.array(MS)), t) for t in TR]); e["average"] = np.array([err(np.delete(TR, i, 0).mean(0), t) for i, t in enumerate(TR)]); e["better law"] = np.full(len(S), np.nan); best = min(("law", "rescaled"), key=lambda k: e[k].mean()); e["better law"] = e[best]; deep = TR[:, 2] >= 40; E[v] = e
        O[v] = dict(error={k: ci(x) for k, x in e.items()}, signed={k: ci(np.array([(np.array(r[k]) - r["true"]).mean() for r in R])) for k in ("asymode", "smaller", "law", "rescaled")}, minus_law=ci(e["asymode"] - e["law"]), minus_better_law=ci(e["asymode"] - e["better law"]), better_law=best, minus_rule=ci(e["asymode"] - e["rule"]), true=TR.mean(0).tolist(), deep=dict(worlds=int(deep.sum()), **{k: [float(x[deep].mean()) if deep.any() else None, float(x[~deep].mean()) if (~deep).any() else None] for k, x in e.items()}), per_world={k: [round(float(z), 2) for z in x] for k, x in e.items()}, total=float(np.mean([r["total"] for r in R])))
        print("%-24s AsymODE %s (%+.1f) | smaller storm %s | law %s (%+.1f), rescaled %s | %s | rule %.1f, average %.1f | AsymODE minus the better law %s" % (v, f3(ci(e["asymode"])), O[v]["signed"]["asymode"][0], f3(ci(e["smaller"])), f3(ci(e["law"])), O[v]["signed"]["law"][0], f3(ci(e["rescaled"])), "boosting " + f3(ci(e["boost"])) if "boost" in e else "-", e["rule"].mean(), e["average"].mean(), f3(O[v]["minus_better_law"])))
    if "on record, 0.6 and 3 h" in E and "0.6 and 3 h" in E:
        x, y = E["on record, 0.6 and 3 h"], E["0.6 and 3 h"]; O["readings"] = dict(primary=ci(x["asymode"]), primary_passed=ci(x["asymode"])[2] < 5, record=ci(y["asymode"] - x["asymode"]), record_passed=ci(y["asymode"] - x["asymode"])[1] > 0, network=ci(y["asymode"] - y["better law"]))
        if "wind" in E: q = ci(E["wind"]["asymode"] - E["wind"]["better law"]); O["readings"] |= dict(wind=ci(E["wind"]["asymode"]), wind_passed=ci(E["wind"]["asymode"])[2] < 5, network_wind=q, network_passed=O["readings"]["network"][2] < 0 and q[2] < 0)
        if "US form" in E: d = ci(E["US form"]["asymode"] - E["as drawn"]["asymode"]); O["readings"] |= dict(us_form=d, us_form_passed=d[1] > 0)
        print({k: (f3(v) if isinstance(v, list) else v) for k, v in O["readings"].items()})
    if name: (RES / f"{name}.json").write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": {"world": world, "fit": fit, "boost": boost, "read": read}[sys.argv[1]](*sys.argv[2:])
