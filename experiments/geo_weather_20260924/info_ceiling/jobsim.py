"""Fault-by-fault repair simulator for the what-if test (notes/WHATIF_SCOPE_20261222_ZH.md). Not the model's equation: finite crews work on single
faults, in 15-minute steps, with a switching task that brings part of the customers back before the repair, fewer crews at night, and a service order.

Fault sizes, the part restored by switching and the hours of work are drawn from recorded faults on storm-hit equipment that started in normal hours
(UK Power Networks IIS restoration stages, CC BY 4.0, development years). Crew numbers are set so that the simulated recovery slows with the
neighbours' outage as it does in the public US county records (dm_stage.py law).

usage: python jobsim.py bank | speed | calibrate <crews> <storms> <order> <local part> <outside help>
"""
from __future__ import annotations

import heapq
import json
import sys

import numpy as np
import pandas as pd

from probe import RES, ROOT

BANK = ROOT / "data" / "interim" / "panel_v1" / "ukpn_fault_bank.npz"                  # not in git
POOLS, PER, HOURS, ORIGIN, Q = 4, 6, 144, 12, 4                                        # crew pools, counties per pool, hours, forecast origin, steps per hour
NIGHT, CREWS = .4, 1.0                                                                 # share of the crews at work at night; crews per 5,000 customers
LOCAL, AID, AID_LAG, AID_MAX = .8, .3, 12, 4.0                                         # part of the crews tied to one county; outside help per % of customers hit, its delay and its limit


def bank():
    """Recorded faults in normal hours: customers, share waiting for the repair, hours to the switching, hours from there to the end."""
    from tf2_ukpn import DEV, load
    from tf3_blind import SPEC, backlog
    S = json.loads(SPEC.read_text()); j, _ = load(DEV); hit = j.mei.astype(str).isin(S["storm_hit"]).to_numpy(); B = backlog(j, hit, S["areas"]); X = B["open"] / np.array(S["usual"])[:, None]; t = np.minimum(np.floor(B["s"]).astype(int), B["T"] - 1)
    keep = hit & (X[B["a"], t] <= 1.5); st = j.attrs["stages"]; g = st[st.inc.isin(set(j.inc[keep]))].copy(); g["h"] = (g.e - g.s).dt.total_seconds() / 3600; g["end"] = g.groupby("inc").e.transform("max"); g["start"] = g.groupby("inc").s.transform("min"); g["to"] = (g.e - g.start).dt.total_seconds() / 3600; tot = (g.end - g.start).dt.total_seconds() / 3600; g["last"] = g.to >= .98 * tot
    n = g.groupby("inc").n.sum(); late = g[g["last"]].groupby("inc").n.sum().reindex(n.index).fillna(0); early = g[~g["last"]]; w1 = (early.to * early.n).groupby(early.inc).sum() / early.groupby("inc").n.sum(); H = tot.groupby(g.inc).max(); w1 = w1.reindex(n.index).fillna(0); w2 = np.maximum(H - w1, .25); ok = (H <= 48) & (n > 0)
    v = dict(n=n[ok].to_numpy(float), rho=(late / n)[ok].to_numpy(float), w1=w1[ok].to_numpy(float), w2=w2[ok].to_numpy(float)); np.savez(BANK, **v); q = lambda a: np.round(np.quantile(a, [.1, .5, .9, .99]), 2).tolist()  # noqa: E731
    print(len(v["n"]), "faults | customers", q(v["n"]), "mean", round(v["n"].mean(), 1), "| share waiting for the repair, mean", round(float(np.average(v["rho"], weights=v["n"])), 2), "| faults with a switching stage", round(float((v["w1"] > 0).mean()), 2), "| hours to switching", q(v["w1"][v["w1"] > 0]), "| repair hours", q(v["w2"]), "mean", round(float(v["w2"].mean()), 2))


def region(rng):
    return np.round(np.exp(rng.normal(np.log(40000), .6, POOLS * PER))), np.repeat(np.arange(POOLS), PER)


def storm(N, pool, F, rng):
    """One storm: hourly damage rate per county (expected share of customers hit), the noisy log rate that models may use, and the faults."""
    size = np.exp(np.log(.015) + 1.3 * (np.sqrt(.6) * rng.normal() + np.sqrt(.4) * rng.normal(size=POOLS)))[pool] * np.exp(rng.normal(-.125, .5, len(N))); t = np.arange(HOURS) + .5; c = rng.uniform(8, 16) + rng.uniform(-3, 3, POOLS)[pool]; w = rng.uniform(2.5, 6)
    f = np.exp(-((t - c[:, None]) / w) ** 2 / 2); f /= f.sum(1, keepdims=True)
    if rng.random() < .3:
        g = np.exp(-((t - rng.uniform(28, 60)) / rng.uniform(2.5, 6)) ** 2 / 2); f = f + .3 * g / g.sum()
    lam = np.minimum(size, .6)[:, None] * f; x = np.log(lam + 1e-7) + rng.normal(0, .4, len(N))[:, None]; k = rng.poisson(lam * N[:, None] / F["n"].mean()); i, h = np.nonzero(k); i, h = np.repeat(i, k[i, h]), np.repeat(h, k[i, h]); s = h + rng.random(len(h)); o = np.argsort(s); i, s = i[o], s[o]; b = rng.integers(0, len(F["n"]), len(s))
    return dict(lam=lam, x=x, county=i, start=s, n=F["n"][b], rho=F["rho"][b], w1=F["w1"][b], w2=F["w2"][b], draw=rng.random(len(s)), key=rng.random(len(s)))


def repair(S, N, pool, crews, order="switch first", harden=None, m=1.0, share=None, since=ORIGIN, local=LOCAL, aid=AID, able=None):
    """Hourly customers out [I, HOURS + 1], customers hit and back per hour, customer-hours, customers out longer than 24 and 48 h.
    crews: per pool; the part `local` of them works only in its own county (in proportion to customers), the rest anywhere in the pool. Outside help:
    AID_LAG hours after damage occurs the crews have grown by the factor 1 + aid x customers hit in the pool (in %), at most AID_MAX.
    harden: share of the faults removed per county; m: crew multiplier from hour `since`; share: pool -> group of pools whose mobile crews work
    together from then on; able [HOURS, pools]: share of the crews that the weather lets work in an hour (robust_worlds.py; None: all of them)."""
    I, T = len(N), HOURS * Q; keep = np.ones(len(S["start"]), bool) if harden is None else S["draw"] >= harden[S["county"]]; f = np.flatnonzero(keep); st = S["start"][f] * Q; k = 0; NP = np.bincount(pool, N)
    out = np.zeros(I); Y, A, R = np.zeros((I, HOURS + 1)), np.zeros((I, HOURS)), np.zeros((I, HOURS)); wait = [[] for _ in range(I)]; run = []; own = np.zeros(I, int); mob = np.zeros(POOLS, int); n = S["n"].astype(float).copy(); cnt, rho, w1, w2, key, s0 = S["county"], S["rho"], S["w1"], S["w2"], S["key"], S["start"]; hours = o24 = o48 = 0.0; g = np.arange(POOLS); jobs = np.zeros(HOURS + 1); wt = []; hitp = np.zeros((HOURS + 1, POOLS)); cum = np.zeros(POOLS)

    def prio(j, stage):
        c = n[j] * ((1 - rho[j]) if stage == 0 else rho[j]); return {"switch first": (stage, -c if stage == 0 else s0[j]), "largest first": (0, -c), "oldest first": (0, s0[j]), "random": (0, key[j])}[order]
    for t in range(T + 1):
        hr = t // Q
        if t == since * Q and share is not None:
            g = np.asarray(share); mob = np.bincount(g, mob, POOLS).astype(int); run = [(e, j, stage, w if w >= 0 else -1 - g[-1 - w]) for e, j, stage, w in run]; heapq.heapify(run)
        while run and run[0][0] <= t:                                                   # tasks that end by now
            e, j, stage, w = heapq.heappop(run); i = cnt[j]; c = n[j] * ((1 - rho[j]) if stage == 0 else rho[j]); d = e / Q - s0[j]; out[i] -= c; hours += c * d; o24 += c * (d > 24); o48 += c * (d > 48); R[i, int(np.ceil(e / Q)) - 1] += c      # an end exactly on the hour belongs to the hour before it
            if w >= 0: own[w] -= 1
            else: mob[-1 - w] -= 1
            if stage == 0: heapq.heappush(wait[i], (*prio(j, 1), j, 1))
        while k < len(f) and st[k] <= t:                                                # new faults: only customers still served can lose power
            j = f[k]; i = cnt[j]; n[j] *= max(1 - out[i] / N[i], 0); out[i] += n[j]; cum[pool[i]] += n[j]; A[i, min(int(s0[j]), HOURS - 1)] += n[j]; stage = 0 if w1[j] > 0 else 1; heapq.heappush(wait[i], (*prio(j, stage), j, stage)); k += 1
        if t % Q == 0:
            Y[:, hr] = out; jobs[hr] = sum(map(len, wait)) + len(run); hitp[hr] = cum
        lit = 8 <= hr % 24 < 20; grow = np.minimum(1 + aid * 100 * hitp[max(hr - AID_LAG, 0)] / NP, AID_MAX) * (1.0 if lit else NIGHT) * (m if t >= since * Q else 1.0) * (1.0 if able is None else able[min(hr, HOURS - 1)]); C = crews * grow; loc = np.round(local * C[pool] * N / NP[pool]).astype(int); tot = np.bincount(g, np.round(C), POOLS).astype(int) - np.bincount(g[pool], loc, POOLS).astype(int)
        for i in range(I):
            while wait[i] and own[i] < loc[i]:
                *_, j, stage = heapq.heappop(wait[i]); heapq.heappush(run, (t + max((w1[j] if stage == 0 else w2[j]) * Q, 1), j, stage, i)); own[i] += 1
                if stage == 0 or w1[j] == 0: wt.append(t / Q - s0[j])
        for q in range(POOLS):
            free = tot[q] - mob[q]
            if free <= 0: continue
            heads = [(wait[i][0], i) for i in range(I) if g[pool[i]] == q and wait[i]]; heapq.heapify(heads)
            while free > 0 and heads:
                _, i = heads[0]; *_, j, stage = heapq.heappop(wait[i]); heapq.heappush(run, (t + max((w1[j] if stage == 0 else w2[j]) * Q, 1), j, stage, -1 - q)); mob[q] += 1; free -= 1
                if stage == 0 or w1[j] == 0: wt.append(t / Q - s0[j])
                heapq.heapreplace(heads, (wait[i][0], i)) if wait[i] else heapq.heappop(heads)
    for j, stage in [v[-2:] for w in wait for v in w] + [(j, stage) for _, j, stage, _ in run]:      # still out at the end: counted to the end of the window
        c = n[j] * (1.0 if stage == 0 else rho[j]); d = HOURS - s0[j]; hours += c * d; o24 += c * (d > 24); o48 += c * (d > 48)
    return dict(out=Y, hit=A, back=R, hours=hours, over24=o24, over48=o48, jobs=jobs, wait=float(np.mean(wt)) if wt else 0.0)


def crews(N, pool, c=CREWS):
    return np.maximum(np.round(np.bincount(pool, N) / 5000 * c), 2)


def slowdown(c, n_storms, order="switch first", local=LOCAL, aid=AID, seed=7):
    """The reading of dm_stage.py law on simulated storms: pace of a county's recovery (peak of at least 5% out, 3 h steps until 10% of the peak)
    on the outage of the other counties of its pool and on its own peak, county effects, by the neighbours' outage."""
    F = dict(np.load(BANK)); rng = np.random.default_rng(seed); N, pool = region(rng); C = crews(N, pool, c); W = (pool[:, None] == pool[None]) & ~np.eye(len(N), dtype=bool); W = W * N / (W * N).sum(1, keepdims=True); rows = []
    for q in range(n_storms):
        S = storm(N, pool, F, rng)
        if S["lam"].sum(1).max() < .04: continue
        P = repair(S, N, pool, C, order, local=local, aid=aid)["out"] / N[:, None]; B = W @ P
        for i in np.flatnonzero(P.max(1) >= .05):
            k = int(P[i].argmax()); thr = max(.005, .1 * P[i, k]); t = k; fall = n = 0; nb = 0.0
            while t + 3 <= HOURS and P[i, t] >= thr:
                fall -= np.log(P[i, t + 3] + .002) - np.log(P[i, t] + .002); nb = max(nb, B[i, t]); n += 1; t += 3
            if n and fall > 0 and nb > 0: rows.append((q, i, np.log(fall / (3 * n)), np.log(100 * nb), np.log(P[i, k])))
    Z = np.array(rows); out = {}
    for nm, lo, hi in (("0.1-1%", .1, 1), ("1-3%", 1, 3), ("3-10%", 3, 10), ("above 10%", 10, 1e3)):
        z = Z[(np.exp(Z[:, 3]) >= lo) & (np.exp(Z[:, 3]) < hi)]
        if len(z) < 60: out[nm] = None; continue
        D = pd.DataFrame(z, columns=["q", "i", "y", "nb", "own"]); D = D[D.groupby("i").i.transform("size") > 1]; V = D[["y", "nb", "own"]] - D.groupby("i")[["y", "nb", "own"]].transform("mean"); X = V[["nb", "own"]].to_numpy(); b = np.linalg.lstsq(X, V.y.to_numpy(), rcond=None)[0]; out[nm] = dict(neighbours=float(b[0]), own=float(b[1]), both=float(b.sum()), episodes=len(D), half_life=float(np.log(2) / np.exp(np.median(D.y))))
    return out


def main(a):
    if a[0] == "bank":
        bank(); return
    if a[0] == "calibrate":
        c, n, order, local, aid = float(a[1]), int(a[2]), a[3], float(a[4]), float(a[5]); r = slowdown(c, n, order, local, aid); print(f"crews x {c}, {order}, local {local}, outside help {aid}: " + " | ".join(f"neighbours {k}: " + (f"both {v['both']:+.2f} (neighbours {v['neighbours']:+.2f}, own {v['own']:+.2f}), half-life {v['half_life']:.1f} h, n {v['episodes']}" if v else "too few") for k, v in r.items()), flush=True); return
    import time
    F = dict(np.load(BANK)); rng = np.random.default_rng(1); N, pool = region(rng); C = crews(N, pool); print("customers per pool", np.bincount(pool, N).astype(int).tolist(), "crews", C.astype(int).tolist())
    t0 = time.time(); Z = []
    for _ in range(20):
        S = storm(N, pool, F, rng); r = repair(S, N, pool, C); Z.append((len(S["start"]), r["hit"].sum() / N.sum(), r["hours"] / max(r["hit"].sum(), 1), r["wait"], np.abs(np.diff(r["out"], axis=1) - (r["hit"] - r["back"])).max()))
    Z = np.array(Z); print(f"20 storms in {time.time() - t0:.1f} s; faults {Z[:, 0].min():.0f}-{Z[:, 0].max():.0f}; customers hit {Z[:, 1].min():.2%}-{Z[:, 1].max():.1%}; hours out per customer {Z[:, 2].min():.1f}-{Z[:, 2].max():.1f}; mean wait for the first crew {Z[:, 3].min():.1f}-{Z[:, 3].max():.1f} h; stock identity {Z[:, 4].max():.1e}")


if __name__ == "__main__":
    main(sys.argv[1:])
