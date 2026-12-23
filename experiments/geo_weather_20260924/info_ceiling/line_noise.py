"""The waiting line when the size of the next storm is only a forecast (exploratory, after the registered reading; the worlds of line_worlds.py).

At hour 12 about half of the damage is still to come. That half is off by a random factor (log-sd as given, mean one), one factor per storm or per crew
pool. Two ways to read the two constants: past storms at the size forecast at the time, or past storms at their actual size.

Also: how the error falls with the number of past storms (random subsets of the 120).

usage: python line_noise.py <first seed> <last seed>
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from line_worlds import BUDGET, H0, OUT, PAST, PLANS, T, line, predict
from probe import RES

CASES = [("size known", "storm", 0.0), ("one factor per storm, 0.3", "storm", .3), ("one factor per storm, 0.6", "storm", .6), ("one factor per storm, 1.0", "storm", 1.0), ("one factor per pool, 0.6", "pool", .6)]


def sizes(Z, sd, rng, how):
    N, pool, NP = Z["N"], Z["pool"], Z["NP"]; e = np.exp(Z["X"].astype(float)); per = lambda v: np.stack([v[:, pool == q].sum(1) / NP[q] for q in range(4)], 1); seen = per(np.maximum(Z["Y"][..., :H0 + 1].max(-1) * N, e[..., :H0].sum(-1) * N)); more = per(e[..., H0:H0 + T].sum(-1) * N); return seen + more * np.exp(rng.normal(0, sd, (len(seen), 1 if how == "storm" else 4)) - sd ** 2 / 2), float(more.sum() / (more + seen).sum())  # noqa: E731


def world(s):
    Z = dict(np.load(OUT / f"line_{s}.npz")); NP = Z["NP"]; W = np.array([(Z["plans"][:, i] * NP).sum() for i in range(len(PLANS))]); true = 100 * (1 - W[1:4] / W[0]); B = W[BUDGET]; best = B.min(1); past, share = sizes(Z, 0.0, np.random.default_rng(0), "storm"); out = {}; wt = np.broadcast_to(NP, (PAST, 4)).ravel()
    for nm, how, sd in CASES:
        for tag in ("forecast", "actual"):
            r = []
            for k in range(8 if sd else 1):
                S = sizes(Z, sd, np.random.default_rng([s, k]), how)[0]; P = S[:PAST] if tag == "forecast" else past[:PAST]; tau, kap = line(P.ravel(), Z["past"].ravel(), wt); V = np.array([(predict(tau, kap, S[PAST:], m, h) * NP).sum() for m, h in PLANS[:4]]); L = np.array([(predict(tau, kap, P, m, h) * NP).sum() for m, h in PLANS]); d = 100 * (1 - V[1:] / V[0]) - true; c = L[BUDGET].argmin(1); r.append((np.abs(d).mean(), d.mean(), 100 * ((B[np.arange(4), c] - best) / (W[0] - best)).mean()))
            out[f"{nm} | {tag}"] = np.mean(r, 0).tolist()
    return share, out


def count(s):
    """Per number of past storms: mean error of the crew value, spread between subsets, 90th percentile of the error."""
    Z = dict(np.load(OUT / f"line_{s}.npz")); NP = Z["NP"]; W = np.array([(Z["plans"][:, i] * NP).sum() for i in range(4)]); true = 100 * (1 - W[1:] / W[0]); g = np.random.default_rng(s); out = []
    for n in (10, 20, 40, 80, 120):
        e = []
        for _ in range(25 if n < 120 else 1): q = g.choice(PAST, n, replace=False); t, k = line(Z["size"][q].ravel(), Z["past"][q].ravel(), np.broadcast_to(NP, (n, 4)).ravel()); V = np.array([(predict(t, k, Z["size_future"], m, h) * NP).sum() for m, h in PLANS[:4]]); e.append(100 * (1 - V[1:] / V[0]) - true)
        e = np.array(e); out.append((np.abs(e).mean(), e.std(0).mean(), np.quantile(np.abs(e).mean(1), .9)))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: R = list(ex.map(world, range(int(sys.argv[1]), int(sys.argv[2]) + 1)))
    with ProcessPoolExecutor(3) as ex: Q = np.mean(list(ex.map(count, range(int(sys.argv[1]), int(sys.argv[2]) + 1))), 0).round(2)
    S = dict(past_storms={str(n): dict(zip(("mean_error", "spread", "p90"), q.tolist())) for n, q in zip((10, 20, 40, 80, 120), Q)}, worlds=len(R), share_still_to_come=float(np.mean([a for a, _ in R])), cases={k: dict(zip(("season_error", "signed_error", "budget_missed"), np.mean([o[k] for _, o in R], 0).round(2).tolist())) for k in R[0][1]}); (RES / "line_noise.json").write_text(json.dumps(S, indent=1) + "\n"); print(f"{len(R)} worlds; {S['share_still_to_come']:.0%} of the damage still to come at hour 12")
    for nm, *_ in CASES: print(f"{nm:28s}" + " | ".join(f"past storms at {t} size: season error {S['cases'][f'{nm} | {t}']['season_error']:4.1f} (signed {S['cases'][f'{nm} | {t}']['signed_error']:+5.1f}), budget missed {S['cases'][f'{nm} | {t}']['budget_missed']:3.1f}%" for t in ("forecast", "actual")))
    print("past storms: mean error (90th percentile) " + " | ".join(f"{k}: {v['mean_error']:.1f} ({v['p90']:.1f})" for k, v in S["past_storms"].items()))
