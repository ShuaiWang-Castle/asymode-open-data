"""Why does the waiting line read low? (exploratory, notes/WAITING_LINE_SCOPE_20261223_ZH.md, addition 6)

The line's error in the 20 worlds has two parts: the identity (crews x m = the storm divided by m), and the fit of a straight line. For whole crews and
whole faults the identity is one-sided: m x C crews on a storm can do whatever C crews do on each of its m parts, and more. This script measures it.

Every storm is cut into parts at random and the parts are repaired by today's crews, so that every fault is used equally often:
    m = 2     two halves, the hours added;   m = 1.5   three runs that each leave out a third, hours x 1/2;   m = 1.25   five runs that each leave out a fifth, x 1/4
The sum is the season's hours read off storm size without any fitted line; the runs with m times the crews are the stored ones of line_worlds.py.

usage: python line_error.py split <first> <last> | scale <times> <storms> | read | read_scale
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import jobsim as J
from line_worlds import FUTURE, OUT, PAST, draw
from probe import RES
from whatif import H0, T

PARTS = {1.25: 5, 1.5: 3, 2.0: 2}
FAULT = ("county", "start", "n", "rho", "w1", "w2", "draw", "key")


def parts(s, N, pool, C, hours, rng, **kw):
    """Customer-hours of the storm divided by m under today's crews, times m, for each m; a balanced random cut."""
    out = []
    for m, k in PARTS.items():
        g = rng.permutation(np.arange(len(s["start"])) % k); one = lambda keep: hours(J.repair({q: (v[keep] if q in FAULT else v) for q, v in s.items()}, N, pool, C, **kw))  # noqa: E731
        out.append(sum(one(g == q if k == 2 else g != q) for q in range(k)) * (1.0 if k == 2 else 1 / (k - 1)))
    return out


def split(a, b):
    for seed in range(int(a), int(b) + 1):
        w = draw(seed); Z = np.load(OUT / f"line_{seed}.npz"); F = dict(np.load(J.BANK)); rng = np.random.default_rng([20261602, seed]); N, pool = J.region(rng); C = J.crews(N, pool, w["c"]); J.NIGHT = w["night"]; NP = np.bincount(pool, N); kw = dict(order=w["order"], local=w["local"], aid=w["aid"]); P = lambda o: np.stack([o[pool == q].sum(0) / NP[q] for q in range(J.POOLS)]); k = n = 0; R = []; t0 = time.time()  # noqa: E731, B023
        hours = lambda r: float((P(r["out"])[:, H0 + 1:H0 + T + 1].sum(1) * NP).sum())  # noqa: E731, B023
        while n < PAST + FUTURE:
            s = J.storm(N, pool, F, np.random.default_rng([20261603, seed, k])); k += 1; r = J.repair(s, N, pool, C, **kw)
            if (P(r["out"])[:, :H0 + 1].max(1) * NP).sum() / NP.sum() < .003: continue
            n += 1
            if n <= PAST: continue
            i = n - PAST - 1; st = (Z["plans"][i, :4] * NP).sum(1); assert abs(st[0] - hours(r)) < 1e-6 * st[0]                                    # the stored storm, run again
            R.append([*st, *parts(s, N, pool, C, hours, np.random.default_rng([20261610, seed, i]), **kw)])
        np.save(OUT / f"split_{seed}.npy", np.array(R)); print(seed, w["order"], f"{time.time() - t0:.0f} s", flush=True)


def scale(K, n):
    """The base region with K times the customers, faults and crews; no outside help; crews x 2 for the whole storm against two halves repaired apart."""
    K, n = int(K), int(n); F = dict(np.load(J.BANK)); N, pool = J.region(np.random.default_rng(20261222)); N = N * K; C = J.crews(N, pool); R = []; t0 = time.time(); kw = dict(aid=0.0, since=0)
    for i in range(n):
        s = J.storm(N, pool, F, np.random.default_rng([6, K, i])); g = np.random.default_rng([7, K, i]).permutation(np.arange(len(s["start"])) % 2); hv = [J.repair({q: (v[g == j] if q in FAULT else v) for q, v in s.items()}, N, pool, C, **kw)["hours"] for j in (0, 1)]; R.append([J.repair(s, N, pool, C, **kw)["hours"], J.repair(s, N, pool, C, m=2.0, **kw)["hours"], sum(hv)])
    np.save(OUT / f"scale_{K}.npy", np.array(R)); print(K, n, f"crews per pool {C.mean():.0f}, {time.time() - t0:.0f} s", flush=True)


def read_scale():
    out = {}; f = lambda v: 100 * (1 - v[1:] / v[0])  # noqa: E731
    for K in (1, 4, 16):
        R = np.load(OUT / f"scale_{K}.npy"); rs = np.random.default_rng(1); bs = np.array([np.diff(f(R[rs.integers(0, len(R), len(R))].sum(0)))[0] for _ in range(4000)]); t, d = f(R.sum(0)); out[K] = dict(storms=len(R), true=float(t), read_from_storm_size=float(d), difference=[float(d - t), *np.quantile(bs, [.025, .975]).tolist()]); print(K, out[K])
    (RES / "line_error_scale.json").write_text(json.dumps(out, indent=1) + "\n")


def read():
    W = json.loads((RES / "line_worlds.json").read_text())["worlds"]; seeds = [k for k in W if k.isdigit()]; Z = {k: np.load(OUT / f"split_{k}.npy").sum(0) for k in seeds}; tr = np.array([100 * (1 - Z[k][1:4] / Z[k][0]) for k in seeds]); idn = np.array([100 * (1 - Z[k][4:7] / Z[k][0]) for k in seeds]); ln = np.array([W[k]["forecast"]["line"][:3] for k in seeds]); assert np.abs(tr - np.array([W[k]["forecast"]["true"][:3] for k in seeds])).max() < 1e-6
    rng = np.random.default_rng(1); I = rng.integers(0, len(seeds), (10000, len(seeds))); c = lambda v: [float(v.mean()), *np.quantile(v[I].mean(1), [.025, .975]).tolist()]; from scipy.stats import spearmanr  # noqa: E741, E731
    a, b = (idn - tr), (ln - idn); aid = np.array([W[k]["world"]["aid"] for k in seeds]); out = dict(line_minus_truth=c((ln - tr).mean(1)), identity_minus_truth=c(a.mean(1)), line_minus_identity=c(b.mean(1)), by_level={str(m): dict(identity_minus_truth=c(a[:, i]), line_minus_identity=c(b[:, i])) for i, m in enumerate(PARTS)}, identity_reads_low_in_worlds=int((a.mean(1) < 0).sum()), line_reads_low_in_worlds=int(((ln - tr).mean(1) < 0).sum()), mean_absolute_error=dict(identity=c(np.abs(a).mean(1)), line=c(np.abs(ln - tr).mean(1))), rank_correlation_with_outside_help=dict(identity=float(spearmanr(aid, a.mean(1))[0]), fit=float(spearmanr(aid, b.mean(1))[0])), worlds={k: dict(true=tr[i].round(2).tolist(), identity=idn[i].round(2).tolist(), line=ln[i].round(2).tolist()) for i, k in enumerate(seeds)})
    (RES / "line_error.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps({k: v for k, v in out.items() if k != "worlds"}, indent=1)); print("\n".join(f"{k:>3} {W[k]['world']['order']:14s} true {tr[i].round(1)} identity {idn[i].round(1)} line {ln[i].round(1)}" for i, k in enumerate(seeds)))


if __name__ == "__main__":
    {"split": split, "scale": scale, "read": read, "read_scale": read_scale}[sys.argv[1]](*sys.argv[2:])
