"""Waiting or repairing? (notes/WAIT_OR_REPAIR_SCOPE_20261222_ZH.md, registered before any record was seen.)

Per-dispatch records of a public regulator: when a fault became known, minutes until a crew was sent (wait), minutes on
the road, minutes of repair, and the utility. Readings:
  P1 aftermath: a fault that becomes known after the storm, when new faults are back to normal but the backlog is not:
     does it wait longer (wait), is it harder to fix (repair)?
  P2 border: at a given backlog of its own utility, does the backlog of the neighbouring utility in the same weather matter?

  python br_wait.py worlds [reps] [kinds]   the same readings in simulated worlds with a known mechanism (size and power)
  python br_wait.py real <year tag> [out]   the readings on the records loaded by br_load.py
"""
from __future__ import annotations

import heapq
import json
import unicodedata
import sys

import numpy as np

from probe import RES

LOG2, LOG125 = np.log(2.0), np.log(1.25)
C0 = 5.0                                  # minutes added before taking logs


# ------------------------------------------------------------------ simulated worlds
def world(kind: str, seed: int, pairs: int = 8, days: int = 365, busy: float = .28):
    """pairs of neighbouring utilities under the same weather; ordinary faults all year, 10 storms per pair and year.
    kind  queue     each utility has its own crews, a fault waits for a free one (mild: 2.5 times as many crews)
          pooled    the two utilities of a pair share one crew pool
          severity  no shortage of crews; storm faults, and faults in the three days after a storm, take longer to repair
          standdown no shortage; crews are not sent while the wind is high
          access    no shortage of crews; blocked roads delay the dispatch of every fault in the region for days, by the region's damage"""
    if kind == "mild":
        kind, busy = "queue", .11
    rng = np.random.default_rng(seed); out = []
    for a in range(pairs):
        T = days * 24.0; storms = np.sort(rng.uniform(100, T - 300, 10)); size = np.exp(rng.normal(1.6, .9, 10)); dur = rng.uniform(8, 30, 10)
        jobs = []
        for g in (2 * a, 2 * a + 1):
            lam = np.exp(rng.normal(np.log(3.0), .4)); tg = np.arange(int(T)); share = np.exp(rng.normal(0, .6, 10))
            base = lam * (1 + .5 * np.sin(2 * np.pi * (tg % 24 - 9) / 24)); extra = np.zeros(int(T))
            for s, z, d, h in zip(storms, size, dur, share):
                on = (tg >= s) & (tg < s + d); extra[on] += lam * z * h
            n = rng.poisson(base); m = rng.poisson(extra)
            t = np.concatenate([np.repeat(tg, n), np.repeat(tg, m)]) + rng.random(n.sum() + m.sum()); storm = np.repeat([0, 1], [n.sum(), m.sum()])
            jobs.append(np.c_[t, np.full(len(t), g), storm, np.full(len(t), lam)])
        J = np.concatenate(jobs); J = J[np.argsort(J[:, 0])]; t, g, storm = J[:, 0], J[:, 1].astype(int), J[:, 2]
        travel = np.exp(rng.normal(np.log(25), .6, len(t))); fix = np.exp(rng.normal(np.log(60), .8, len(t)))
        reg = np.zeros(int(T) + 1)                                 # regional damage still present (decays over about two days)
        cnt = np.bincount(t.astype(int), weights=storm, minlength=int(T) + 1); lam2 = J[:, 3].mean() * 2
        for k in range(1, len(reg)):
            reg[k] = reg[k - 1] * np.exp(-1 / 48) + cnt[k - 1] / lam2
        wind = np.zeros(int(T) + 1, bool)
        for s, d in zip(storms, dur):
            wind[int(s):int(s + d)] = True
        first = np.exp(rng.normal(np.log(12), .6, len(t)))          # ordinary dispatch delay
        rk = reg[t.astype(int)]
        if kind == "severity":
            fix = fix * (1 + .25 * rk) ** .8
        if kind in ("severity", "standdown", "access"):
            wait = first.copy()
            if kind == "access":
                wait = first * (1 + .6 * rk)
            if kind == "standdown":
                nxt = np.zeros(int(T) + 1); k = int(T)
                last = np.inf
                for k in range(int(T), -1, -1):
                    last = k if not wind[k] else last; nxt[k] = last
                hold = np.maximum(nxt[t.astype(int)] - t, 0) * 60; wait = np.maximum(first, np.where(wind[t.astype(int)], hold, 0) + first)
        else:
            wait = np.empty(len(t)); pool = np.zeros(len(t), int) if kind == "pooled" else g - 2 * a
            for q in np.unique(pool):
                ii = np.where(pool == q)[0]; work = (travel + fix)[ii] / 60
                C = max(int(np.ceil(work.sum() / T / busy)), 3); free = [0.0] * C; heapq.heapify(free)      # crews are busy this share of the year
                for i, w in zip(ii, work):
                    s = max(heapq.heappop(free), t[i] + first[i] / 60); wait[i] = (s - t[i]) * 60; heapq.heappush(free, s + w)
        out.append(dict(t=t, g=g, wait=wait, travel=travel, repair=fix, pair=np.full(len(t), a)))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


# ------------------------------------------------------------------ readings
def states(d):
    """Backlog and new faults of each utility every hour, relative to its usual level (median of the same clock hour and month)."""
    g, t = d["g"], d["t"]; G = int(g.max()) + 1; T = int(np.ceil(t.max())) + 1; end = t + (d["wait"] + d["travel"] + d["repair"]) / 60
    st = np.zeros((G, T + 1)); np.add.at(st, (g, np.minimum(np.ceil(t).astype(int), T)), 1.0); np.add.at(st, (g, np.minimum(np.ceil(end).astype(int), T)), -1.0)
    B = np.cumsum(st, 1)[:, :T]                                        # open at the start of the hour
    N = np.zeros((G, T)); np.add.at(N, (g, t.astype(int)), 1.0); cs = np.c_[np.zeros(G), np.cumsum(N, 1)]
    A = (cs[:, np.maximum(np.arange(T), 0)] - cs[:, np.maximum(np.arange(T) - 3, 0)])        # known in the three hours before
    hr, mo = np.arange(T) % 24, np.minimum(np.arange(T) // 730, 11); cell = mo * 24 + hr
    b, a = np.zeros_like(B), np.zeros_like(A)
    for c in np.unique(cell):
        k = cell == c; b[:, k] = np.log((1 + B[:, k]) / (1 + np.median(B[:, k], 1, keepdims=True))); a[:, k] = np.log((1 + A[:, k]) / (1 + np.median(A[:, k], 1, keepdims=True)))
    return b, a


def windows(b, a):
    """aftermath: backlog at least twice the usual, new faults at most 1.25 times the usual, a storm (new faults at least
    three times the usual) in the ten days before; normal: both within 1.25 times the usual. cluster = the overload period."""
    G, T = b.shape; storm = a >= np.log(3); rec = np.zeros_like(storm); per = np.zeros((G, T), int)
    for g in range(G):
        last, pid, prev = -10 ** 9, 0, -10 ** 9
        for k in range(T):
            last = k if storm[g, k] else last; rec[g, k] = k - last <= 240
            if b[g, k] >= LOG2:
                pid += k - prev > 24; prev = k
            per[g, k] = pid
    return (b >= LOG2) & (a <= LOG125) & rec, (np.abs(b) <= LOG125) & (np.abs(a) <= LOG125), per


def demean(X, *keys):
    X = X.astype(float).copy()
    ks = [np.unique(k, return_inverse=True)[1] for k in keys]
    for _ in range(30):
        for k in ks:
            n = np.bincount(k); X -= np.stack([np.bincount(k, X[:, j]) / n for j in range(X.shape[1])], 1)[k]
    return X


def ols(y, X, cl):
    """Coefficients and cluster-robust standard errors (demeaned inputs), effective number of clusters."""
    XtX = np.linalg.inv(X.T @ X); be = XtX @ X.T @ y; e = y - X @ be; _, c = np.unique(cl, return_inverse=True)
    S = np.stack([np.bincount(c, X[:, j] * e) for j in range(X.shape[1])], 1); V = XtX @ (S.T @ S) @ XtX * len(S) / (len(S) - 1)
    h = np.bincount(c, X[:, 0] ** 2); return be, np.sqrt(np.diag(V)), float(h.sum() ** 2 / (h ** 2).sum())


def readings(d, which="P1 P2") -> dict:
    b, a = states(d); after, normal, per = windows(b, a); g, k = d["g"], d["t"].astype(int); hr = k % 24
    yw, yr = np.log(C0 + d["wait"]), np.log(C0 + d["repair"]); out = {}
    if "P1" in which:
        aftermath(out, g, k, hr, yw, yr, after, normal, per)
    if "P2" in which:
        border(out, d, g, k, hr, yw, b)
    return out


def aftermath(out, g, k, hr, yw, yr, after, normal, per):
    s = after[g, k] | normal[g, k]; x = after[g, k][s].astype(float); cl = g[s] * 100000 + np.where(after[g, k][s], per[g, k][s], 50000 + k[s] // 168)
    D = demean(np.c_[yw[s], yr[s], x], g[s], hr[s])
    for nm, j in (("wait", 0), ("repair", 1)):
        be, se, ne = ols(D[:, j], D[:, 2:], cl); out[f"P1_{nm}"] = [float(be[0]), float(se[0])]
    out["P1_n"] = [int(x.sum()), int((1 - x).sum())]; out["P1_eff"] = ne


def border(out, d, g, k, hr, yw, b):
    o = g ^ 1; bo, bn = b[g, k], b[o, k]; s = (bo >= LOG2) | (bn >= LOG2)                 # hours in which at least one of the two is overloaded
    cl = d["pair"][s] * 100000 + k[s] // 168
    D = demean(np.c_[yw[s], bo[s], bn[s]], g[s], hr[s]); be, se, ne = ols(D[:, 0], D[:, 1:], cl)
    out["P2_own"], out["P2_other"], out["P2_eff"] = [float(be[0]), float(se[0])], [float(be[1]), float(se[1])], ne


def verdict(r) -> dict:
    w, f, ow, ot = r["P1_wait"], r["P1_repair"], r["P2_own"], r["P2_other"]
    return {"P1": bool(w[0] - 1.96 * w[1] > LOG125 and abs(f[0]) + 1.645 * f[1] < np.log(1.2)),
            "P2": bool(ow[0] - 1.96 * ow[1] > 0 and ot[0] + 1.96 * ot[1] < ow[0] / 3)}


KINDS = ("queue", "mild", "pooled", "severity", "standdown", "access")


def worlds(reps: str = "6", *kinds) -> None:
    f = RES / "br_wait_worlds.json"; res = {}
    for kind in kinds or KINDS:
        rr = [readings(world(kind, 100 + i)) for i in range(int(reps))]; vv = [verdict(r) for r in rr]
        res[kind] = {k: np.round(np.mean([r[k][0] for r in rr]), 3).tolist() for k in ("P1_wait", "P1_repair", "P2_own", "P2_other")}
        res[kind] |= {k + "_pass": float(np.mean([v[k] for v in vv])) for k in ("P1", "P2")} | {"both": float(np.mean([v["P1"] and v["P2"] for v in vv])),
                     "n_aftermath": float(np.mean([r["P1_n"][0] for r in rr])), "eff": [round(float(np.mean([r[k] for r in rr])), 1) for k in ("P1_eff", "P2_eff")]}
        print(kind, res[kind], flush=True)
    old = json.loads(f.read_text())["worlds"] if f.exists() else {}
    f.write_text(json.dumps(dict(reps=int(reps), worlds=old | res), indent=1) + "\n")


# ------------------------------------------------------------------ the records
PAIRS = (("ELETROPAULO", "COMPANHIA PIRATININGA"), ("ELETROPAULO", "EDP SÃO PAULO"), ("ELETROPAULO", "ELEKTRO"), ("COMPANHIA PAULISTA", "ELEKTRO"), ("COMPANHIA PAULISTA", "ENERGISA SUL-SUDESTE"),
         ("COMPANHIA ESTADUAL DE DISTRIBUIÇÃO DE ENERGIA", "RGE SUL"), ("LIGHT", "AMPLA"), ("COPEL", "CELESC"), ("COMPANHIA ENERGÉTICA DE PERNAMBUCO", "ENERGISA PARAÍBA"), ("COMPANHIA ENERGÉTICA DE PERNAMBUCO", "EQUATORIAL ALAGOAS"),
         ("COMPANHIA DE ELETRICIDADE DO ESTADO DA BAHIA", "ENERGISA SERGIPE"), ("EDP ESPÍRITO SANTO", "AMPLA"))          # fixed in the note


def real(tag: str, out: str = "") -> dict:
    """P1 over all utilities with at least 5,000 repairs, P2 over the listed pairs. Missing or negative times are dropped, the top 0.1% capped."""
    from probe import ROOT
    base = ROOT / "data/interim/aneel" / tag; I = json.loads((base / "info.json").read_text()); D = {}
    for i, a in enumerate(I["agents"][:-1] if I.get("stops_in_the_middle") else I["agents"]):          # the last utility of a cut file is incomplete
        Z = np.load(base / f"{i:03d}.npz"); q = {k: Z[z].astype(float) for k, z in (("t", "start"), ("wait", "prep"), ("travel", "travel"), ("repair", "work"))}; q["t"] /= 60; m = (q["wait"] >= 0) & (q["travel"] >= 0) & (q["repair"] >= 0) & (q["t"] >= 0) & (q["t"] < 8784)
        if m.sum() >= 5000 and (q["t"][m].max() >= 354 * 24 or not I.get("stops_in_the_middle")): D[a] = {k: v[m] if k == "t" else np.minimum(v[m], np.quantile(v[m], .999)) for k, v in q.items()}
    def stack(L): return {k: np.concatenate([D[a][k] for a in L]) for k in ("t", "wait", "travel", "repair")} | {"g": np.repeat(np.arange(len(L)), [len(D[a]["t"]) for a in L])}
    names = list(D); d = stack(names); d["pair"] = d["g"]; r = readings(d, "P1"); r["utilities"] = len(names); plain = lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().upper(); find = lambda n: [a for a in names if plain(a).startswith(plain(n))]; L, pr = [], []
    for x, y in PAIRS:
        u, v = find(x), find(y)
        if len(u) == 1 == len(v): L += [u[0], v[0]]; pr.append(f"{x} / {y}")
        else: print("pair not found", x, y, len(u), len(v))
    d = stack(L); d["pair"] = d["g"] // 2; r |= readings(d, "P2"); r["pairs"] = pr; r["verdict"] = verdict(r); f = lambda v: "%+.3f (%.3f)" % tuple(v)
    print(tag, len(names), "utilities;", "P1 wait", f(r["P1_wait"]), "repair", f(r["P1_repair"]), r["P1_n"], "| P2 own", f(r["P2_own"]), "other", f(r["P2_other"]), len(pr), "pairs |", r["verdict"])
    if out: (RES / out).write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    return r


if __name__ == "__main__":
    {"worlds": worlds, "real": real}[sys.argv[1]](*sys.argv[2:])
