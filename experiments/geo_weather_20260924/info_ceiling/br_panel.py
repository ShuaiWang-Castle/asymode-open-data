"""Crew pools and their days and hours, from the dispatch records (info_ceiling/br_load.py).

    python -I br_panel.py <year tag>      e.g. occ2020; writes data/interim/aneel/<tag>/{day,hour}.npz and pools.json

Repair: the rows of one vehicle that end within two minutes of each other (several calls about one fault), known from its first
call. Crew pool: a group of consumer-unit sets of one utility that share vehicles (average linkage on the overlap of their vehicle
shares, cut at 10% overlap); codes with over 40 times the mean number of repairs are depots and do not count. Operating day: 06:00
to 06:00. Crews of a day: distinct vehicles on the road or at work on emergency repairs during it. Position of a pool: mean of the
coordinates of the municipalities of its repairs."""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[3]; DATA = ROOT / "data/interim/aneel"; LEAST = 4000; SHIFT = 6
DAY = "pool day weekday new left crews hours wait travel work loghours logwait logwork late weather done over jobs_per_crew open".split()
HOUR = "new waiting working crews n logwait logtravel logwork loghours hours closed".split()


def places():
    """IBGE code -> latitude, longitude"""
    with open(ROOT / "data/raw/br_places/municipios.csv", encoding="utf-8") as f: return {int(r["codigo_ibge"]): (float(r["latitude"]), float(r["longitude"])) for r in csv.DictReader(f)}


def easter(y):
    a, b, c = y % 19, y // 100, y % 100; d, e = b // 4, b % 4; f = (b + 8) // 25; g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30; i, k = c // 4, c % 4; l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451; q = h + l - 7 * m + 114; return date(y, q // 31, q % 31 + 1)


def holidays(y):
    """national holidays, Carnival Monday and Tuesday and Corpus Christi, as day of the year (0 = 1 January)"""
    e = easter(y); D = [date(y, 1, 1), e - timedelta(48), e - timedelta(47), e - timedelta(2), date(y, 4, 21), date(y, 5, 1), e + timedelta(60), date(y, 9, 7), date(y, 10, 12), date(y, 11, 2), date(y, 11, 15), date(y, 12, 25)] + ([date(y, 11, 20)] if y >= 2024 else [])
    return sorted({(d - date(y, 1, 1)).days for d in D})


def pools(s, v, cut=0.9):
    S, si = np.unique(s, return_inverse=True); V, vi = np.unique(v, return_inverse=True); N = np.bincount(si * len(V) + vi, minlength=len(S) * len(V)).reshape(len(S), len(V)).astype(np.float32); tot = N.sum(1); ok = N.sum(0) < 40 * N.sum(0).mean(); N = N[:, ok]; k = np.flatnonzero((tot >= 100) & (N.sum(1) > 0)); lab = np.full(len(S), -1)
    if len(k) == 0: return lab[si]
    P = N[k] / N[k].sum(1, keepdims=True); O = np.stack([np.minimum(P[a], P).sum(1) for a in range(len(k))]); O = (O + O.T) / 2; np.fill_diagonal(O, 1)
    lab[k] = fcluster(linkage(squareform(np.clip(1 - O, 0, 1), checks=False), "average"), cut, "distance") - 1 if len(k) > 1 else 0; return lab[si]


def overlap(s, e, v):
    """share of a vehicle's repairs that start over five minutes before its repair before ends"""
    o = np.lexsort((s, v)); same = v[o][1:] == v[o][:-1]; g = s[o][1:] - e[o][:-1]; return float((g[same] < -5).mean()) if same.any() else 1.0


def repairs(R, T):
    """usable rows, merged to repairs: known, left, arrived, ended (minutes), vehicle, set, cause"""
    m = ~R["novehicle"] & (R["cause"] != 7) & (R["prep"] >= 0) & (R["travel"] >= 0) & (R["work"] >= 0) & (R["start"] >= 0) & (R["start"] < T * 60); a, v, s, c, y = R["start"][m], R["vehicle"][m], R["set"][m], R["cause"][m], R["city"][m]; l = a + R["prep"][m]; r = l + R["travel"][m]; e = r + R["work"][m]
    if len(a) == 0: return None
    o = np.lexsort((a, e, v)); a, l, r, e, v, s, c, y = (x[o] for x in (a, l, r, e, v, s, c, y)); new = np.r_[True, (v[1:] != v[:-1]) | (e[1:] - e[:-1] > 2)]; f = np.flatnonzero(new); low = lambda x: np.minimum.reduceat(x, f); return dict(a=low(a), l=low(l), r=low(r), e=np.maximum.reduceat(e, f), v=v[f], s=s[f], c=c[f], y=y[f], rows=int(m.sum()))


def utility(job):
    tag, i, name = job; y = int(tag[3:7]); N = (date(y + 1, 1, 1) - date(y, 1, 1)).days; T = N * 24; t = np.arange(T); hol = np.isin(np.arange(N), holidays(y)); wd = (np.arange(N) + date(y, 1, 1).weekday()) % 7; wd = np.where(hol, 7, wd); Q = repairs(dict(np.load(DATA / tag / f"{i:03d}.npz")), T); days, hours, info = [], [], []
    if Q is None or len(Q["a"]) < LEAST: return days, hours, info
    lab = pools(Q["s"], Q["v"]); pl = places(); C, ci = np.unique(Q["y"], return_inverse=True); xy = np.array([pl.get(int(k), (np.nan, np.nan)) for k in C])
    for p in range(lab.max() + 1):
        z = lab == p; n = int(z.sum())
        if n < LEAST: continue
        a, l, r, e, c = (Q[k][z] for k in "alrec"); v = np.unique(Q["v"][z], return_inverse=True)[1]; ov = overlap(l, e, v); cap = lambda x: np.minimum(x, np.percentile(x, 99.9)); W, D, K, H = cap(l - a), cap(r - l), cap(e - r), cap(e - a); lg = lambda x: np.log(x + 5)
        dy = lambda x: ((x / 60 - SHIFT) // 24).astype(int); d = dy(a); u = (d >= 0) & (d < N); cnt = np.bincount(d[u], minlength=N).astype(float); M = lambda x: np.bincount(d[u], x[u], minlength=N) / np.maximum(cnt, 1); act = np.zeros((v.max() + 1, N), bool); d0, d1 = dy(l), dy(e)
        for w in range(4): k = d0 + w; g = (k <= d1) & (k >= 0) & (k < N); act[v[g], k[g]] = True
        C = act.sum(0).astype(float); edge = (np.arange(N) * 24 + SHIFT) * 60.0; sa, sl, se = np.sort(a), np.sort(l), np.sort(e); left = np.searchsorted(sa, edge) - np.searchsorted(sl, edge); op = np.searchsorted(sa, edge) - np.searchsorted(se, edge); dn = np.bincount(d1[(d1 >= 0) & (d1 < N)], minlength=N).astype(float); hr = (a / 60) % 24; q = len(info)
        days.append(np.stack([np.full(N, q), np.arange(N), wd, cnt, left, C, M(H) / 60, M(W) / 60, M(D) / 60, M(K) / 60, M(lg(H)), M(lg(W)), M(lg(K)), M(((hr >= 18) | (hr < 6)).astype(float)), M(np.isin(c, [1, 2, 3, 9]).astype(float)), dn, M((H > 24 * 60).astype(float)), dn / np.maximum(C, 1), op], 1))
        A = np.zeros((v.max() + 1, T), bool); h0, h1 = np.clip(l // 60, 0, T - 1).astype(int), np.clip(e // 60, 0, T - 1).astype(int)
        for w in range(48): g = h0 + w <= h1; A[v[g], (h0 + w)[g]] = True
        cs = np.concatenate([np.zeros((len(A), 1), np.int32), np.cumsum(A, 1, dtype=np.int32)], 1); nx = (cs[:, np.minimum(t + 12, T)] > cs[:, t]).sum(0); f = lambda x: np.searchsorted(x, t * 60.0, "right"); h = (a // 60).astype(int); cell = lambda x: np.bincount(h, x, minlength=T)[:T]; nn = cell(np.ones(n)); m = lambda x: cell(x) / np.maximum(nn, 1); he = np.clip(e // 60, 0, T).astype(int)
        hours.append(np.stack([nn, f(sa) - f(sl), f(sl) - f(se), nx, nn, m(lg(W)), m(lg(D)), m(lg(K)), m(lg(H)), m(H) / 60, np.bincount(he, minlength=T + 1)[:T]]).astype(np.float32)); g = xy[ci[z]]; info.append(dict(utility=name, index=i, pool=p, lat=float(np.nanmean(g[:, 0])), lon=float(np.nanmean(g[:, 1])), placed=float((~np.isnan(g[:, 0])).mean()), repairs=n, rows=Q["rows"], vehicles=int(v.max() + 1), overlap=ov, biggest=float(np.bincount(v).max() / n), last=int(np.percentile(a, 99.99) // 1440), own=float((np.isin(Q["v"][z], np.unique(Q["v"][z]))).mean())))
    return days, hours, info


def build(tag, workers=3):
    J = json.load(open(DATA / tag / "info.json")); jobs = [(tag, i, a) for i, a in enumerate(J["agents"][:-1] if J.get("stops_in_the_middle") else J["agents"])]
    with ProcessPoolExecutor(workers) as ex: R = list(ex.map(utility, sorted(jobs, key=lambda j: -J["jobs"][j[1]])))
    R.sort(key=lambda r: r[2][0]["index"] if r[2] else 10 ** 6); D, H, I = [], [], []
    for d, h, i in R:
        for x, y, k in zip(d, h, i): x[:, 0] = len(I); D.append(x); H.append(y); I.append(k)
    np.savez(DATA / tag / "day.npz", x=np.concatenate(D), names=np.array(DAY)); np.savez(DATA / tag / "hour.npz", x=np.stack(H), names=np.array(HOUR)); json.dump(I, open(DATA / tag / "pools.json", "w"), ensure_ascii=False, indent=0); print(tag, len(I), "pools of", len({i["utility"] for i in I}), "utilities,", sum(i["repairs"] for i in I), "repairs")


if __name__ == "__main__":
    build(sys.argv[1])
