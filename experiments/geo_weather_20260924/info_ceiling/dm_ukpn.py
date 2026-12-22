"""Data mining for the design (exploratory, development years 2021-04 to 2024-03 only; the locked year is never read here).
UK Power Networks IIS restoration stages, CC BY 4.0. What does a net outage count hide, who waits, and what does repair capacity look like?

usage: python dm_ukpn.py quality | hidden | work | clock | capacity | long
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import COLS, CSV, DEV, GAP, LOAD, dist

RNG = np.random.default_rng(20261221)


def stages():
    d = pd.read_csv(CSV, encoding="utf-8-sig", low_memory=False); d.columns = COLS; d = d[d.yr.isin(DEV)].copy()
    for c in ("s", "e"):
        d[c] = pd.to_datetime(d[c], utc=True).dt.tz_localize(None)
    d["h"] = (d.e - d.s).dt.total_seconds() / 3600; d["first"] = d.reint != "Y"; d["cause"] = d.cause.astype(str).str.lstrip("0"); return d.reset_index(drop=True)


def cells(d, k):
    """County-size cells: k-means on the site coordinates (deterministic), customers' stages follow their site."""
    x = d.dropna(subset=["xy"]).drop_duplicates("xy"); ll = x.xy.str.split(",", expand=True).astype(float).to_numpy(); P = np.column_stack([ll[:, 1] * np.cos(np.radians(51.5)), ll[:, 0]]) * 111.2
    C = P[np.random.default_rng(0).choice(len(P), k, replace=False)]
    for _ in range(100):
        a = ((P[:, None] - C[None]) ** 2).sum(2).argmin(1); C = np.array([P[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return d.xy.map(dict(zip(x.xy, a))).fillna(-1).astype(int).to_numpy()


def flows(d, unit, step, first=True):
    """Hourly (or finer) gross inflow, outflow and stock per unit, in customers. Inflow: first interruptions (+ re-interruptions unless first)."""
    t0 = pd.Timestamp("2021-04-01"); f = pd.Timedelta(hours=1) * step; T = int((pd.Timestamp("2024-04-10") - t0) / f) + 1; u, a = np.unique(unit, return_inverse=True)
    si, ei = ((d.s - t0) / f).to_numpy(), ((d.e - t0) / f).to_numpy(); n = d.n.to_numpy(float); ok = (si >= 0) & (ei < T)
    I, O = np.zeros((len(u), T)), np.zeros((len(u), T)); np.add.at(I, (a[ok], si[ok].astype(int)), n[ok]); np.add.at(O, (a[ok], ei[ok].astype(int)), n[ok])
    R = np.zeros_like(I); q = ok & ~d["first"].to_numpy(); np.add.at(R, (a[q], si[q].astype(int)), n[q]); return u, I, O, R, np.cumsum(I - O, 1)


def load_hours(d):
    """Loaded area-hours as in the registered test: open damage jobs >= 2 x the area's median; episodes join over 24 h."""
    j = d.groupby("inc").agg(s=("s", "min"), e=("e", "max"), n=("n", "sum"), dmg=("dmg", "max"), area=("area", "first"), xy=("xy", "first"), cause=("cause", "first")).reset_index()
    j = j[(j.dmg == 1) & (j.n > 0) & j.xy.notna()].reset_index(drop=True); t0 = pd.Timestamp("2021-04-01"); T = int((pd.Timestamp("2024-04-10") - t0) / pd.Timedelta(hours=1)) + 1
    A = sorted(j.area.unique()); si, ei = ((j.s - t0) / pd.Timedelta(hours=1)).to_numpy(), ((j.e - t0) / pd.Timedelta(hours=1)).to_numpy(); ei = np.minimum(ei, si + 120); a = j.area.map({x: q for q, x in enumerate(A)}).to_numpy()
    N = np.zeros((3, T + 200)); np.add.at(N, (a, np.floor(si).astype(int) + 1), 1); np.add.at(N, (a, np.ceil(ei).astype(int)), -1); N = np.cumsum(N, 1)[:, :T]; med = np.median(N[:, :26304], 1)
    L = N >= LOAD * med[:, None]; ep = np.full((3, T), -1)
    for r in range(3):
        idx = np.flatnonzero(L[r]); ep[r, idx] = np.concatenate([[0], np.cumsum(np.diff(idx) > GAP)])
    return j, A, a, si, ei, N, med, L, ep


def quality(d):
    out = {}
    print("rows", len(d), "| incidents", d.inc.nunique(), "| duplicate (inc, stage)", int(d.duplicated(["inc", "stage"]).sum()))
    print("minute heaping start :00", round((d.s.dt.minute == 0).mean(), 3), "| end :00", round((d.e.dt.minute == 0).mean(), 3), ":30", round((d.e.dt.minute == 30).mean(), 3), "(1/60 = 0.017)")
    g = d.groupby("inc"); s0 = g.s.transform("min"); print("stage starts at the incident start: first interruptions", round((d.s == s0)[d["first"]].mean(), 3), "| re-interruptions", round((d.s == s0)[~d["first"]].mean(), 3))
    i = d.groupby("inc").agg(dmg=("dmg", "max"), n=("n", "sum"), ch=("h", lambda v: float((v * d.loc[v.index, "n"]).sum())))
    print("damage incidents: share of customers", round(i[i.dmg == 1].n.sum() / i.n.sum(), 3), "| of customer-hours", round(i[i.dmg == 1].ch.sum() / i.ch.sum(), 3))
    t = i.sort_values("ch", ascending=False); out["top"] = [round(float(t.ch.head(int(len(t) * q)).sum() / t.ch.sum()), 3) for q in (.01, .05, .1)]; print("customer-hours in the top 1 / 5 / 10% of incidents", out["top"])
    day = (d.n * d.h).groupby(d.s.dt.floor("D")).sum().reindex(pd.date_range("2021-04-01", "2024-03-31"), fill_value=0).sort_values(ascending=False); out["top_days"] = [round(float(day.head(int(np.ceil(len(day) * q))).sum() / day.sum()), 3) for q in (.01, .05, .1)]; print("customer-hours in the top 1 / 5 / 10% of days", out["top_days"])
    for nm, a, b in (("2022-03-27", "2022-03-13", "2022-04-10"), ("2022-10-30", "2022-10-16", "2022-11-13"), ("2023-03-26", "2023-03-12", "2023-04-09"), ("2023-10-29", "2023-10-15", "2023-11-12")):
        m = pd.Timestamp(a) + pd.Timedelta(days=14); q = d[(d.e >= a) & (d.e < b)]
        up = lambda v: np.interp(.10, np.cumsum(np.bincount(v.dt.hour, minlength=24)[4:]) / v.dt.hour.ge(4).sum(), np.arange(4, 24))  # noqa: E731
        print(f"clock change {nm}: hour (as recorded) by which 10% of the day's ends have occurred {up(q.e[q.e < m]):.2f} before / {up(q.e[q.e >= m]):.2f} after")
    return out


def hidden(d):
    """How much of the gross flow does the net count show, by unit size and time step? And in storms (loaded hours)?"""
    j, A, a, si, ei, N, med, L, ep = load_hours(d); d = d[d.area.isin(A)]; out = {}; cell = cells(d, 18); ar = d.area.map({x: q for q, x in enumerate(A)}).to_numpy()
    for nm, unit in (("licence area (3)", ar), ("county-size cell (18)", cell), ("site (~780)", pd.factorize(d.xy.fillna("-"))[0])):
        for step, sn in ((.25, "15 min"), (1, "1 h"), (3, "3 h")):
            u, I, O, R, S = flows(d, unit, step); net = np.diff(np.pad(S, ((0, 0), (1, 0))), axis=1); g = (I + O).sum(); D1 = (I - R).sum()
            own = np.array([np.bincount(ar[unit == q], minlength=3).argmax() for q in u]); k = int(1 / step) if step < 1 else 1; Lh = np.repeat(L[own], k, 1) if step <= 1 else L[own][:, ::int(step)]; T = min(Lh.shape[1], I.shape[1]); Lh = Lh[:, :T].astype(bool)
            v = dict(shown=float(np.abs(net).sum() / g), shown_loaded=float(np.abs(net[:, :T])[Lh].sum() / (I + O)[:, :T][Lh].sum()), hit_seen=float(np.maximum(net, 0).sum() / D1), hit_seen_loaded=float(np.maximum(net[:, :T], 0)[Lh].sum() / (I - R)[:, :T][Lh].sum()), reint_share=float(R.sum() / I.sum()))
            out[f"{nm} | {sn}"] = v; print(f"{nm:22s} {sn:6s} net/gross flow {v['shown']:.2f} (loaded {v['shown_loaded']:.2f}) | customers hit seen as net rises {v['hit_seen']:.2f} (loaded {v['hit_seen_loaded']:.2f}) | re-interruptions {v['reint_share']:.3f} of inflow")
    # county-size cells: episodes of the stock; the same peak and customer-hours, how different are the customers hit?
    u, I, O, R, S = flows(d, cell, 1); rows = []
    for c in range(len(u)):
        if u[c] < 0: continue
        s = S[c]; on = s >= 500; idx = np.flatnonzero(on)
        if not len(idx): continue
        for g in np.split(idx, np.flatnonzero(np.diff(idx) > 6) + 1):
            lo, hi = max(g[0] - 6, 0), min(g[-1] + 7, len(s)); rows.append(dict(cell=int(u[c]), lo=lo, hi=hi, peak=s[lo:hi].max(), ch=s[lo:hi].sum(), hit=(I - R)[c, lo:hi].sum(), again=R[c, lo:hi].sum(), seen=np.maximum(np.diff(np.concatenate([[s[lo - 1] if lo else 0], s[lo:hi]])), 0).sum()))
    E = pd.DataFrame(rows); E = E[E.peak >= 2000].reset_index(drop=True); X = np.column_stack([np.ones(len(E)), np.log(E.peak), np.log(E.ch)]); y = np.log(E.hit); r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; q = np.exp(np.quantile(r, [.1, .9]))
    out["events"] = dict(n=len(E), hit_over_peak=[float(v) for v in np.quantile(E.hit / E.peak, [.1, .5, .9])], residual_ratio_90_10=float(q[1] / q[0]), seen_over_hit=[float(v) for v in np.quantile(E.seen / E.hit, [.1, .5, .9])])
    print("outage events of county-size cells (peak >= 2,000):", len(E), "| customers hit / peak, 10-50-90%:", np.round(np.quantile(E.hit / E.peak, [.1, .5, .9]), 2), "| given peak and customer-hours, 90%/10% ratio of customers hit:", round(q[1] / q[0], 2))
    # closest pair of net curves with the most different customers hit (24-96 h events)
    K = E[(E.hi - E.lo >= 24) & (E.hi - E.lo <= 96)].reset_index(drop=True); curves = np.array([np.interp(np.linspace(0, 1, 48), np.linspace(0, 1, r.hi - r.lo), S[np.flatnonzero(u == r.cell)[0], r.lo:r.hi] / r.peak) for r in K.itertuples()]); best = []
    for i in range(len(K)):
        for k in range(i + 1, len(K)):
            ratio = (K.hit[i] / K.peak[i]) / (K.hit[k] / K.peak[k]); dl = abs(np.log((K.hi[i] - K.lo[i]) / (K.hi[k] - K.lo[k]))); dd = np.sqrt(((curves[i] - curves[k]) ** 2).mean())
            if dd < .12 and dl < .2: best.append((abs(np.log(ratio)), dd, i, k))
    best.sort(reverse=True); print("pairs with near-identical net curves:", len(best)); out["pairs"] = []
    for v, dd, i, k in best[:6]:
        out["pairs"].append(dict(curve_rmse=float(dd), a=K.loc[i].to_dict(), b=K.loc[k].to_dict())); print(f"  curve distance {dd:.3f}: customers hit / peak {K.hit[i] / K.peak[i]:.2f} vs {K.hit[k] / K.peak[k]:.2f} | hours {K.hi[i] - K.lo[i]} vs {K.hi[k] - K.lo[k]} | peaks {K.peak[i]:.0f}, {K.peak[k]:.0f} | mean hours out {K.ch[i] / K.hit[i]:.1f} vs {K.ch[k] / K.hit[k]:.1f}")
    return out


def work(d):
    """Customers against jobs: who is back when, and what share of the crews' work do large faults make up?"""
    j, A, a, si, ei, N, med, L, ep = load_hours(d); D = d[d.inc.isin(set(j.inc))]; dur = ei - si; out = {}; T = L.shape[1]; storm = L[a, np.minimum(np.floor(si).astype(int), T - 1)]; stm = D.inc.map(dict(zip(j.inc, storm))).to_numpy()
    for nm, q, qs in (("normal", ~storm, ~stm), ("loaded", storm, stm)):
        h, n = D.h.to_numpy()[qs], D.n.to_numpy(float)[qs]; v = {f"{b} h": dict(customers=float(n[h <= b].sum() / n.sum()), jobs=float((dur[q] <= b).mean())) for b in (1, 3, 6, 12, 24, 48)}; out[nm] = v
        print(nm, "jobs", int(q.sum()), "| back within 1/3/6/12/24/48 h: customers", [round(x["customers"], 3) for x in v.values()], "| jobs", [round(x["jobs"], 3) for x in v.values()])
    n = j.n.to_numpy(float); cl = np.digitize(n, [2, 21, 201, 2001]); lab = ["1", "2-20", "21-200", "201-2,000", "> 2,000"]; ch = (D.n * D.h).groupby(D.inc).sum().reindex(j.inc).to_numpy()
    print("size of the job (customers): share of jobs, of job-hours, of customers, of customer-hours; median hours normal / loaded")
    for c in range(5):
        q = cl == c; v = dict(jobs=float(q.mean()), job_hours=float(dur[q].sum() / dur.sum()), customers=float(n[q].sum() / n.sum()), customer_hours=float(ch[q].sum() / ch.sum()), median_normal=float(np.median(dur[q & ~storm])), median_loaded=float(np.median(dur[q & storm]))); out[lab[c]] = v
        print(f"  {lab[c]:10s} {v['jobs']:.3f} {v['job_hours']:.3f} {v['customers']:.3f} {v['customer_hours']:.3f} | {v['median_normal']:.1f} / {v['median_loaded']:.1f}")
    last = D.groupby("inc").e.transform("max"); early = (D.e < last - pd.Timedelta(minutes=30)); out["restored_before_repair"] = float(D.n[early].sum() / D.n.sum()); print("customers restored more than 30 min before their job ends (switching):", round(out["restored_before_repair"], 3))
    return out


def clock(d):
    """Do repairs keep human hours, and does damage? Rates by hour of the day, normal and loaded."""
    j, A, a, si, ei, N, med, L, ep = load_hours(d); T = L.shape[1]; hod = np.arange(T) % 24; out = {}; end = np.zeros((3, T)); new = np.zeros((3, T)); np.add.at(end, (a, np.minimum(np.floor(ei).astype(int), T - 1)), 1); np.add.at(new, (a, np.floor(si).astype(int)), 1)
    for nm, M in (("normal", ~L), ("loaded", L)):
        M = M & (np.arange(T) < 26304); r = np.array([end[:, hod == h][M[:, hod == h]].sum() / N[:, hod == h][M[:, hod == h]].sum() for h in range(24)]); u = np.array([new[:, hod == h][M[:, hod == h]].mean() for h in range(24)]); out[nm] = dict(repair=r.tolist(), damage=u.tolist())
        print(nm, "repair per open job by hour 0..23 / mean:", np.round(r / r.mean(), 2).tolist()); print(nm, "new damage by hour 0..23 / mean:   ", np.round(u / u.mean(), 2).tolist())
        print(f"  {nm}: day (08-19) to night (23-05) ratio, repair {r[8:20].mean() / np.r_[r[23:], r[:6]].mean():.2f}, damage {u[8:20].mean() / np.r_[u[23:], u[:6]].mean():.2f}")
    return out


def capacity(d):
    """Throughput against open jobs, by licence area; day hours and night hours; and over the life of an episode."""
    j, A, a, si, ei, N, med, L, ep = load_hours(d); T = L.shape[1]; hod = np.arange(T) % 24; end = np.zeros((3, T)); np.add.at(end, (a, np.minimum(np.floor(ei).astype(int), T - 1)), 1); out = {}; rel = N / med[:, None]; ok = np.arange(T) < 26304
    for nm, H in (("day 08-19", (hod >= 8) & (hod < 20)), ("night 23-05", (hod >= 23) | (hod < 6))):
        print(nm, "| open jobs / median : completions per hour / its value at 0.75-1.25 : speed per job"); b = [.25, .75, 1.25, 1.75, 2.5, 3.5, 5, 8, 20]; base = None; rows = []
        for lo, hi in zip(b[:-1], b[1:]):
            m = (rel >= lo) & (rel < hi) & ok & H; hrs = int(m.sum())
            if hrs < 30: continue
            x, y = (N / med[:, None])[m].mean(), (end / med[:, None])[m].mean(); base = (x, y) if lo == .75 else base; rows.append((x, y, hrs))
        for x, y, hrs in rows: print(f"   {x:5.2f} : {y / base[1]:5.2f} : {y / x / (base[1] / base[0]):4.2f}  ({hrs} area-hours)")
        out[nm] = [dict(open=float(x), throughput=float(y / base[1]), speed=float(y / x / (base[1] / base[0])), hours=h) for x, y, h in rows]
        xs, ys = np.array([r[0] for r in rows if r[0] >= 1]), np.array([r[1] for r in rows if r[0] >= 1]); out[nm + " slope"] = float(np.polyfit(np.log(xs), np.log(ys), 1)[0]); print(f"   log-log slope of throughput on open jobs above the median: {out[nm + ' slope']:.2f} (1 = unlimited crews, 0 = fixed crews)")
    return out


def long(d):
    """Long outages against customers hit, one row per episode and licence area. Slope > 1: the damage is worth more in a big storm."""
    j, A, a, si, ei, N, med, L, ep = load_hours(d); T = L.shape[1]; k = np.floor(si).astype(int); inep = ep[a, k]; D = d[d.inc.isin(set(j.inc))].copy(); m = dict(zip(j.inc, zip(a, inep))); D["r"] = [m[i][0] for i in D.inc]; D["ep"] = [m[i][1] for i in D.inc]; J = j.assign(r=a, ep=inep, dur=ei - si); rows = []
    for (r, e), g in D[D.ep >= 0].groupby(["r", "ep"]):
        q = J[(J.r == r) & (J.ep == e)]; tot = g.groupby("inc").apply(lambda v: 0, include_groups=False); n, h = g.n.to_numpy(float), g.h.to_numpy(); rows.append(dict(r=r, ep=e, hit=n[g["first"]].sum(), ch=(n * h).sum(), jobs=len(q), jh=q.dur.sum(), **{f"c{b}": n[h > b].sum() for b in (6, 12, 24, 48)}, **{f"j{b}": (q.dur > b).sum() for b in (12, 24, 48)}, hours=int((ep[r] == e).sum()), t=int(np.flatnonzero(ep[r] == e)[0])))
    E = pd.DataFrame(rows); E = E[E.jobs >= 20].reset_index(drop=True); E["storm"] = (E.t // 72); out = dict(n=len(E)); print("episode-areas with >= 20 jobs:", len(E), "| storms:", E.storm.nunique()); u = E.storm.unique()
    def slope(y, x, F):
        q = F[y] > 0; X = np.column_stack([np.log(F[x][q])] + [(F.r[q] == r).astype(float) for r in range(3)]); return np.linalg.lstsq(X, np.log(F[y][q]), rcond=None)[0][0]
    for x, ys in (("hit", ("ch", "c6", "c12", "c24", "c48")), ("jobs", ("jh", "j12", "j24", "j48", "ch", "c12", "c24", "c48"))):
        for y in ys:
            b = slope(y, x, E); bs = [slope(y, x, pd.concat([E[E.storm == s] for s in RNG.choice(u, len(u))])) for _ in range(300)]; ci = np.quantile(bs, [.025, .975]); out[f"{y} on {x}"] = [float(b), float(ci[0]), float(ci[1])]; print(f"  log {y:4s} on log {x}: slope {b:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | total {E[y].sum():.0f}")
    q = E.sort_values("jobs", ascending=False); print("largest episodes: jobs, customers hit, customer-hours, customers out > 12 / 24 / 48 h"); print(q[["r", "jobs", "hit", "ch", "c12", "c24", "c48", "hours"]].head(8).round(0).to_string(index=False))
    out["top10_share_c24"] = float(q.c24.head(10).sum() / D[D.h > 24].n.sum()); print("share of all customers out > 24 h that belongs to the ten largest episodes", round(out["top10_share_c24"], 3)); return out


if __name__ == "__main__":
    what = sys.argv[1]; res = globals()[what](stages()); (RES / f"dm_ukpn_{what}.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
