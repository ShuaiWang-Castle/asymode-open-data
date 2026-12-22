"""Data mining for the design (exploratory, UKPN development years only): is the slowdown in the extreme storm a full repair queue, or harder faults?

If crews are fully used, repairs per hour stay level while the backlog shrinks; if the faults are simply harder, each open job keeps the same chance
of being finished and repairs per hour fall with the backlog. Storm-hit equipment, daytime (08-20 h) means by licence area and day.

usage: python dm_tail.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import DEV, WEATHER, prepare


def main():
    j, G, L, ep, med, D, F = prepare(DEV); T = G["T"]; cause = j.cause.to_numpy(str); w = np.isin(cause, list(WEATHER)); mei = j.mei.astype(str); sh = pd.Series(w).groupby(mei.to_numpy()).mean(); nj = mei.value_counts(); hit = mei.isin([k for k in sh.index if sh[k] >= .15 and nj[k] >= 200]).to_numpy()
    names = np.unique(G["area"]); ar = np.searchsorted(names, G["area"])[G["a"]]; s0, e0 = np.floor(G["hs"]).astype(int), np.floor(G["he"]).astype(int); en = np.minimum(np.ceil(G["he"]).astype(int), s0 + 121); ts = G["t0"] + pd.to_timedelta(np.arange(T), unit="h"); out = {}
    N, R, W = np.zeros((3, T + 200)), np.zeros((3, T)), np.zeros((3, T)); m = hit & (en > s0 + 1); np.add.at(N, (ar[m], s0[m] + 1), 1); np.add.at(N, (ar[m], en[m]), -1); N = np.cumsum(N, 1)[:, :T]; g = hit & (e0 < T); np.add.at(R, (ar[g], e0[g]), 1); np.add.at(W, (ar[w & hit], s0[w & hit]), 1); ref = np.maximum(np.median(N, 1), 1)
    hod = np.asarray(ts.hour); day = np.asarray((ts - ts[0].normalize()) // pd.Timedelta(days=1)); lit = (hod >= 8) & (hod < 20); rows = []
    for r in range(3):
        for d in np.unique(day[lit]):
            x = np.flatnonzero((day == d) & lit); rows.append((r, d, len(x), N[r, x].mean(), R[r, x].mean(), W[r, x].mean(), ep[x].max()))
    Q = pd.DataFrame(rows, columns=["area", "day", "hours", "open", "repairs", "weather", "ep"]); Q = Q[Q.hours == 12]; Q["date"] = [str((ts[0].normalize() + pd.Timedelta(days=int(d))).date()) for d in Q.day]
    big = Q[(Q.open > 64)].groupby(["area", "ep"]).day.agg(["min", "max"]).reset_index()
    for _, g in big.iterrows():
        k = Q[(Q.area == g.area) & (Q.day >= g["min"] - 1) & (Q.day <= g["max"] + 5)]; print(f"area {int(g.area) + 1}, daytime 08-20: " + " | ".join(f"{v.date[5:]} open {v.open:.0f}, new weather faults/h {v.weather:.1f}, repairs/h {v.repairs:.1f}" for v in k.itertuples())); out[f"area {int(g.area) + 1}, from {k.date.iloc[0]}"] = k[["date", "open", "weather", "repairs"]].to_dict("records")
    e = [0, 2, 4, 8, 16, 32, 64, 128, 256, 1000]; Q["bin"] = np.digitize(Q.open, e[1:]); q = Q[Q.open >= 1]; t = q.groupby("bin").agg(days=("day", "size"), open=("open", "mean"), repairs=("repairs", "mean")); t["share"] = q.groupby("bin").apply(lambda v: v.repairs.sum() / v.open.sum(), include_groups=False); print("all daytime area-days, by open jobs on storm-hit equipment:\n" + t.round(3).to_string()); out["by open jobs"] = t.reset_index().to_dict("records")
    c = Q[(Q.open >= 32) & (Q.weather * 12 < .15 * Q.open)]; print(f"daytime area-days with at least 32 open jobs and few new weather faults: {len(c)}"); print(c[["area", "date", "open", "weather", "repairs"]].round(1).to_string(index=False)); l = np.polyfit(np.log(c.open), np.log(c.repairs), 1)[0]; rng = np.random.default_rng(1); bs = [np.polyfit(np.log(v.open), np.log(v.repairs), 1)[0] for v in (c.iloc[rng.integers(0, len(c), len(c))] for _ in range(2000)) if v.open.std() > 1]; iv = np.quantile(bs, [.025, .975]); out["repairs per hour on open jobs, log-log slope"] = [float(l), *map(float, iv)]; print(f"repairs per hour on open jobs, log-log slope {l:.2f} [{iv[0]:.2f}, {iv[1]:.2f}] (1 = harder faults only, 0 = crews fully used)")
    # the same storm in customers: out, restored per hour, and what a fixed number of repairs per hour implies when large jobs go first
    st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); hr = lambda c: ((st[c] - G["t0"]) / pd.Timedelta(hours=1)).to_numpy()  # noqa: E731
    keep = hit[sj]; a1, b1, n1, r1 = np.floor(hr("s")).astype(int)[keep], np.floor(hr("e")).astype(int)[keep], st.n.to_numpy(float)[keep], ar[sj][keep]; O, B = np.zeros((3, T + 1)), np.zeros((3, T)); g = b1 < T; np.add.at(O, (r1[g], a1[g] + 1), n1[g]); np.add.at(O, (r1[g], b1[g] + 1), -n1[g]); O = np.maximum(np.cumsum(O, 1)[:, :T], 0); np.add.at(B, (r1[g], b1[g]), n1[g]); out["customers"] = {}
    for r in (0, 2):
        k = Q[(Q.area == r) & (Q.date >= "2022-02-18") & (Q.date <= "2022-02-26")]; v = []
        for d in k.day:
            x = np.flatnonzero((day == d) & lit); v.append((O[r, x].mean(), B[r, x].mean(), N[r, x].mean(), R[r, x].mean()))
        out["customers"][f"area {r + 1}"] = [dict(date=t, customers_out=float(c), customers_back_per_hour=float(b), jobs_open=float(n), repairs_per_hour=float(p)) for t, (c, b, n, p) in zip(k.date, v)]; print(f"area {r + 1}, customers on storm-hit equipment, daytime: " + " | ".join(f"{t[5:]} out {c:.0f}, back/h {b:.0f} ({b / c:.1%}), customers per open job {c / n:.0f}" for t, (c, b, n, p) in zip(k.date, v)))
    # one-constant queue: repairs per hour = rate x min(open jobs, C); rate and C by least squares on the logs, daytime area-days without heavy new damage
    z = Q[(Q.open >= 1) & (Q.repairs > 0) & (Q.weather * 12 < .25 * Q.open + 6)]; lo, lr = np.log(z.open.to_numpy()), np.log(z.repairs.to_numpy()); w = z.open.to_numpy() ** .5; best = []
    for nm, f in (("full crews, min(open, C)", lambda C: np.log(np.minimum(z.open.to_numpy(), C))), ("smooth, open / (1 + open / C)", lambda C: lo - np.log1p(np.exp(lo) / C)), ("no queue", lambda C: lo)):
        res = []
        for C in ([1e9] if nm == "no queue" else np.exp(np.linspace(np.log(20), np.log(1000), 80))):
            e = lr - f(C); c = np.average(e, weights=w); res.append((np.average((e - c) ** 2, weights=w), C, np.exp(c)))
        best.append((nm, *min(res))); out[nm] = dict(weighted_log_mse=float(min(res)[0]), C=float(min(res)[1]), rate=float(min(res)[2])); print(f"{nm}: C {min(res)[1]:.0f} open jobs, rate {min(res)[2]:.3f} per hour, weighted mean squared log error {min(res)[0]:.3f}")
    (RES / "dm_tail.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
