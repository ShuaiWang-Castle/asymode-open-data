"""Data mining for the design (exploratory, UKPN development years only): same curve, different flows.

A net count falls slowly after a storm either because people are repaired more slowly (queue) or because neighbours' outages keep adding new
ones (contagion). For the same net curve the two differ in one thing the records show: how many new faults there are. If every open job kept
its normal chance of being finished (by age, crew type, size and time of day), the net curve could only be reproduced with
    new faults needed = recorded new faults - recorded repairs + normal repairs.
Jobs, and the same sum in customers (each restoration stage weighted by its customers).

usage: python dm_gross.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import DEV, WEATHER, prepare

AGE = np.array([1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72])
LAST = 120


def expand(s, e, T):
    """Row per unit and hour at whose start it is open: (unit, hour, age in hours, ends in this hour)."""
    a, b = np.floor(s).astype(int) + 1, np.minimum(np.floor(e).astype(int), np.floor(s).astype(int) + LAST); b = np.minimum(b, T - 1); n = np.maximum(b - a + 1, 0)
    i = np.repeat(np.arange(len(s)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = a[i] + k
    return i, t, k, (t == np.floor(e).astype(int)[i])


def account(s, e, w, ar, cls, T, norm, day, G=3):
    """Recorded entries, recorded ends and normal ends per area and hour, all in weight w."""
    i, t, k, end = expand(s, e, T); c = cls[i] * 100 + np.digitize(k + 1, AGE) * 2 + day[t]; q = norm[ar[i], t]
    ex, ev = np.bincount(c[q], w[i[q]], minlength=c.max() + 1), np.bincount(c[q], (w[i] * end)[q], minlength=c.max() + 1); h = np.where(ex > 0, ev / np.maximum(ex, 1e-9), np.nan)
    f = lambda v: np.bincount(ar[i] * T + t, v, minlength=G * T).reshape(G, T)  # noqa: E731
    hv = h[c]; miss = float(np.isnan(hv).mean()); hv = np.nan_to_num(hv, nan=float(np.nansum(ev) / np.nansum(ex)))
    ent = np.floor(s).astype(int); stay = (np.floor(e).astype(int) > ent) & (ent < T); N = np.zeros((G, T)); np.add.at(N, (ar[stay], ent[stay]), w[stay])
    return dict(open=f(w[i]), new=N, ends=f(w[i] * end), normal=f(w[i] * hv), miss=miss)


def main():
    j, G, L, ep, med, D, F = prepare(DEV); T = G["T"]; cause = j.cause.to_numpy(str); wx = np.isin(cause, list(WEATHER)); mei = j.mei.astype(str); sh = pd.Series(wx).groupby(mei.to_numpy()).mean(); nj = mei.value_counts()
    hit = mei.isin([k for k in sh.index if sh[k] >= .15 and nj[k] >= 200]).to_numpy(); names = np.unique(G["area"]); ar = np.searchsorted(names, G["area"])[G["a"]]
    ts = G["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour); day = ((hod >= 8) & (hod < 20)).astype(int); size = np.digitize(j.n.to_numpy(float), [2, 21, 201]); out = {}
    st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); hr = lambda c: ((st[c] - G["t0"]) / pd.Timedelta(hours=1)).to_numpy()  # noqa: E731
    jobs0 = account(G["hs"][hit], G["he"][hit], np.ones(hit.sum()), ar[hit], size[hit], T, np.ones((3, T), bool), day)
    ref = np.maximum(np.median(jobs0["open"], 1, keepdims=True), 1); norm = jobs0["open"] <= 1.5 * ref; lim = 4 * ref
    A = account(G["hs"][hit], G["he"][hit], np.ones(hit.sum()), ar[hit], size[hit], T, norm, day); k = hit[sj]
    B = account(hr("s")[k], hr("e")[k], st.n.to_numpy(float)[k], ar[sj][k], size[sj][k], T, norm, day)
    print("storm-hit equipment; share of open job-hours without a normal rate", round(A["miss"], 4), "| normal hours", round(float(norm.mean()), 2), "| usual open jobs", ref.ravel().tolist())
    for nm, X, u in (("jobs", A, 1), ("customers", B, 1)):
        n = norm; print(f"{nm}, normal hours: recorded ends / normal ends {X['ends'][n].sum() / X['normal'][n].sum():.3f} (check, must be about 1)")
        over = A["open"] >= lim; top = np.broadcast_to(ep, over.shape) == ep[np.unravel_index(np.argmax(A["open"]), over.shape)[1]]      # the period with the largest backlog
        for lab, m in (("overload (4 x usual or more)", over), ("overload, without the largest storm", over & ~top), ("overload, the largest storm", over & top)):
            need = X["new"] - X["ends"] + X["normal"]; e = np.broadcast_to(ep, m.shape); u_, c = np.unique(e[m], return_inverse=True); sums = np.stack([np.bincount(c, v[m]) for v in (X["new"], X["ends"], X["normal"], need)], 1); rng = np.random.default_rng(1)
            bs = np.array([sums[rng.integers(0, len(u_), len(u_))].sum(0) for _ in range(2000)]) if len(u_) >= 10 else None; q = lambda a, b: np.quantile(bs[:, a] / bs[:, b], [.025, .975]).tolist() if bs is not None else [None, None]; r = lambda a, b: [float(sums[:, a].sum() / sums[:, b].sum()), *q(a, b)]  # noqa: E731
            v = dict(area_hours=int(m.sum()), periods=int(len(u_)), recorded_new=float(sums[:, 0].sum()), needed_new=float(sums[:, 3].sum()), needed_over_recorded=r(3, 0), speed=r(1, 2)); out[f"{nm}, {lab}"] = v; f = lambda w: f"{w[0]:.2f}" + (f" [{w[1]:.2f}, {w[2]:.2f}]" if w[1] is not None else " (one period, no interval)")  # noqa: E731
            print(f"{nm}, {lab}: {v['area_hours']} area-hours, {v['periods']} periods | recorded new {v['recorded_new']:.0f}, needed for the same curve without a queue {v['needed_new']:.0f}, ratio {f(v['needed_over_recorded'])} | repair speed against normal {f(v['speed'])}")
        dd = np.asarray((ts - pd.Timestamp("2022-02-18")) // pd.Timedelta(days=1))
        for r in (0, 2):
            rows = []
            for q in range(0, 9):
                m = dd == q; rows.append([str((pd.Timestamp("2022-02-18") + pd.Timedelta(days=q)).date()), float(X["open"][r, m].mean()), *[float(X[v][r, m].mean()) for v in ("new", "ends", "normal")]]); rows[-1].append(rows[-1][2] - rows[-1][3] + rows[-1][4])
            out[f"{nm}, February 2022, area {r + 1}"] = rows; print(f"{nm}, area {r + 1}, per hour: " + " | ".join(f"{v[0][5:]} open {v[1]:.0f}, new {v[2]:.1f}, needed {v[5]:.1f}, ends {v[3]:.1f}, normal {v[4]:.1f}" for v in rows))
    (RES / "dm_gross.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
