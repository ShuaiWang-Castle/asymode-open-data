"""Data mining (exploratory, UKPN development years only): is the slowdown a queue, or bad weather that slows every repair?

Wind or blocked roads could slow all repairs in the same hours in which the backlog is large. If that were the reason, the slowdown would vanish once the
weather has calmed down. Calm = no weather-caused fault starts anywhere in the licence area within w hours before and after.

  chance  Q1 of tf3_blind.py (faults the weather did not cause, storm-hit equipment: hourly chance of being finished on log backlog; site, clock, age, size
          and equipment effects; errors by overload period), in all overloaded hours, with the number of new weather faults as a covariate, and in calm hours
  speed   Q2: faults finished in hours with at least 4 x the usual backlog, against what the same open faults show in normal hours; all hours and calm hours
  table   the same speed by backlog and by the weather now (new weather faults within 3 h, relative to the area's usual number), plus a joint fit: chance of
          being finished on log backlog and on log weather now, all storm-hit faults, within the same backlog range
  cause   the same speed for the control group (faults the weather did not cause) and for weather faults, each against its own normal hours: if only the damage
          were harder in a storm, the control group would keep its speed

usage: python dm_calm.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGE_BINS, AGEING, DEV, WEATHER, ci, load, ppml
from tf3_blind import AGE2, NORMAL, OVER, SPEC, backlog, periods, rows

if __name__ == "__main__":
    S = json.loads(SPEC.read_text()); j, _ = load(DEV); cause = j.cause.to_numpy(str); mei = j.mei.astype(str); hit = mei.isin(S["storm_hit"]).to_numpy(); o, w = np.isin(cause, list(AGEING)), np.isin(cause, list(WEATHER))
    B = backlog(j, hit, S["areas"]); T, usual = B["T"], np.array(S["usual"])[:, None]; X = B["open"] / usual; ep = periods(X >= 2); ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour); day = ((hod >= 8) & (hod < 20)).astype(int); clock = np.asarray((ts.month - 1) // 3 * 48 + hod + 24 * (ts.dayofweek >= 5)); size = np.digitize(j.n.to_numpy(float), [2, 21, 201]); site = pd.factorize(j.xy)[0]
    N = np.zeros((len(S["areas"]), T)); np.add.at(N, (B["a"][w], np.minimum(np.floor(B["s"][w]).astype(int), T - 1)), 1); C = np.cumsum(np.pad(N, ((0, 0), (1, 0))), 1); h = np.arange(T); near = lambda k: C[:, np.clip(h + k + 1, 0, T)] - C[:, np.clip(h - k, 0, T)]; out = dict(weather_faults=int(w.sum()))  # noqa: E731
    i, t, k, y = rows(B, np.flatnonzero(hit & o)); m = ep[t] >= 0; i, t, k, y = i[m], t[m], k[m], y[m]; g = np.digitize(k + 1, AGE_BINS); code = {v: q for q, v in enumerate(S["storm_hit"])}; cd = mei.map(code).fillna(-1).to_numpy().astype(int)[i]; a = B["a"][i]
    D = [g == v for v in range(2, len(AGE_BINS) + 1)] + [cd == v for v in range(1, len(code))] + [size[i] == v for v in (1, 2, 3)]; x = np.log1p(np.maximum(B["open"][a, t] - 1, 0) / usual[a, 0])
    def fit(keep, extra=()): K = [c[keep].astype(float) for c in D]; K = [c for c in K if 20 < c.sum() < len(c) - 20]; f = ppml(y[keep], np.column_stack([x[keep], *[e[keep] for e in extra]] + K), site[i[keep]], clock[t[keep]], ep[t[keep]]); return f
    show = lambda v, d=3: f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"; allh = np.ones(len(y), bool); f = fit(allh); out["all overloaded hours"] = dict(slope=ci(f, 0), repairs=f["events"], periods=f["G"], share_above_4x=float((np.expm1(x) >= 4).mean())); print("chance of being finished on log backlog, faults the weather did not cause: all overloaded hours", show(ci(f, 0)), f"| repairs {f['events']:.0f}, effective periods {f['G']:.1f}")  # noqa: E731
    for c in (3, 6, 12): nw = np.log1p(near(c)[a, t]); f = fit(allh, (nw,)); out[f"with new weather faults within {c} h"] = dict(slope=ci(f, 0), weather=ci(f, 1)); print(f"   with log new weather faults within {c:2d} h as a covariate: backlog {show(ci(f, 0))}, weather faults {show(ci(f, 1))}")
    for c in (3, 6, 12, 24):
        keep = near(c)[a, t] == 0
        if y[keep].sum() < 150: print(f"   calm for {c} h: only {y[keep].sum():.0f} repairs"); continue
        f = fit(keep); out[f"calm, {c} h"] = dict(slope=ci(f, 0), repairs=f["events"], periods=f["G"], share_above_4x=float((np.expm1(x[keep]) >= 4).mean()), largest_backlog=float(np.expm1(x[keep]).max())); print(f"   no weather fault within {c:2d} h: {show(ci(f, 0))} | repairs {f['events']:.0f}, effective periods {f['G']:.1f}, rows above 4 x usual {(np.expm1(x[keep]) >= 4).mean():.0%}, largest backlog {np.expm1(x[keep]).max():.0f} x")
    i, t, k, y = rows(B, np.flatnonzero(hit)); a = B["a"][i]; q = X[a, t] <= NORMAL; c_ = size[i] * 100 + np.digitize(k + 1, AGE2) * 2 + day[t]; ex, ev = np.bincount(c_[q], minlength=c_.max() + 1), np.bincount(c_[q], y[q], minlength=c_.max() + 1); r = np.where(ex > 0, ev / np.maximum(ex, 1), ev.sum() / ex.sum()); over = X[a, t] >= OVER; rng = np.random.default_rng(0)
    for nm, keep in [("all hours", over)] + [(f"calm, {c} h", over & (near(c)[a, t] == 0)) for c in (3, 6, 12, 24)]:
        u, cl = np.unique(ep[t[keep]], return_inverse=True); num, den = np.bincount(cl, y[keep]), np.bincount(cl, r[c_[keep]]); I = rng.integers(0, len(u), (4000, len(u))); b = num[I].sum(1) / den[I].sum(1); v = [float(num.sum() / den.sum()), *np.quantile(b, [.025, .975]).tolist()]; big = den.argmax(); rest = np.arange(len(u)) != big; out[f"speed at 4 x or more, {nm}"] = dict(speed=v, finished=float(num.sum()), periods=int(len(u)), without_the_largest=float(num[rest].sum() / max(den[rest].sum(), 1e-9))); print(f"speed at 4 x the usual backlog or more, {nm}: {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] of normal | finished {num.sum():.0f}, periods {len(u)}, without the largest period {num[rest].sum() / max(den[rest].sum(), 1e-9):.2f}")
    W3 = near(3) / np.maximum(near(3).mean(1, keepdims=True), 1e-9); lw, lb = [0, 1e-9, 1, 3, 10, 1e9], [NORMAL, 3, 6, 12, 30, 1e9]; wn = ["no new weather fault", "below usual", "1-3 x usual", "3-10 x", "above 10 x"]; bn = ["1.5-3 x", "3-6 x", "6-12 x", "12-30 x", "above 30 x"]; tab = {}
    zb, zw = np.digitize(X[a, t], lb) - 1, np.digitize(W3[a, t], lw) - 1; print("\nspeed against normal, by backlog (rows) and new weather faults within 3 h (columns): " + " | ".join(wn))
    for b_ in range(5):
        row = []
        for v_ in range(5):
            keep = (zb == b_) & (zw == v_)
            if r[c_[keep]].sum() < 15: row.append(None); continue
            u, cl = np.unique(ep[t[keep]], return_inverse=True); num, den = np.bincount(cl, y[keep]), np.bincount(cl, r[c_[keep]]); I = rng.integers(0, len(u), (2000, len(u))); q_ = np.quantile(num[I].sum(1) / np.maximum(den[I].sum(1), 1e-9), [.025, .975]); row.append(dict(speed=[float(num.sum() / den.sum()), *q_.tolist()], expected=float(den.sum()), periods=int(len(u))))
        tab[bn[b_]] = dict(zip(wn, row)); print(f"  backlog {bn[b_]:10s} " + " | ".join("      -      " if v is None else f"{v['speed'][0]:.2f} [{v['speed'][1]:.2f}, {v['speed'][2]:.2f}] ({v['expected']:.0f})" for v in row))
    out["speed by backlog and weather now"] = tab; cb, cn = [NORMAL, 3, 6, 12, 30, 100, 1e9], ["1.5-3", "3-6", "6-12", "12-30", "30-100", "> 100"]; out["speed by cause"] = {}
    for nm, sel in (("control", hit & o), ("weather", hit & w)):
        i, t, k, y = rows(B, np.flatnonzero(sel)); a = B["a"][i]; q = X[a, t] <= NORMAL; c_ = size[i] * 100 + np.digitize(k + 1, AGE2) * 2 + day[t]; ex, ev = np.bincount(c_[q], minlength=500), np.bincount(c_[q], y[q], minlength=500); r = np.where(ex > 0, ev / np.maximum(ex, 1), ev.sum() / ex.sum()); z = np.digitize(X[a, t], cb) - 1; R = {}
        for b_ in range(6):
            keep = z == b_
            if r[c_[keep]].sum() < 3: continue
            u, cl = np.unique(ep[t[keep]], return_inverse=True); num, den = np.bincount(cl, y[keep]), np.bincount(cl, r[c_[keep]]); I = rng.integers(0, len(u), (2000, len(u))); q_ = np.quantile(num[I].sum(1) / np.maximum(den[I].sum(1), 1e-9), [.025, .975]); R[cn[b_]] = dict(speed=[float(num.sum() / den.sum()), *q_.tolist()], finished=float(num.sum()), expected=float(den.sum()), faults=int(len(np.unique(i[keep]))), periods=int(len(u)))
        out["speed by cause"][nm] = R; print(f"{nm} faults, speed against their own normal hours by backlog: " + " | ".join(f"{k_} x {v['speed'][0]:.2f} [{v['speed'][1]:.2f}, {v['speed'][2]:.2f}] ({v['finished']:.0f} of {v['expected']:.0f}, {v['periods']})" for k_, v in R.items()))
    (RES / "dm_calm.json").write_text(json.dumps(out, indent=1) + "\n")
