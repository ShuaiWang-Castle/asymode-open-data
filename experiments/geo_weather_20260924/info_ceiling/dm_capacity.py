"""Data mining (exploratory, UKPN development years only): do repairs per hour stop growing with the work that waits?

wanted   repairs per hour that the open faults of an area would see at the speed of normal hours (chance of being finished by size, age and time of day, from hours
         with at most 1.5 x the usual backlog)
done     repairs finished in that hour
Enough crews: done = wanted. Every repair harder in a storm, but each fault with its own crew: done = wanted x a constant below one, still in proportion. A limited
number of crews: done levels off at what the crews can finish, and the level is lower when fewer of them work (night).

night    a crew experiment inside every storm: fewer people work at night (20 h to 8 h). Speed = done / wanted, and wanted already uses the night speed of normal
         hours. Fewer crews: no difference between night and day while little work waits, a large one when much waits. Night work that is slower by hand, or
         weather, would show at every load. Reading: log(night speed / day speed) at a high load minus the same at a low load; overload periods resampled.
         Load = open faults over the usual number, so that companies of any size can be compared.
shift    done ~ Poisson(wanted x g(wanted / C)), g(x) = (1 + x^p)^(-1/p): is the night curve the day curve for m C (crews x m = storm / m), or the day curve times
         a constant? Clusters: area x day, area x overload period

usage: python dm_capacity.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES
from scipy.optimize import minimize
from tf2_ukpn import DEV, WEATHER, load
from tf3_blind import AGE2, NORMAL, SPEC, backlog, periods, rows

CUT = [0, .5, 1, 2, 4, 8, 16, 32, 1e9]; LOAD = [0, 1, 2, 4, 8, 16, 1e9]; LOW, HIGH = (1.0, 3.0), 6.0


def hours(years=DEV):
    """Per area and hour: open faults over the usual number, wanted and done repairs; day flag; overload period."""
    S = json.loads(SPEC.read_text()); j, _ = load(years); hit = j.mei.astype(str).isin(S["storm_hit"]).to_numpy(); B = backlog(j, hit, S["areas"]); T, usual = B["T"], np.array(S["usual"])[:, None]; X = B["open"] / usual; ep = periods(X >= 2); ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour); day = ((hod >= 8) & (hod < 20)).astype(int); size = np.digitize(j.n.to_numpy(float), [2, 21, 201])
    i, t, k, y = rows(B, np.flatnonzero(hit)); a = B["a"][i]; q = X[a, t] <= NORMAL; c = size[i] * 100 + np.digitize(k + 1, AGE2) * 2 + day[t]; ex, ev = np.bincount(c[q], minlength=500), np.bincount(c[q], y[q], minlength=500); r = np.where(ex > 0, ev / np.maximum(ex, 1), ev.sum() / ex.sum()); n = len(S["areas"]); f = lambda w: np.bincount(a * T + t, w, n * T).reshape(n, T)  # noqa: E731
    N = np.zeros((n, T)); wf = np.isin(j.cause.to_numpy(str), list(WEATHER)); np.add.at(N, (B["a"][wf], np.minimum(np.floor(B["s"][wf]).astype(int), T - 1)), 1); C = np.cumsum(np.pad(N, ((0, 0), (1, 0))), 1); h = np.arange(T); near = {w: C[:, np.clip(h + w + 1, 0, T)] - C[:, np.clip(h - w, 0, T)] for w in (3, 6)}
    return dict(X=X, open=B["open"], wanted=f(r[c]), done=f(y), day=day, ep=ep, ts=ts, areas=S["areas"], usual=usual[:, 0], near=near)


def curve(H, m, rng, B=2000):
    """Mean wanted and done per hour by bins of wanted; overload periods (or single weeks outside them) are resampled."""
    a, t = np.nonzero(m); w, d = H["wanted"][a, t], H["done"][a, t]; e = np.where(H["ep"][t] >= 0, H["ep"][t], 10_000 + t // 168); b = np.digitize(w, CUT) - 1; out = []
    for v in range(len(CUT) - 1):
        k = b == v
        if k.sum() < 10: continue
        u, c = np.unique(e[k], return_inverse=True); n, D, W = np.bincount(c), np.bincount(c, d[k]), np.bincount(c, w[k]); I = rng.integers(0, len(u), (B, len(u))); s = n[I].sum(1); q = np.quantile(D[I].sum(1) / s, [.025, .975]); out.append(dict(wanted=float(W.sum() / n.sum()), done=[float(D.sum() / n.sum()), *q.tolist()], hours=int(k.sum()), periods=int(len(u)), open=float(H["open"][a, t][k].mean())))
    return out


def night(H, keep, rng, B=4000):
    """Speed by load, day and night, and the signature: log(night / day) at a high load minus at a low load."""
    a, t = np.nonzero(keep & (H["wanted"] > 0)); x, w, d, day = H["X"][a, t], H["wanted"][a, t], H["done"][a, t], H["day"][t] == 1; e = np.where(H["ep"][t] >= 0, H["ep"][t], 10_000 + t // 168); u, c = np.unique(e, return_inverse=True); I = rng.integers(0, len(u), (B, len(u))); S = lambda m: (np.bincount(c, d * m, len(u)), np.bincount(c, w * m, len(u))); q = lambda v: np.nanquantile(v, [.025, .975]).tolist(); T = []  # noqa: E731
    for lo, hi in zip(LOAD, LOAD[1:]):
        o = dict(load=[lo, hi])
        for nm, k in (("day", day), ("night", ~day)):
            m = (x >= lo) & (x < hi) & k; D, W = S(m)
            if W.sum() >= 15: v = D[I].sum(1) / np.maximum(W[I].sum(1), 1e-9); o[nm] = dict(speed=[float(D.sum() / W.sum()), *q(v)], wanted=float(W.sum()), periods=int(((np.bincount(c, m, len(u))) > 0).sum()))
        T.append(o)
    P = {(l, k): S(m & z) for l, m in (("low", (x >= LOW[0]) & (x < LOW[1])), ("high", x >= HIGH)) for k, z in (("day", day), ("night", ~day))}; f = lambda R: np.log(R["high", "night"]) - np.log(R["high", "day"]) - np.log(R["low", "night"]) + np.log(R["low", "day"])  # noqa: E731, E741
    with np.errstate(all="ignore"): v = f({k: D.sum() / W.sum() for k, (D, W) in P.items()}); b = f({k: D[I].sum(1) / W[I].sum(1) for k, (D, W) in P.items()})
    b = b[np.isfinite(b)]; r = {k: float(np.exp(np.log(P[k, "night"][0].sum() / P[k, "night"][1].sum()) - np.log(P[k, "day"][0].sum() / P[k, "day"][1].sum()))) for k in ("low", "high")}; return dict(signature=[float(v), *q(b)], night_over_day=r, periods_high=int((P["high", "night"][1] > 0).sum()), by_load=T)


def shift(H, keep):
    """Four models of the night, deviance above the free one, and the shift against the constant factor with clusters."""
    ok = (H["wanted"].max(1) > 5)[:, None] & keep & (H["wanted"] > 0); a, t = np.nonzero(ok); w, d, day = H["wanted"][a, t], H["done"][a, t], H["day"][t] == 1; ar = np.unique(a, return_inverse=True)[1]; na = ar.max() + 1; g = lambda x, p: np.exp(-np.logaddexp(0, p * np.log(np.maximum(x, 1e-9))) / p); nt = ~day  # noqa: E731
    M = {"no effect": (0, lambda e, C, p: g(w / C, p)), "fewer crews": (1, lambda e, C, p: g(w / (C * np.exp(e[0] * nt)), p)), "slower by a constant": (1, lambda e, C, p: g(w / C, p) * np.exp(e[0] * nt)), "a curve of its own": (2, lambda e, C, p: np.where(day, g(w / C, p), g(w / (C * np.exp(e[0])), p * np.exp(np.clip(e[1], -2, 2)))))}; mu = lambda k, x: np.maximum(w * M[k][1](x[na + 1:], np.exp(x[:na])[ar], np.exp(np.clip(x[na], -3, 3))), 1e-12); R = {}  # noqa: E731
    for k, (ne, _) in M.items(): R[k] = min((minimize(lambda x: float((mu(k, x) - d * np.log(mu(k, x))).sum()), np.r_[np.full(na, 2.), s, np.full(ne, z)], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6)) for s, z in ((0., 0.), (.7, -.5))), key=lambda r: r.fun)  # noqa: B023
    b0 = min(r.fun for r in R.values()); L = lambda k: d * np.log(mu(k, R[k].x)) - mu(k, R[k].x); q = L("fewer crews") - L("slower by a constant"); out = {k: dict(deviance_above_best=float(2 * (r.fun - b0)), capacity_by_day=np.exp(r.x[:na]).tolist(), p=float(np.exp(r.x[na])), night=np.exp(r.x[na + 1:]).tolist()) for k, r in R.items()}  # noqa: E731
    for nm, cl in (("area-days", (t + 16) // 24), ("area-periods", np.where(H["ep"][t] >= 0, H["ep"][t], 10_000 + t // 168))): s = np.bincount(np.unique(np.c_[a, cl], axis=0, return_inverse=True)[1].ravel(), q); out[f"fewer crews against slower, z by {nm}"] = float(s.sum() / np.sqrt(((s - s.mean()) ** 2).sum()))
    return out


if __name__ == "__main__":
    H = hours(); rng = np.random.default_rng(0); n, T = H["wanted"].shape; R = {}; day = np.broadcast_to(H["day"].astype(bool), (n, T)); al = np.ones((n, T), bool)
    for nm, m in [("day", day), ("night", ~day)] + [(f"area {k + 1}, day", day & (np.arange(n)[:, None] == k)) for k in range(n)] + [(f"area {k + 1}, night", ~day & (np.arange(n)[:, None] == k)) for k in range(n)]:
        R[nm] = curve(H, m & (H["wanted"] > 0), rng); print(f"{nm}: wanted -> done per hour: " + " | ".join(f"{v['wanted']:.1f} -> {v['done'][0]:.1f} [{v['done'][1]:.1f}, {v['done'][2]:.1f}] ({v['hours']} h, {v['periods']})" for v in R[nm]))
    a, t = np.nonzero(H["wanted"] > 4); e = H["ep"][t]; big = int(np.bincount(e[e >= 0], H["wanted"][a, t][e >= 0]).argmax()); no = np.broadcast_to(H["ep"] != big, (n, T)); R["night"] = {}
    for nm, k in (("all hours", al), ("without the largest period", no), ("no weather fault within 3 h", H["near"][3] == 0), ("no weather fault within 6 h", H["near"][6] == 0)):
        v = R["night"][nm] = night(H, k, rng); f = lambda s: f"{s['speed'][0]:.2f} [{s['speed'][1]:.2f}, {s['speed'][2]:.2f}]" if s else "-"  # noqa: E731
        print(f"night, {nm}: night / day speed at a low load {v['night_over_day']['low']:.2f}, at a high load {v['night_over_day']['high']:.2f} ({v['periods_high']} periods); signature %+.2f [%+.2f, %+.2f]" % tuple(v["signature"]) + "\n   load: day | night   " + "  ;  ".join(f"{o['load'][0]}-{o['load'][1]:.0f}: {f(o.get('day'))} | {f(o.get('night'))}" for o in v["by_load"]))
    for nm, k in (("all hours", al), ("without the largest period", no)):
        v = R["night"][nm]["models"] = shift(H, k); print(f"night models, {nm}: " + " | ".join(f"{q} +{r['deviance_above_best']:.0f} {np.round(r['night'], 2).tolist()}" for q, r in v.items() if isinstance(r, dict)) + " | " + ", ".join(f"{q} {r:+.2f}" for q, r in v.items() if not isinstance(r, dict)))
    (RES / "dm_capacity.json").write_text(json.dumps(R, indent=1) + "\n")
