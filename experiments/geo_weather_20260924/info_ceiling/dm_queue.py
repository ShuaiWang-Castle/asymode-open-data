"""Data mining for the design (exploratory, UKPN development years only): what is the queue made of, and how does speed fall with load?

race   repair hazard of a job on two measures of the same neighbours' load (0-50 km): open jobs, and customers out
shape  speed against the licence area's open jobs (relative to its median), site and clock effects, age, cause and size of the job; all hours
macro  per episode: hours per job of the jobs that the weather did not cause, against the number of all jobs

usage: python dm_queue.py race | shape all | shape nonweather | macro
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGE_MAX, AGEING, DEV, KEY, OLD, ci, near, opened, ppml, prepare, repair_rows


def customers_out(j, G):
    """Customers still out, by site and hour, from stages that started more than OLD h ago (same delay as the open jobs)."""
    st = j.attrs["stages"]; a = pd.Series(G["a"], index=j.inc).reindex(st.inc).to_numpy(); hr = lambda c: ((st[c] - G["t0"]) / pd.Timedelta(hours=1)).to_numpy()  # noqa: E731
    s = np.floor(np.maximum(hr("s"), 0)).astype(int) + 1; e = np.minimum(np.ceil(hr("e")).astype(int), s + AGE_MAX); s = s + OLD; d = np.zeros((G["J"], G["T"] + AGE_MAX + 8)); m = e > s
    np.add.at(d, (a[m], s[m]), st.n.to_numpy(float)[m]); np.add.at(d, (a[m], e[m]), -st.n.to_numpy(float)[m]); return np.maximum(np.cumsum(d, 1)[:, :G["T"]], 0)


def race():
    j, G, L, ep, med, D, F = prepare(DEV); y, X, a, h, cl = repair_rows(G, F, L, ep, j); C = customers_out(j, G); A = near(D); cj, cc = np.log1p((A @ F[3])[a, h]), np.log1p((A @ C)[a, h]); out = {}; Z = np.delete(X, KEY, 1); K = Z.shape[1]
    for nm, V in (("jobs only", [cj]), ("customers only", [cc]), ("both", [cj, cc])):
        f = ppml(y, np.column_stack([Z] + V), a, h, cl); dev = 2 * float((np.where(f["y"] > 0, f["y"] * np.log(np.maximum(f["y"], 1e-300) / f["mu"]), 0) - (f["y"] - f["mu"])).sum()); sd = [float(v.std()) for v in V]
        out[nm] = dict(coef=[ci(f, K + q) for q in range(len(V))], sd=sd, deviance=dev); print(f"{nm}: " + " | ".join("%+.3f [%+.3f, %+.3f] (per SD %+.3f)" % (*ci(f, K + q), f["b"][K + q] * sd[q]) for q in range(len(V))) + f" | deviance {dev:.1f}", flush=True)
    return out


def shape(which):
    j, G, L, ep, med, D, F = prepare(DEV); T = G["T"]; old = opened(G, 0); areas = np.unique(G["area"]); tot = np.vstack([old[G["area"] == r].sum(0) for r in areas]); ref = np.median(tot, 1); q = np.searchsorted(areas, G["area"])
    sel = np.isin(j.cause.to_numpy(str), list(AGEING)) if which == "nonweather" else np.ones(len(j), bool); y, X, a, h, _ = repair_rows(G, F, np.ones_like(L), np.zeros(T, int), j, sel=sel); w = (tot[q[a], h] - 1) / ref[q[a]]; C = X[:, 6:]; ts = G["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour)
    grp = np.asarray(((ts.year - 2021) * 12 + ts.month) * 48 + ts.hour + 24 * (ts.dayofweek >= 5)); cl = h // 168; edge = [.75, 1.25, 2, 3, 5, 9]; b = np.digitize(w, edge); out = {}; lab = ["< 0.75", "0.75-1.25", "1.25-2", "2-3", "3-5", "5-9", "> 9"]
    for nm, m in (("all hours", np.ones(len(y), bool)), ("day 08-19", (hod[h] >= 8) & (hod[h] < 20)), ("night 20-07", (hod[h] < 8) | (hod[h] >= 20))):
        k = [v for v in range(7) if v != 1]; f = ppml(y[m], np.column_stack([C[m]] + [(b[m] == v).astype(float) for v in k]), a[m], grp[h[m]], cl[m]); r = [ci(f, C.shape[1] + i) for i in range(6)]
        out[nm] = {lab[v]: dict(load=float(w[m][b[m] == v].mean()), speed=[float(np.exp(x)) for x in r[i]], ends=float(y[m][b[m] == v].sum())) for i, v in enumerate(k)}; print(f"{which}, {nm}: speed relative to 0.75-1.25 of the usual load"); [print(f"   {lab[v]:9s} load {w[m][b[m] == v].mean():5.2f}: {np.exp(r[i][0]):.2f} [{np.exp(r[i][1]):.2f}, {np.exp(r[i][2]):.2f}] ({y[m][b[m] == v].sum():.0f} repairs)") for i, v in enumerate(k)]
    dev = lambda f: 2 * float((np.where(f["y"] > 0, f["y"] * np.log(np.maximum(f["y"], 1e-300) / f["mu"]), 0) - (f["y"] - f["mu"])).sum()); res = []  # noqa: E731
    for c in (.5, 1, 2, 4, 8, 16):                                                  # speed = (1 + load / c) ^ (-theta)
        f = ppml(y, np.column_stack([C, np.log1p(np.maximum(w, 0) / c)]), a, grp[h], cl); res.append((c, -f["b"][-1], [-v for v in ci(f, C.shape[1])[1:]][::-1], dev(f)))
    best = min(v[3] for v in res); out["power"] = [dict(c=c, theta=float(t), ci=[float(v) for v in iv], deviance_above_best=float(d - best)) for c, t, iv, d in res]
    print("speed = (1 + load / c)^(-theta):", [f"c {c}: theta {t:.2f} [{iv[0]:.2f}, {iv[1]:.2f}], deviance +{d - best:.1f}" for c, t, iv, d in res], flush=True); return out


def macro():
    j, G, L, ep, med, D, F = prepare(DEV); st = np.floor(G["hs"]).astype(int); dur = np.minimum(G["he"] - G["hs"], AGE_MAX); cause = j.cause.to_numpy(str); e = ep[np.minimum(st, G["T"] - 1)]; rows = []; n = j.n.to_numpy(float); mei = j.mei.astype(str); nw = np.isin(cause, list(AGEING))
    ts = G["t0"] + pd.to_timedelta(st, unit="h"); hod = np.asarray(ts.hour); X = pd.get_dummies(pd.DataFrame(dict(m=mei.where(mei.isin(mei.value_counts().index[:15]), "o"), c=np.digitize(n, [2, 21, 201]).astype(str), h=(hod // 3).astype(str), a=j.area)), drop_first=True).to_numpy(float); ok = dur > 0
    r = np.full(len(j), np.nan); Q = np.column_stack([np.ones(len(j)), X]); base = ok & (e < 0); co = np.linalg.lstsq(Q[base], np.log(dur[base]), rcond=None)[0]; r[ok] = np.log(dur[ok]) - Q[ok] @ co      # duration against an ordinary job of the same kind
    for k in range(ep.max() + 1):
        m = (e == k)
        if m.sum() >= 50: rows.append((m.sum(), np.nanmean(r[m]), np.nanmean(r[m & nw]) if (m & nw).sum() >= 10 else np.nan, dur[m].sum(), dur[m & nw].sum(), (m & nw).sum()))
    R = np.array(rows); rng = np.random.default_rng(1); out = dict(episodes=len(R))
    for nm, c in (("all jobs", 1), ("jobs the weather did not cause", 2)):
        q = R[np.isfinite(R[:, c])]; f = lambda v: np.polyfit(np.log(v[:, 0]), v[:, c], 1)[0]; b = [f(q[rng.integers(0, len(q), len(q))]) for _ in range(2000)]; iv = np.quantile(b, [.025, .975]); out[nm] = [float(f(q)), *map(float, iv)]  # noqa: E731
        print(f"{nm}: log hours per job (against ordinary jobs of the same kind) on log jobs of the episode: slope {f(q):.2f} [{iv[0]:.2f}, {iv[1]:.2f}], {len(q)} episodes; in the 5 largest episodes {np.round(np.exp(q[np.argsort(-q[:, 0])[:5], c]), 2).tolist()} x")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; res = globals()[a[0]](*a[1:]); (RES / f"dm_queue_{'_'.join(a)}.json").write_text(json.dumps(res, indent=1))
