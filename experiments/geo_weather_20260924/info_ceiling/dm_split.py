"""Data mining for the design (exploratory, UKPN development years only): neighbours' outages as a sign of severity, or as load on shared crews.

sides  hours in which any licence area is loaded; site and clock effects only (no calendar-hour effects), so a storm-wide signal can show.
       Two loads per job: open jobs of its own licence area, and open jobs of the other areas within 100 km of the site. Weather jobs and
       jobs that the weather did not cause, separately. Severity should cross the boundary and touch weather jobs only; a queue should stop
       at the boundary and touch both.
kinds  speed under high load by cause group and size of the job: is the extra slowdown of weather jobs severity or low priority?

hold   the same load coefficient with the severity of the episode held fixed (licence area x episode x time-of-day effects) and without: under the
       split, the weather jobs' coefficient should fall to that of the jobs the weather did not cause once severity is fixed

crews  are the jobs that the weather did not cause a fair control, or are they handled by other teams? Equipment that storms hit (weather causes at
       least 15% of its jobs) and equipment they do not (below 1%), with the area's load counted separately for each type.

Superseded reading: sides and kinds count the load over all crew types and suggested a large "severity" part. crews and dm_crews.py show that this came
from mixing crew types: jobs wait for their own type, and weather jobs are no slower than others of the same type in the same hour.

usage: python dm_split.py sides | kinds | hold | crews
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGEING, DEV, WEATHER, ci, dist, opened, ppml, prepare, repair_rows


def base(cond):
    j, G, L, ep, med, D, F = prepare(DEV); T = G["T"]; N = opened(G, 0); areas = np.unique(G["area"]); q = np.searchsorted(areas, G["area"]); tot = np.vstack([N[G["area"] == r].sum(0) for r in areas]); ref = np.median(tot, 1)
    y, X, a, h, _ = repair_rows(G, F, np.broadcast_to(cond(ep, L), L.shape), np.zeros(T, int), j, idx=False); rows, i = repair_rows(G, F, np.broadcast_to(cond(ep, L), L.shape), np.zeros(T, int), j, idx=True); ts = G["t0"] + pd.to_timedelta(np.arange(T), unit="h")
    clock = np.asarray((ts.month - 1) // 3 * 48 + ts.hour + 24 * (ts.dayofweek >= 5)); return j, G, L, ep, D, N, q, tot, ref, y, X[:, 6:], a, h, i, clock


def sides():
    j, G, L, ep, D, N, q, tot, ref, y, C, a, h, i, clock = base(lambda ep, L: (ep >= 0)[None]); cause = j.cause.to_numpy(str)[i]; out = {}; other = (D <= 100) & (G["area"][:, None] != G["area"][None]); has = other.any(1); own = tot[q[a], h] / ref[q[a]]
    usual = np.median(other.astype(np.float32) @ N[:, ::24], 1); oth = (other.astype(np.float32) @ N)[a, h] / np.maximum(usual[a], 1); cl = ep[h]
    for nm, m in (("weather jobs", np.isin(cause, list(WEATHER))), ("jobs the weather did not cause", np.isin(cause, list(AGEING)))):
        m = m & has[a]; f = ppml(y[m], np.column_stack([C[m], np.log1p(own[m]), np.log1p(oth[m])]), a[m], clock[h[m]], cl[m]); k = C.shape[1]; out[nm] = dict(own=ci(f, k), other=ci(f, k + 1), events=f["events"], episodes=f["G"], corr=float(np.corrcoef(np.log1p(own[m]), np.log1p(oth[m]))[0, 1]))
        v = out[nm]; print(f"{nm}: own area's load {v['own'][0]:+.3f} [{v['own'][1]:+.3f}, {v['own'][2]:+.3f}] | other areas' load {v['other'][0]:+.3f} [{v['other'][1]:+.3f}, {v['other'][2]:+.3f}] | repairs {v['events']:.0f}, effective episodes {v['episodes']:.1f}, correlation of the two loads {v['corr']:.2f}", flush=True)
    return out


def kinds():
    j, G, L, ep, D, N, q, tot, ref, y, C, a, h, i, clock = base(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 5 == 0)[None]); cause = j.cause.to_numpy(str)[i]; n = j.n.to_numpy(float)[i]; w = (tot[q[a], h] - 1) / ref[q[a]]; out = {}
    lo, mid, hi = (w >= .5) & (w < 1.5), (w >= 2) & (w < 5), w >= 9
    for sn, s in (("1 customer", n == 1), ("2-20", (n > 1) & (n <= 20)), ("> 20", n > 20)):
        for cn, c in (("weather", np.isin(cause, list(WEATHER))), ("not weather", np.isin(cause, list(AGEING)))):
            m = s & c & (lo | mid | hi); K = C[m]; K = K[:, (K.sum(0) > 20) & (K.sum(0) < len(K) - 20)]; f = ppml(y[m], np.column_stack([K, mid[m].astype(float), hi[m].astype(float)]), a[m], clock[h[m]], h[m] // 168); k = K.shape[1]; e = [np.exp(ci(f, k + d)) for d in (0, 1)]
            out[f"{sn} | {cn}"] = dict(mid=e[0].tolist(), high=e[1].tolist(), ends=[float(y[m & v].sum()) for v in (lo, mid, hi)]); print(f"{sn:10s} {cn:12s} speed at 2-5 x load {e[0][0]:.2f} [{e[0][1]:.2f}, {e[0][2]:.2f}] | at > 9 x {e[1][0]:.2f} [{e[1][1]:.2f}, {e[1][2]:.2f}] | repairs {[int(y[m & v].sum()) for v in (lo, mid, hi)]}", flush=True)
    return out


def hold():
    j, G, L, ep, D, N, q, tot, ref, y, C, a, h, i, clock = base(lambda ep, L: (ep >= 0)[None]); cause = j.cause.to_numpy(str)[i]; own = np.log1p(tot[q[a], h] / ref[q[a]]); T = G["T"]; hod = np.asarray((G["t0"] + pd.to_timedelta(np.arange(T), unit="h")).hour); out = {}; P = {}
    storm = (ep[h] * 3 + q[a]) * 8 + hod[h] // 3; big = np.array([tot[:, ep == e].max(0).max() / ref.min() if (ep == e).any() else 0 for e in range(ep.max() + 1)])
    for nm, m in (("weather jobs", np.isin(cause, list(WEATHER))), ("jobs the weather did not cause", np.isin(cause, list(AGEING))), ("all jobs", np.ones(len(y), bool))):
        k = C.shape[1]; out[nm] = {}
        for tag, g in (("severity varies", clock[h]), ("severity held fixed", storm)):
            f = ppml(y[m], np.column_stack([C[m], own[m]]), a[m], g[m], ep[h[m]]); out[nm][tag] = dict(own=ci(f, k), se=float(f["se"][k]), events=f["events"], episodes=f["G"]); v = out[nm][tag]["own"]; print(f"{nm}, {tag}: own area's load {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] | repairs {f['events']:.0f}, effective episodes {f['G']:.1f}", flush=True)
    return out


def crews():
    j, G, L, ep, D, N, q, tot, ref, y, C, a, h, i, clock = base(lambda ep, L: (ep >= 0)[None]); cause = j.cause.to_numpy(str); wea, oth = np.isin(cause, list(WEATHER)), np.isin(cause, list(AGEING)); mei = j.mei.astype(str); sh = pd.Series(wea).groupby(mei.to_numpy()).mean(); nj = mei.value_counts(); out = {}
    hit = mei.isin([k for k in sh.index if sh[k] >= .15 and nj[k] >= 200]).to_numpy(); calm = mei.isin([k for k in sh.index if sh[k] < .01 and nj[k] >= 200]).to_numpy(); T = G["T"]; ar = q[G["a"]]
    st = np.floor(G["hs"]).astype(int) + 1; en = np.minimum(np.ceil(G["he"]).astype(int), st + 120); ok = en > st; ld = []
    for s in (hit, calm):
        d = np.zeros((3, T + 200)); m = s & ok; np.add.at(d, (ar[m], st[m]), 1); np.add.at(d, (ar[m], en[m]), -1); n = np.cumsum(d, 1)[:, :T]; ld.append(np.log1p(n / np.maximum(np.median(n, 1), 1)[:, None]))
    x1, x2, k = ld[0][q[a], h], ld[1][q[a], h], C.shape[1]; assert np.isfinite(x1).all() and np.isfinite(x2).all(); print("jobs on storm-hit equipment", int(hit.sum()), "of which weather", int((hit & wea).sum()), "not weather", int((hit & oth).sum()), "| on other equipment", int(calm.sum()), "not weather", int((calm & oth).sum()))
    for nm, m in (("weather jobs, storm-hit equipment", (hit & wea)[i]), ("not weather, storm-hit equipment", (hit & oth)[i]), ("not weather, other equipment", (calm & oth)[i])):
        K = C[m]; K = K[:, (K.sum(0) > 20) & (K.sum(0) < len(K) - 20)]; k = K.shape[1]; f = ppml(y[m], np.column_stack([K, x1[m], x2[m]]), a[m], clock[h[m]], ep[h[m]]); u, v = ci(f, k), ci(f, k + 1); out[nm] = dict(storm_hit_load=u, other_load=v, events=f["events"], episodes=f["G"], corr=float(np.corrcoef(x1[m], x2[m])[0, 1]))
        print(f"{nm} (largest load {np.expm1(x1[m]).max():.0f} x usual): load on storm-hit equipment {u[0]:+.3f} [{u[1]:+.3f}, {u[2]:+.3f}] | load on other equipment {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] | repairs {f['events']:.0f}, effective episodes {f['G']:.1f}", flush=True)
    for nm, m in (("weather jobs, storm-hit equipment", (hit & wea)[i]), ("not weather, storm-hit equipment", (hit & oth)[i])):      # speed by load bin, same equipment
        w = np.expm1(x1[m]); K = C[m]; K = K[:, (K.sum(0) > 20) & (K.sum(0) < len(K) - 20)]; k = K.shape[1]; b = np.digitize(w, [2, 4, 8, 16]); e = [int(y[m][b == v].sum()) for v in range(5)]; use = [v for v in range(1, 5) if e[v] >= 15]
        f = ppml(y[m], np.column_stack([K] + [(b == v).astype(float) for v in use]), a[m], clock[h[m]], ep[h[m]]); out[nm]["bins"] = {["< 2", "2-4", "4-8", "8-16", "> 16"][v]: dict(load=float(w[b == v].mean()), speed=np.exp(ci(f, k + n)).tolist(), repairs=e[v]) for n, v in enumerate(use)}
        print(f"{nm}: speed relative to < 2 x: " + " | ".join(f"{t} (mean {r['load']:.1f}) {r['speed'][0]:.2f} [{r['speed'][1]:.2f}, {r['speed'][2]:.2f}], {r['repairs']} repairs" for t, r in out[nm]["bins"].items()), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1]; res = globals()[a](); (RES / f"dm_split_{a}.json").write_text(json.dumps(res, indent=1))
