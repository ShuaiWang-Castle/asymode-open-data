"""Data mining for the design (exploratory, UKPN development years only): the repair queue by crew type and licence area.

Crew type = the equipment of the job: storm-hit (weather causes at least 15% of its jobs, at least 200 jobs) or other (below 1%).
hour    weather jobs against jobs the weather did not cause, same equipment type, same licence area and hour, so at the same load: is there any
        slowdown left that the queue does not explain?
where   speed on three loads: own area and own type, own area and other type, other areas within 100 km and own type
shape   speed = (1 + load / c) ^ (-theta) on the own-area, own-type load, for all jobs and for jobs the weather did not cause

spread  do open faults cause new ones? Hourly number of new faults that the weather did not cause, by area and crew type, on the backlog of the
        area; area x type x month and clock effects. A storm can only push this up (weather faults coded otherwise), so it bounds contagion.
        Last rows: own area against the other two areas (a common cause such as rain acts on both, contagion inside a network only on the own
        area), and calendar-hour effects, which remove whatever the three areas share in that hour.

usage: python dm_crews.py hour | where | shape | spread
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from dm_split import base
from probe import RES
from tf2_ukpn import AGEING, DEV, WEATHER, ci, ppml, prepare


def setup(cond):
    j, G, L, ep, D, N, q, tot, ref, y, C, a, h, i, clock = base(cond); cause = j.cause.to_numpy(str); w, o = np.isin(cause, list(WEATHER)), np.isin(cause, list(AGEING)); mei = j.mei.astype(str); sh = pd.Series(w).groupby(mei.to_numpy()).mean(); nj = mei.value_counts()
    hit = mei.isin([k for k in sh.index if sh[k] >= .15 and nj[k] >= 200]).to_numpy(); calm = mei.isin([k for k in sh.index if sh[k] < .01 and nj[k] >= 200]).to_numpy(); T = G["T"]; st = np.floor(G["hs"]).astype(int) + 1; en = np.minimum(np.ceil(G["he"]).astype(int), st + 120); ok = en > st; site = []
    for s in (hit, calm):
        d = np.zeros((G["J"], T + 200), np.float32); m = s & ok; np.add.at(d, (G["a"][m], st[m]), 1); np.add.at(d, (G["a"][m], en[m]), -1); site.append(np.cumsum(d, 1)[:, :T])
    area = [np.vstack([n[q == r].sum(0) for r in range(3)]) for n in site]; usual = [np.maximum(np.median(n, 1), 1) for n in area]; return dict(j=j, G=G, ep=ep, D=D, q=q, y=y, C=C, a=a, h=h, i=i, clock=clock, w=w[i], o=o[i], hit=hit[i], calm=calm[i], site=site, area=area, usual=usual)


def trim(K):
    return K[:, (K.sum(0) > 20) & (K.sum(0) < len(K) - 20)]


def show(v):
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def hour():
    S = setup(lambda ep, L: (ep >= 0)[None]); q, a, h = S["q"], S["a"], S["h"]; x = np.log1p(np.maximum(S["area"][0][q[a], h] - 1, 0) / S["usual"][0][q[a]]); m = S["hit"] & (S["w"] | S["o"]); T = S["G"]["T"]; K = trim(S["C"][m]); w = S["w"][m].astype(float); lx = x[m]; g = q[a[m]] * T + h[m]; out = {}; k = K.shape[1]; load = np.expm1(lx); y, am, cl = S["y"][m], a[m], S["ep"][h[m]]
    f = ppml(y, np.column_stack([K, w, w * (lx - np.log(3))]), am, g, cl); out["weather job, at 2 x load"], out["weather job x log load"] = ci(f, k), ci(f, k + 1); print("same area and hour, storm-hit equipment: weather against not weather at 2 x load", show(ci(f, k)), "| change per unit of log load", show(ci(f, k + 1)), f"| repairs {f['events']:.0f}, effective episodes {f['G']:.1f}", flush=True)
    b = np.digitize(load, [2, 4, 8, 16, 64]); f = ppml(y, np.column_stack([K] + [w * (b == v) for v in range(6)]), am, g, cl); lab = ["< 2", "2-4", "4-8", "8-16", "16-64", "> 64"]; n = [[int(y[(b == v) & (w == z)].sum()) for z in (1, 0)] for v in range(6)]
    for v in range(6):
        r = np.exp(ci(f, k + v)); out[lab[v]] = dict(speed_ratio=r.tolist(), repairs=n[v]); print(f"   load {lab[v]}: weather job's speed / other job's speed {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}] | repairs {n[v]}", flush=True)
    return out


def where():
    S = setup(lambda ep, L: (ep >= 0)[None]); q, a, h, D = S["q"], S["a"], S["h"], S["D"]; ar = S["G"]["area"]; other = ((D <= 100) & (ar[:, None] != ar[None])).astype(np.float32); has = other.any(1); out = {}
    own = [np.log1p(S["area"][z][q[a], h] / S["usual"][z][q[a]]) for z in (0, 1)]; oth = [np.log1p((other @ S["site"][z])[a, h] / np.maximum(np.median(other @ S["site"][z][:, ::24], 1), 1)[a]) for z in (0, 1)]
    for nm, m, z in (("weather jobs, storm-hit type", S["hit"] & S["w"], 0), ("not weather, storm-hit type", S["hit"] & S["o"], 0), ("not weather, other type", S["calm"] & S["o"], 1)):
        m = m & has[a]; K = trim(S["C"][m]); k = K.shape[1]; f = ppml(S["y"][m], np.column_stack([K, own[z][m], own[1 - z][m], oth[z][m]]), a[m], S["clock"][h[m]], S["ep"][h[m]]); r = [ci(f, k + v) for v in range(3)]; out[nm] = dict(own_area_own_type=r[0], own_area_other_type=r[1], other_areas_own_type=r[2], repairs=f["events"], episodes=f["G"])
        print(f"{nm}: own area, own type {show(r[0])} | own area, other type {show(r[1])} | other areas, own type {show(r[2])} | repairs {f['events']:.0f}, effective episodes {f['G']:.1f}", flush=True)
    return out


def shape():
    S = setup(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); q, a, h = S["q"], S["a"], S["h"]; w = np.maximum(S["area"][0][q[a], h] - 1, 0) / S["usual"][0][q[a]]; out = {}
    for nm, m in (("not weather, storm-hit type", S["hit"] & S["o"]), ("all jobs, storm-hit type", S["hit"])):
        K = trim(S["C"][m]); k = K.shape[1]; res = []
        for c in (.5, 1, 2, 4, 8, 16):
            f = ppml(S["y"][m], np.column_stack([K, np.log1p(w[m] / c)]), a[m], S["clock"][h[m]], h[m] // 168); d = 2 * float((np.where(f["y"] > 0, f["y"] * np.log(np.maximum(f["y"], 1e-300) / f["mu"]), 0) - (f["y"] - f["mu"])).sum()); v = ci(f, k); res.append((c, -v[0], -v[2], -v[1], d))
        best = min(r[4] for r in res); out[nm] = [dict(c=r[0], theta=r[1], ci=[r[2], r[3]], deviance_above_best=r[4] - best) for r in res]; print(f"{nm}: " + " | ".join(f"c {r[0]}: {r[1]:.2f} [{r[2]:.2f}, {r[3]:.2f}], +{r[4] - best:.1f}" for r in res), flush=True)
        b = np.digitize(w[m], [1.5, 3, 6, 12, 24, 48, 96]); use = [v for v in range(1, 8) if S["y"][m][b == v].sum() >= 15]; f = ppml(S["y"][m], np.column_stack([K] + [(b == v).astype(float) for v in use]), a[m], S["clock"][h[m]], h[m] // 168); t = [dict(load=float(w[m][b == v].mean()), speed=np.exp(ci(f, k + n)).tolist(), repairs=int(S["y"][m][b == v].sum())) for n, v in enumerate(use)]; out[nm + ", bins"] = t
        print("   by load (against < 1.5 x): " + " | ".join(f"{r['load']:.1f} x: {r['speed'][0]:.2f} [{r['speed'][1]:.2f}, {r['speed'][2]:.2f}] ({r['repairs']})" for r in t), flush=True)
    return out


def spread():
    j, G, L, ep, med, D, F = prepare(DEV); T = G["T"]; cause = j.cause.to_numpy(str); w, o = np.isin(cause, list(WEATHER)), np.isin(cause, list(AGEING)); mei = j.mei.astype(str); sh = pd.Series(w).groupby(mei.to_numpy()).mean(); nj = mei.value_counts(); ar = np.searchsorted(np.unique(G["area"]), G["area"])[G["a"]]
    hit = mei.isin([k for k in sh.index if sh[k] >= .15 and nj[k] >= 200]).to_numpy(); calm = mei.isin([k for k in sh.index if sh[k] < .01 and nj[k] >= 200]).to_numpy(); s0 = np.floor(G["hs"]).astype(int); st = s0 + 1; en = np.minimum(np.ceil(G["he"]).astype(int), st + 120); ok = en > st; ts = G["t0"] + pd.to_timedelta(np.arange(T), unit="h"); mon = np.asarray((ts.year - 2021) * 12 + ts.month); clock = np.asarray((ts.month - 1) // 3 * 48 + ts.hour + 24 * (ts.dayofweek >= 5)); new, old = [], []
    for s in (hit, calm):
        n = np.zeros((3, T)); np.add.at(n, (ar[s & o], s0[s & o]), 1); d = np.zeros((3, T + 200)); m = s & ok; np.add.at(d, (ar[m], st[m] + 3), 1); np.add.at(d, (ar[m], np.maximum(en[m], st[m] + 3)), -1); new.append(n); old.append(np.cumsum(d, 1)[:, :T])
    storm = np.zeros((3, T)); np.add.at(storm, (ar[w], s0[w]), 1); C = np.cumsum(np.pad(storm, ((0, 0), (1, 0))), 1); t = np.arange(T); near = C[:, np.clip(t + 4, 0, T)] - C[:, np.clip(t - 3, 0, T)]; out = {}
    for nm, keep in (("all hours", np.ones((3, T), bool)), ("hours without a weather fault within 3 h", near == 0)):
        for tn, z in (("storm-hit type", 0), ("other type", 1)):
            a, h = np.nonzero(keep); own = np.log1p(old[z][a, h] / max(np.median(old[z]), 1)); oth = np.log1p(old[1 - z][a, h] / max(np.median(old[1 - z]), 1)); y = new[z][a, h]; f = ppml(y, np.column_stack([own, oth]), a * 40 + mon[h], clock[h], h // 168); r = [ci(f, v, .95) for v in (0, 1)]; out[f"{nm}, {tn}"] = dict(own_type=r[0], other_type=r[1], own_type_90=ci(f, 0, .90), new_faults=f["events"], largest_load=float(np.expm1(own).max())); print(f"new faults not caused by weather, {tn}, {nm}: backlog of the same type {show(r[0])} | of the other type {show(r[1])} | {f['events']:.0f} new faults", flush=True)
    tot = old[0] + old[1]; lt = np.log1p(tot / np.median(tot, 1)[:, None]); rest = np.stack([tot[[k for k in range(3) if k != r]].sum(0) / np.median(tot[[k for k in range(3) if k != r]].sum(0)) for r in range(3)]); lr = np.log1p(rest); y3 = new[0] + new[1]; a, h = np.nonzero(near == 0)
    f = ppml(y3[a, h], np.column_stack([lt[a, h], lr[a, h]]), a * 40 + mon[h], clock[h], h // 168); r = [ci(f, v) for v in (0, 1)]; out["own area and other areas"] = dict(own=r[0], other=r[1]); print(f"new faults not caused by weather, no weather fault within 3 h: backlog of the own area {show(r[0])} | of the other two areas {show(r[1])}")
    f = ppml(y3[a, h], lt[a, h][:, None], a * 40 + mon[h], h, h // 168); r = ci(f, 0); out["calendar-hour effects"] = dict(own=r, own_90=ci(f, 0, .90)); print(f"   with calendar-hour effects: backlog of the own area {show(r)}, 90% interval {show(ci(f, 0, .90))}", flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1]; res = globals()[a](); (RES / f"dm_crews_{a}.json").write_text(json.dumps(res, indent=1) + "\n")
