"""Data mining for the design (exploratory, UKPN development years only): what are extra crews and fewer faults worth when repair is a queue?

Each recorded job carries a fixed amount of work: its recorded duration, weighted by the speed at the load it met. A plan changes the load, the load
changes the speed, and the jobs are replayed hour by hour with the load recomputed (closed loop).
  pools   the load is counted within a licence area and crew type (dm_crews.py), speeds by load bin joined linearly in log load:
          "queue, all jobs": every slowdown is a queue. "queue, checked": the same up to 62 x usual, the range in which weather jobs and other
          jobs of the same type are repaired at the same speed in the same hour, and no further slowdown is credited to the queue beyond it.
          "queue, low": jobs the weather did not cause, flat beyond the largest load seen for them (30 x)
          "one pool": the three licence areas share the storm-hit crews (load = open jobs / usual, summed over the areas)
          crews are added only to the storm-hit type, in the hours in which its load is at least 2 x usual
  none    areas and jobs are independent: a plan helps only the jobs it removes
  curves, bins, grid    first version with one pool per area for all crew types; superseded by pools (its "queue" and "merged" readings mixed up
          crew types and severity)
          pools last: only the stage that ends the job moves with the repair; customers switched back earlier keep their recorded time

usage: python dm_levers.py pools [last] | curves | bins | grid <queue|merged> <curves|bins>

Corrected on 2026-12-26: pools() had stripped the leading zeros of the equipment codes (see dm_switch.py); dm_levers_pools*.json were computed again.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGE_MAX, DEV, LOAD, WEATHER, grid, load

READ = {"queue": (1.0, .23), "queue, low": (1.0, .20), "queue, high": (1.0, .26), "merged": (16.0, 1.54), "none": (1.0, 0.0)}
LB = ["< 0.75", "0.75-1.25", "1.25-2", "2-3", "3-5", "5-9", "> 9"]


def binned(which):
    r = json.loads((RES / f"dm_queue_shape_{which}.json").read_text())["all hours"]; x = np.log([r[k]["load"] if k in r else 1.0 for k in LB]); y = np.log([r[k]["speed"][0] if k in r else 1.0 for k in LB]); return lambda v: np.exp(np.interp(np.log(np.maximum(v, 1e-3)), x, y))


def replay(s, w, wt, T, med, v, m):
    """End times when the speed in hour t is v(open jobs / usual / m[t]); wt = weight of a job in the load."""
    V = np.zeros(T + 1); order = np.argsort(s, kind="stable"); s0 = s[order]; k = 0; end = np.full(len(s), np.nan); need = np.zeros(len(s)); act = np.zeros(0, int); L = np.zeros(T)
    for t in range(T):
        if len(act):
            L[t] = wt[act][t - np.floor(s[act]) - 1 < AGE_MAX].sum() / med
        sp = v(L[t] / m[t]); V[t + 1] = V[t] + sp; q = k
        while k < len(s0) and s0[k] < t + 1:
            k += 1
        new = order[q:k]; need[new] = V[t] + sp * (s[new] - t) + w[new]; act = np.r_[act, new]; done = need[act] <= V[t + 1]; d = act[done]; end[d] = t + (need[d] - V[t]) / sp; act = act[~done]
    return end, L, V


def main(mode, only=None, form=None):
    j, wx = load(DEV); G = grid(j, wx); T = G["T"] + 24 * 40; area = G["area"][G["a"]]; st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); sh = ((st.e - st.s).dt.total_seconds() / 3600).to_numpy(); sn = st.n.to_numpy(float)
    wea = j.cause.isin(WEATHER).to_numpy(); out = {}; P = []
    for r in np.unique(area):
        q = np.flatnonzero(area == r); s, e = G["hs"][q], np.minimum(G["he"][q], G["hs"][q] + 24 * 30); d = np.zeros(T + 1); a, b = np.floor(s).astype(int) + 1, np.minimum(np.ceil(e).astype(int), np.floor(s).astype(int) + 1 + AGE_MAX); g = b > a
        np.add.at(d, a[g], 1); np.add.at(d, b[g], -1); N = np.cumsum(d)[:T]; med = np.median(N[:G["T"]]); P.append((q, s, e, N / med, med))
    hot = np.zeros(len(j), bool)
    for q, s, e, L, med in P:
        hot[q] = L[np.floor(s).astype(int)] >= LOAD
    hot |= np.isin(np.arange(len(j)), np.concatenate([q[L[np.minimum(np.floor(s).astype(int) + 1, T - 1)] >= LOAD] for q, s, e, L, med in P])); big = hot[sj]; res = {}
    todo = {nm: ((lambda x, c=c, th=th: (1 + np.maximum(x, 0) / c) ** (-th)), th) for nm, (c, th) in READ.items()} if mode == "curves" else {"queue, bins": (binned("nonweather"), 1), "merged, bins": (binned("all"), 1)}
    if only:
        todo = {only: ((lambda x: (1 + np.maximum(x, 0) / READ[only][0]) ** (-READ[only][1])) if form == "curves" else binned(dict(queue="nonweather", merged="all")[only]), 1)}
    for nm, (v, th) in todo.items():
        def run(m, h):
            E = np.zeros(len(j)); wt = np.where(wea, 1 - h, 1.0)
            for q, s, e, L, med in P:
                V = np.r_[0, np.cumsum(v(L))]; w = np.interp(e, np.arange(T + 1), V) - np.interp(s, np.arange(T + 1), V); mt = np.where(L >= LOAD, m, 1.0); end, _, _ = replay(s, w, wt[q], T, med, v, mt); E[q] = np.where(np.isnan(end), e, end) - s
            k = E / np.maximum(np.concatenate([p[2] for p in P])[np.argsort(np.concatenate([p[0] for p in P]))] - G["hs"], 1e-9); x = sh * k[sj]; ws = wt[sj] * sn
            return dict(job_hours=float((E * wt)[hot].sum()), customer_hours=float((x * ws)[big].sum()), over24=float((ws * (x > 24))[big].sum()), over48=float((ws * (x > 48))[big].sum())), k
        if only:
            Q = {f"{m},{h}": run(m, h)[0] for m in (1.0, 1.25, 1.5, 2.0, 3.0) for h in (0.0, .1, .2, .4)}; b = Q["1.0,0.0"]; (RES / f"dm_levers_grid_{only}_{form}.json").write_text(json.dumps({k: {u: 1 - y[u] / b[u] for u in b} for k, y in Q.items()}, indent=1) + "\n"); print(only, form, {k: round(1 - y["customer_hours"] / b["customer_hours"], 3) for k, y in Q.items()}); return
        b, k0 = run(1.0, 0.0); err = float(np.abs(k0 - 1).max()); S = {"check: largest relative change of a duration without a plan": err}
        for tag, m, h in (("crews x 1.25", 1.25, 0), ("crews x 1.5", 1.5, 0), ("crews x 2", 2.0, 0), ("weather faults - 10%", 1.0, .1), ("weather faults - 20%", 1.0, .2)):
            y, _ = run(m, h); S[tag] = {u: 1 - y[u] / b[u] for u in b}
        lo, hi = 1.0, 64.0
        if th > 0:
            goal = S["weather faults - 10%"]["job_hours"]
            for _ in range(9):
                mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if 1 - run(mid, 0)[0]["job_hours"] / b["job_hours"] < goal else (lo, mid)
            S["crews that save as many job-hours as 10% fewer weather faults"] = float(np.sqrt(lo * hi))
        res[nm] = S; print(f"{nm}: check {err:.1e} | " + " | ".join(f"{t}: job-h {S[t]['job_hours']:.1%}, cust-h {S[t]['customer_hours']:.1%}, > 24 h {S[t]['over24']:.1%}, > 48 h {S[t]['over48']:.1%}" for t in S if isinstance(S[t], dict)) + (f" | crews equal to 10% fewer faults: x {S['crews that save as many job-hours as 10% fewer weather faults']:.2f}" if th > 0 else ""), flush=True)
    out = dict(jobs_started_in_loaded_hours=int(hot.sum()), weather_share_of_them=float(wea[hot].mean()), base={k: float(v) for k, v in b.items()}, readings=res); print("jobs", out["jobs_started_in_loaded_hours"], "weather share", round(out["weather_share_of_them"], 3), "base", {k: round(v) for k, v in b.items()}); (RES / f"dm_levers_{mode}.json").write_text(json.dumps(out, indent=1) + "\n")


def pools(which="all", only=None):
    j, wx = load(DEV); G = grid(j, wx); T = G["T"] + 24 * 40; area = G["area"][G["a"]]; st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); sh = ((st.e - st.s).dt.total_seconds() / 3600).to_numpy(); sn = st.n.to_numpy(float); wea = j.cause.isin(WEATHER).to_numpy(); mei = j.mei.astype(str)
    r = pd.Series(wea).groupby(mei.to_numpy()).mean(); nj = mei.value_counts(); hit = mei.isin([k for k in r.index if r[k] >= .15 and nj[k] >= 200]).to_numpy(); C = json.loads((RES / "dm_crews_shape.json").read_text()); P = []
    for a in np.unique(area):
        for z in (True, False):
            q = np.flatnonzero((area == a) & (hit == z)); s, e = G["hs"][q], np.minimum(G["he"][q], G["hs"][q] + 24 * 30); d = np.zeros(T + 1); u, v = np.floor(s).astype(int) + 1, np.minimum(np.ceil(e).astype(int), np.floor(s).astype(int) + 1 + AGE_MAX); g = v > u; np.add.at(d, u[g], 1); np.add.at(d, v[g], -1); N = np.cumsum(d)[:T]; ref = max(np.median(N[:G["T"]]), 1); P.append((q, s, e, N / ref, ref, z))
    big = np.zeros(len(j), bool)
    for q, s, e, L, ref, z in P:
        if z: big[q] = np.maximum(L[np.floor(s).astype(int)], L[np.minimum(np.floor(s).astype(int) + 1, T - 1)]) >= LOAD
    H0 = G["he"] - G["hs"]; last = sh >= .98 * H0[sj]                      # stages that end with the job; the others are customers switched back earlier
    back = (lambda k, E: sh * k[sj]) if which == "all" else (lambda k, E: np.where(last, sh * k[sj], np.minimum(sh, np.maximum(E[sj], 0))))
    bs = big[sj]; out = {"jobs on storm-hit equipment started at >= 2 x load": int(big.sum())}
    for nm, key in (("queue, all jobs", "all jobs, storm-hit type, bins"), ("queue, checked", "all jobs, storm-hit type, bins"), ("queue, low", "not weather, storm-hit type, bins"), ("none", None)):
        if only and nm != only: continue
        if key:
            x = np.log([1.0] + [b["load"] for b in C[key]]); y = np.minimum.accumulate(np.log([1.0] + [b["speed"][0] for b in C[key]])); n = len(x) - 1 if nm == "queue, checked" else len(x); x, y = x[:n], y[:n]; v = lambda l, x=x, y=y: np.exp(np.interp(np.log(np.maximum(l, 1e-3)), x, y))  # noqa: E731
        else:
            v = lambda l: np.ones_like(np.asarray(l, float))  # noqa: E731
        def run(m, h):
            E = G["he"] - G["hs"]; wt = np.where(wea, 1 - h, 1.0)
            for q, s, e, L, ref, z in P:
                if not z: continue                                     # the other crew type is left as recorded
                V = np.r_[0, np.cumsum(v(L))]; g = np.arange(T + 1); w = np.interp(e, g, V) - np.interp(s, g, V); end, _, _ = replay(s, w, wt[q], T, ref, v, np.where(L >= LOAD, m, 1.0)); E[q] = np.where(np.isnan(end), e, end) - s
            k = E / np.maximum(G["he"] - G["hs"], 1e-9); x = back(k, E); ws = wt[sj] * sn; return dict(job_hours=float((E * wt)[big].sum()), customer_hours=float((x * ws)[bs].sum()), over24=float((ws * (x > 24))[bs].sum()), over48=float((ws * (x > 48))[bs].sum()))
        b = run(1.0, 0.0); S = {}
        for tag, m, h in (("crews x 1.25", 1.25, 0), ("crews x 1.5", 1.5, 0), ("crews x 2", 2.0, 0), ("weather faults - 10%", 1.0, .1), ("weather faults - 20%", 1.0, .2), ("both: crews x 1.5 and faults - 10%", 1.5, .1)):
            y = run(m, h); S[tag] = {u: 1 - y[u] / b[u] for u in b}
        if key:                                                        # the three areas share one storm-hit pool
            Z = [p for p in P if p[5]]; s = np.concatenate([p[1] for p in Z]); e = np.concatenate([p[2] for p in Z]); q = np.concatenate([p[0] for p in Z]); w = np.concatenate([np.interp(p[2], np.arange(T + 1), np.r_[0, np.cumsum(v(p[3]))]) - np.interp(p[1], np.arange(T + 1), np.r_[0, np.cumsum(v(p[3]))]) for p in Z]); end, _, _ = replay(s, w, np.ones(len(q)), T, sum(p[4] for p in Z), v, np.ones(T)); E = G["he"] - G["hs"]; E[q] = np.where(np.isnan(end), e, end) - s; k = E / np.maximum(G["he"] - G["hs"], 1e-9); xx = back(k, E)
            y = dict(job_hours=float(E[big].sum()), customer_hours=float((xx * sn)[bs].sum()), over24=float((sn * (xx > 24))[bs].sum()), over48=float((sn * (xx > 48))[bs].sum())); S["one pool for the three areas"] = {u: 1 - y[u] / b[u] for u in b}
        out[nm] = S; out["base"] = b; print(f"{nm}: " + " | ".join(f"{t}: job-h {S[t]['job_hours']:.1%}, cust-h {S[t]['customer_hours']:.1%}, > 24 h {S[t]['over24']:.1%}, > 48 h {S[t]['over48']:.1%}" for t in S), flush=True)
    print("base", {k: round(v) for k, v in b.items()}, "jobs", int(big.sum())); f = RES / ("dm_levers_pools.json" if which == "all" else "dm_levers_pools_last.json"); (f if not only else f.with_name(f"{f.stem}_part_{only.replace(', ', '_').replace(' ', '')}.json")).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    pools(*sys.argv[2:]) if sys.argv[1] == "pools" else main(*sys.argv[1:])
