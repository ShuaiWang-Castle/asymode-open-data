"""Data mining for the design (exploratory, UKPN development years only): why does a full repair queue look like proportional recovery in customers?

Hypothesis: crews finish a fixed number of faults per hour and take the faults with many customers first. Then the customers still out follow the
Lorenz curve of the fault sizes, run through at the crews' pace: close to a constant share per hour, with a rate set by the number of faults.

sizes   how long faults of different size last in the extreme storm and on ordinary days (storm-hit equipment)
order   the storm's own faults, repaired at the observed number per hour, in four orders; which order gives the observed customers-out curve?
        Nothing is fitted. Two customer curves are observed: with every stage (switching brings customers back before the repair ends), and with all
        customers of a fault counted until its repair ends.
usage: python dm_order.py sizes | order
"""
from __future__ import annotations

import heapq
import json
import sys

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import DEV, WEATHER, prepare


def setup():
    j, G, L, ep, med, D, F = prepare(DEV); mei = j.mei.astype(str); w = j.cause.isin(WEATHER).to_numpy(); sh = pd.Series(w).groupby(mei.to_numpy()).mean(); nj = mei.value_counts(); hit = mei.isin([k for k in sh.index if sh[k] >= .15 and nj[k] >= 200]).to_numpy(); ar = np.searchsorted(np.unique(G["area"]), G["area"])[G["a"]]; return j, G, hit, ar, w


def sizes():
    j, G, hit, ar, w = setup(); T0 = G["t0"]; s = T0 + pd.to_timedelta(G["hs"], unit="h"); dur = G["he"] - G["hs"]; n = j.n.to_numpy(float); st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); sh = ((st.e - st.s).dt.total_seconds() / 3600).to_numpy(); sn = st.n.to_numpy(float); out = {}; storm = hit & np.isin(ar, [0, 2]) & (s >= "2022-02-18") & (s < "2022-02-22"); usual = hit & np.isin(ar, [0, 2]) & ~((s >= "2022-02-10") & (s < "2022-03-10"))
    med = lambda x, w: float(x[np.argsort(x)][np.searchsorted(np.cumsum(w[np.argsort(x)]), .5 * w.sum())]) if len(x) else np.nan  # noqa: E731
    for nm, m in (("extreme storm, 18-21 Feb 2022", storm), ("other days", usual)):
        r = {}
        for lab, a, b in (("1", 1, 1), ("2-20", 2, 20), ("21-200", 21, 200), ("> 200", 201, 1e9)):
            k = m & (n >= a) & (n <= b); q = k[sj]; r[lab] = dict(faults=int(k.sum()), customers=float(n[k].sum()), median_hours_to_repair=float(np.median(dur[k])), median_hours_out_per_customer=med(sh[q], sn[q]))
        out[nm] = r; print(nm + ": " + " | ".join(f"{k} customers: {v['faults']} faults, {v['customers']:.0f} customers, repair {v['median_hours_to_repair']:.1f} h, customer out {v['median_hours_out_per_customer']:.1f} h" for k, v in r.items()))
    x = np.log(n[storm]); q = np.quantile(n[storm], [.1, .25, .5, .75, .9, .99]); out["sizes in the storm, quantiles"] = q.tolist(); print("fault sizes in the storm, 10/25/50/75/90/99%:", q.round(0).tolist(), "| largest", n[storm].max(), "| mean of log size", round(float(x.mean()), 2), "| share of customers in the largest 10% of faults", round(float(np.sort(n[storm])[::-1][:storm.sum() // 10].sum() / n[storm].sum()), 2)); return out


def order():
    j, G, hit, ar, w = setup(); n = j.n.to_numpy(float); st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); hr = lambda c: ((st[c] - G["t0"]) / pd.Timedelta(hours=1)).to_numpy(); ss, se, sn = hr("s"), hr("e"), st.n.to_numpy(float); at = lambda t: int((pd.Timestamp(t) - G["t0"]) / pd.Timedelta(hours=1)); out = {}; rng = np.random.default_rng(3)  # noqa: E731
    for r in (0, 2):
        a, b = at("2022-02-18 00:00"), at("2022-02-27 00:00"); q = np.flatnonzero(hit & (ar == r) & (G["he"] > a) & (G["hs"] < b)); s, e, m = G["hs"][q], G["he"][q], n[q]; H = np.arange(a, b); done = np.array([((e >= h) & (e < h + 1)).sum() for h in H]); inp = np.isin(sj, q); obs_stage = np.array([sn[inp & (ss <= h) & (se > h)].sum() for h in H]); obs_job = np.array([m[(s <= h) & (e > h)].sum() for h in H]); jobs = np.array([((s <= h) & (e > h)).sum() for h in H]); C = {}
        for nm in ("largest first", "oldest first", "random", "smallest first"):
            reps = 20 if nm == "random" else 1; y = np.zeros(len(H))
            for _ in range(reps):
                key = {"largest first": -m, "oldest first": s, "random": rng.random(len(q)), "smallest first": m}[nm]; heap = []; o = np.argsort(s); k = 0; cur = 0.0; v = []
                for i, h in enumerate(H):
                    while k < len(o) and s[o[k]] <= h: heapq.heappush(heap, (key[o[k]], o[k])); cur += m[o[k]]; k += 1
                    v.append(cur)
                    for _ in range(min(done[i], len(heap))): cur -= m[heapq.heappop(heap)[1]]
                y += np.array(v) / reps
            C[nm] = y
        use = (H >= at("2022-02-19 00:00")) & (H < at("2022-02-26 00:00")); err = {k: dict(against_stages=float(np.abs(np.log((v + 10) / (obs_stage + 10)))[use].mean()), against_whole_faults=float(np.abs(np.log((v + 10) / (obs_job + 10)))[use].mean())) for k, v in C.items()}; x = H[use]
        rate = lambda v: float(-np.polyfit(x, np.log(v[use] + 10), 1)[0] * 24)  # noqa: E731
        tab = pd.DataFrame(dict(jobs=jobs, observed_stages=obs_stage, observed_faults=obs_job, **{k.replace(" ", "_"): v for k, v in C.items()}), index=[str(G["t0"] + pd.Timedelta(hours=int(h)))[5:13] for h in H]); print(f"area {r + 1}: customers out at noon"); print(tab[[i.endswith("12") for i in tab.index]].round(0).astype(int).to_string()); print("   mean absolute log error, 19-25 Feb: " + " | ".join(f"{k}: {v['against_stages']:.2f} against stages, {v['against_whole_faults']:.2f} against whole faults" for k, v in err.items())); print("   decline per day (log): observed %.2f | " % rate(obs_stage) + " | ".join(f"{k} {rate(v):.2f}" for k, v in C.items()))
        out[f"area {r + 1}"] = dict(error=err, faults=int(len(q)), decline_per_day=dict(observed=rate(obs_stage), **{k: rate(v) for k, v in C.items()}), noon=tab[[i.endswith("12") for i in tab.index]].round(1).reset_index().to_dict("records"))
    return out


if __name__ == "__main__":
    a = sys.argv[1]; res = globals()[a](); (RES / f"dm_order_{a}.json").write_text(json.dumps(res, indent=1) + "\n")
