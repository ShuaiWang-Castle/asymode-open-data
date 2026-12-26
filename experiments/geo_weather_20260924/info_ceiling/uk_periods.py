"""What the overload periods of tf3_blind.py are, on the three development years (descriptive; asked by an independent recomputation on 2026-12-26, after every reading).

  periods   hours with at least two open faults of storm-hit equipment in at least one area, joined if at most a day apart: how many hours, how long
  normal    of the fault-hours with a load of at most 1.5, how many lie inside such a period (another area may be overloaded)
  deep      of the fault-hours with a load of at least 4, how many have a load of 100 or more, and in how many periods
  by year   storm-hit faults, overloaded hours, number of periods and their median length, for each year alone; of 2024-25, which had been read on
            23 December, nothing but these counts

usage: python uk_periods.py     -> results/v1/info_ceiling/uk_periods.json"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import tf3_blind as Q
from probe import RES
from tf2_ukpn import DEV, load


def alone(year):
    S = json.loads(Q.SPEC.read_text()); j, _ = load((year,)); hit = j.mei.astype(str).isin(S["storm_hit"]).to_numpy(); B = Q.backlog(j, hit, S["areas"]); L = B["open"] / np.array(S["usual"])[:, None] >= 2; ep = Q.periods(L); f = [np.flatnonzero(ep == p) for p in range(ep.max() + 1)]
    return dict(storm_hit_faults=int(hit.sum()), hours=int(B["T"]), overloaded_hours=int(L.any(0).sum()), periods=len(f), median_days=float(np.median([(k[-1] - k[0] + 1) / 24 for k in f])))


if __name__ == "__main__":
    S = json.loads(Q.SPEC.read_text()); j, _ = load(tuple(DEV)); hit = j.mei.astype(str).isin(S["storm_hit"]).to_numpy(); B = Q.backlog(j, hit, S["areas"]); X = B["open"] / np.array(S["usual"])[:, None]; on = (X >= 2).any(0); ep = Q.periods(X >= 2)
    first = np.array([np.flatnonzero(ep == p)[0] for p in range(ep.max() + 1)]); last = np.array([np.flatnonzero(ep == p)[-1] for p in range(ep.max() + 1)]); k = int(np.argmax(last - first)); day = lambda h: str((B["t0"] + pd.Timedelta(hours=int(h))).date())  # noqa: E731
    inside = np.zeros(B["T"], bool)
    for a, b in zip(first, last): inside[a:b + 1] = True
    i, t, _, _ = Q.rows(B, np.flatnonzero(hit)); x = X[B["a"][i], t]; low, high, deep = x <= Q.NORMAL, x >= Q.OVER, x >= 100
    R = dict(hours=int(B["T"]), overloaded_hours=int(on.sum()), hours_from_first_to_last_of_the_periods=int(inside.sum()), periods=int(len(first)), longest=dict(days=float((last[k] - first[k] + 1) / 24), first=day(first[k]), last=day(last[k])), days_quantiles=np.quantile((last - first + 1) / 24, [.1, .5, .9]).tolist(),
             normal=dict(fault_hours=int(low.sum()), in_overloaded_hours=float(on[t][low].mean()), inside_a_period=float(inside[t][low].mean())), deep=dict(fault_hours_at_4_or_more=int(high.sum()), at_100_or_more=float(deep[high].mean()), periods=int(len(np.unique(ep[t][deep])))), by_year={y: alone(y) for y in (*DEV, "2024-25")})
    print(json.dumps(R, indent=1)); (RES / "uk_periods.json").write_text(json.dumps(R, indent=1) + "\n")
