"""Data mining (exploratory): the calendar as a crew experiment. Weather does not know the day of the week; crews do.

If fewer crews work at weekends (a share c < 1 of a weekday's, unknown) and outages queue, a weekend storm is repaired like a weekday storm 1 / c times the
size: the weekend penalty is (elasticity of hours to storm size) x log(1 / c), nothing in small storms and most in large ones. If weekend work were only
slower by hand, the penalty would be the same in storms of every size.
R = share of the 24 hours after the county's peak that fall on Saturday or Sunday (local standard time).

  us    county outages 2018-2025: weekend penalty by the neighbours' outage, next to the elasticity to storm size; one model with a penalty that does not
        depend on size (mu) and one in proportion to the elasticity (lam). County and season x hour effects, errors by storm.
The table 2014-2017 is not read here.

usage: python dm_calendar.py us
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import dm_value as D
import pandas as pd
from congestion_replication import T_ABS0, county_table
from dm_utility import fast_demean
from pandas.tseries.holiday import USFederalHolidayCalendar
from probe import RES

COL = ["own", "b0", "b1", "b2", "b3"]


def weekend(E, hours=24, holidays=False):
    """Share of the next `hours` hours that are Saturday, Sunday (or a federal holiday), local standard time."""
    lon = np.degrees(county_table()[2])[E.cty]; t = T_ABS0 + pd.to_timedelta(E.t.to_numpy() + np.round(lon / 15), unit="h"); d0 = pd.Timestamp("2013-12-30"); days = pd.date_range(d0, "2026-02-01"); off = days.dayofweek.to_numpy() >= 5   # noqa: E702
    if holidays: off = off | days.isin(USFederalHolidayCalendar().holidays(days[0], days[-1]))
    c = np.concatenate([[0], np.cumsum(np.repeat(off, 24))]).astype(float); h = ((t - d0) / pd.Timedelta(hours=1)).to_numpy().astype(int); return (c[h + hours] - c[h]) / hours, t


def fe(S, X):
    S = S.reset_index(drop=True); return fast_demean(np.c_[np.log(S.H), X], [np.unique(S.cty, return_inverse=True)[1], np.unique(S.clock, return_inverse=True)[1]], None, 1e-7)


def us(over=False, hours=24, holidays=False, verbose=True):
    E = D.episodes(over=over); E["R"], t = weekend(E, hours, holidays); E = E[E.groupby("cty").cty.transform("size") > 1].reset_index(drop=True); L = lambda v: np.log(np.maximum(v, .01)); out = dict(outages=len(E), storms=int(E.cl.nunique()), mean_R=float(E.R.mean())); pr = lambda b, C, k: [float(b[k]), float(b[k] - 1.96 * np.sqrt(C[k, k])), float(b[k] + 1.96 * np.sqrt(C[k, k]))]  # noqa: E731
    for nm, lo, hi in D.BINS:
        S = E[(E.b1 >= lo) & (E.b1 < hi)]; S = S[S.groupby("cty").cty.transform("size") > 1]; V = fe(S, np.c_[np.stack([L(S[c]) for c in COL], 1), S.R]); b, C, _ = D.ols(V[:, 0], V[:, 1:], S.cl.to_numpy()); out[nm] = dict(elasticity=float(b[:5].sum()), weekend=pr(b, C, 5), outages=len(S), storms=int(S.cl.nunique()), weekend_storms=int(S.cl[S.R > .5].nunique()))
        if verbose: print(f"neighbours {nm}: elasticity to size {b[:5].sum():.2f} | weekend penalty {100 * b[5]:+.1f}% [{100 * out[nm]['weekend'][1]:+.1f}, {100 * out[nm]['weekend'][2]:+.1f}] | {len(S)} outages, {S.cl.nunique()} storms", flush=True)
    bin_ = np.digitize(E.b1, [.1, 1, 3, 10]); I = np.eye(5)[bin_]; el = np.array([max(out[n]["elasticity"], 0) for n, *_ in D.BINS])[bin_]; Z = np.concatenate([I[:, [k]] * np.stack([L(E[c]) for c in COL], 1) for k in range(5)], 1)  # each bin has its own size slopes
    V = fe(E, np.c_[E.R, E.R * el, I[:, 1:], Z]); b, C, _ = D.ols(V[:, 0], V[:, 1:], E.cl.to_numpy()); out["same at every size"], out["in proportion to the elasticity"] = pr(b, C, 0), pr(b, C, 1)
    V = fe(E, np.c_[E.R * el, I[:, 1:], Z]); b, C, _ = D.ols(V[:, 0], V[:, 1:], E.cl.to_numpy()); out["in proportion to the elasticity, alone"] = pr(b, C, 0)
    if verbose: print("one model: same at every size mu %+.3f [%+.3f, %+.3f]" % tuple(out["same at every size"]) + " | in proportion to the elasticity lam %+.3f [%+.3f, %+.3f]" % tuple(out["in proportion to the elasticity"]) + " | lam alone %+.3f [%+.3f, %+.3f]" % tuple(out["in proportion to the elasticity, alone"]))
    return out


if __name__ == "__main__":
    res = {}
    if _ARGS[0] == "us":
        for tag, kw in (("main", {}), ("storm over at the peak", dict(over=True)), ("with federal holidays", dict(holidays=True)), ("next 48 h", dict(hours=48))): print("==", tag); res[tag] = us(**kw)
    (RES / f"dm_calendar_{_ARGS[0]}.json").write_text(json.dumps(res, indent=1) + "\n")
