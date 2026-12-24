"""Does the load slow repair once the weather of the hour is in the regression? (descriptive; notes/BLIND_YEAR_SCOPE_20261222_ZH.md, last section)

    python uk_weather.py     -> results/v1/info_ceiling/uk_weather.json

The registered regression Q1 of tf3_blind.py (faults that the weather did not cause, storm-hit equipment: hourly chance of being finished on the log
backlog of the area; site, clock, age, size and equipment effects; errors by overload period, a run of hours in which at least one area is loaded), on
the development years, on the year that was read once on 23 December, and on all four: as registered, with the numbers of new weather faults in the area
within 3, 6 and 12 hours before and after as covariates, and in calm hours only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGE_BINS, AGEING, DEV, LOCK, WEATHER, ci, load, ppml
from tf3_blind import SPEC, backlog, periods, rows


def one(years):
    S = json.loads(SPEC.read_text()); j, _ = load(years); cause = j.cause.to_numpy(str); mei = j.mei.astype(str); hit = mei.isin(S["storm_hit"]).to_numpy(); o, w = np.isin(cause, list(AGEING)), np.isin(cause, list(WEATHER))
    B = backlog(j, hit, S["areas"]); T, usual = B["T"], np.array(S["usual"])[:, None]; ep = periods(B["open"] / usual >= 2); ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); clock = np.asarray((ts.month - 1) // 3 * 48 + np.asarray(ts.hour) + 24 * (ts.dayofweek >= 5)); size = np.digitize(j.n.to_numpy(float), [2, 21, 201]); site = pd.factorize(j.xy)[0]
    N = np.zeros((len(S["areas"]), T)); np.add.at(N, (B["a"][w], np.minimum(np.floor(B["s"][w]).astype(int), T - 1)), 1); C = np.cumsum(np.pad(N, ((0, 0), (1, 0))), 1); h = np.arange(T); near = lambda k: C[:, np.clip(h + k + 1, 0, T)] - C[:, np.clip(h - k, 0, T)]  # noqa: E731
    i, t, k, y = rows(B, np.flatnonzero(hit & o)); m = ep[t] >= 0; i, t, k, y = i[m], t[m], k[m], y[m]; g = np.digitize(k + 1, AGE_BINS); code = {v: q for q, v in enumerate(S["storm_hit"])}; cd = mei.map(code).fillna(-1).to_numpy().astype(int)[i]; a = B["a"][i]
    D = [g == v for v in range(2, len(AGE_BINS) + 1)] + [cd == v for v in range(1, len(code))] + [size[i] == v for v in (1, 2, 3)]; x = np.log1p(np.maximum(B["open"][a, t] - 1, 0) / usual[a, 0])
    def fit(keep, extra=()): K = [c[keep].astype(float) for c in D]; K = [c for c in K if 20 < c.sum() < len(c) - 20]; return ppml(y[keep], np.column_stack([x[keep], *[e[keep] for e in extra]] + K), site[i[keep]], clock[t[keep]], ep[t[keep]])
    every = np.ones(len(y), bool); f = fit(every); R = dict(years=list(years), registered=dict(slope=ci(f, 0), repairs=f["events"], periods=f["G"])); W = [np.log1p(near(c)[a, t]) for c in (3, 6, 12)]; f = fit(every, W); R["with the weather faults of 3, 6 and 12 hours"] = dict(slope=ci(f, 0), weather=[ci(f, q) for q in (1, 2, 3)])
    for c in (3, 6, 12, 24):
        keep = near(c)[a, t] == 0
        if y[keep].sum() < 150: R[f"calm, {c} h"] = dict(repairs=float(y[keep].sum())); continue
        f = fit(keep); R[f"calm, {c} h"] = dict(slope=ci(f, 0), repairs=f["events"], periods=f["G"], largest_load=float(np.expm1(x[keep]).max()), share_above_4x=float((np.expm1(x[keep]) >= 4).mean()))
    return R


if __name__ == "__main__":
    O = {nm: one(y) for nm, y in (("development years", DEV), ("the year read on 23 December", LOCK), ("four years", (*DEV, *LOCK)))}; s = lambda v: "%+.3f [%+.3f, %+.3f]" % tuple(v)  # noqa: E731
    old, blind = json.loads((RES / "dm_calm.json").read_text()), json.loads((RES / "tf3_blind.json").read_text()); assert np.allclose(O["development years"]["registered"]["slope"], old["all overloaded hours"]["slope"]) and np.allclose(O["the year read on 23 December"]["registered"]["slope"], blind["Q1"]["coef"])
    (RES / "uk_weather.json").write_text(json.dumps(O, indent=1) + "\n")
    for nm, R in O.items():
        print(nm)
        for k, v in R.items():
            if k != "years": print("   %-46s" % k, s(v["slope"]) if "slope" in v else "too few", "| repairs %.0f" % v["repairs"] if "repairs" in v else "| weather " + ", ".join(s(q) for q in v["weather"]), "| periods %.1f, largest load %.0f" % (v["periods"], v["largest_load"]) if "largest_load" in v else "")
