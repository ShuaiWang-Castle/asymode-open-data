"""Crews that leave for a storm far away: the same weather and the same damage at home, fewer crews.

After a large storm, utilities a thousand kilometres away and more send crews to it. Neither its weather nor the grid reaches that far. If outages queue for
crews, an ordinary outage at home lasts longer while the crews are away; in a contagion model, or if larger storms are only harder to repair, nothing changes.
far   = largest daily mean of customers out (millions) in counties more than 1,000 km away, over the 10 days up to the county's own peak
later = the same over days 15 to 25 after it (crews have not left yet): placebo
Hours out after the peak as in dm_value.py; own peak and four rings within 600 km, county and clock effects; errors by calendar fortnight, because far storms
hit the whole country at the same time.

2018-2025: hours inside the windows of the designed panel stay out, as in the step table; far uses the remaining hours only.

usage: python dm_far_crews.py build <year> [...] | dev
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import pandas as pd

import dm_value as D
from congestion_border import BSTEPS
from congestion_replication import T_ABS0, county_table, haversine, load_span, panel_windows
from congestion_structure import EVIDENCE_CACHE
from dm_utility import fast_demean
from probe import RES

COL = ["own", "b0", "b1", "b2", "b3"]; DAY0 = pd.Timestamp("2014-01-01"); L = lambda v: np.log(np.maximum(v, .01))  # noqa: E731


def build(y):
    """Mean customers out per county and day; quarter hours in which fewer than five counties report, or inside a panel window, are left out."""
    fips, la, lo, cust = county_table(); col = {f: k for k, f in enumerate(fips)}; t0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01"); df = load_span(t0, t1); q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy(); n = int((t1 - t0) / pd.Timedelta(minutes=15)); ran = np.bincount(q, minlength=n)[:n] >= 5
    if y >= 2018:
        ts = t0 + pd.to_timedelta(np.arange(n) * 15, unit="min")
        for a, b in panel_windows(): ran &= ~((ts >= a) & (ts <= b))
    j = df.fips.map(col); ok = j.notna().to_numpy() & ran[q]; j, q, v = j[ok].astype(int).to_numpy(), q[ok], df.customers_out.to_numpy(float)[ok]; v = np.minimum(v, np.nan_to_num(cust[j], nan=0.0)); nd = n // 96; S = np.zeros((len(fips), nd)); np.add.at(S, (j, q // 96), v); m = ran.reshape(nd, 96).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"): S = np.where(m[None] >= 24, S / m[None], np.nan)
    np.save(EVIDENCE_CACHE / f"daily_out_{y}.npy", S.astype(np.float32)); print(y, f"days {nd}, usable {(m >= 24).sum()}, largest day {np.nansum(S, 0).max() / 1e6:.2f} million out, median {np.nanmedian(np.nansum(S, 0)[m >= 24]) / 1e6:.2f}", flush=True)


def far(years, near=1000.0, upto=1e9):
    """Customers out beyond `near` km, per county and day since DAY0 (millions); NaN where the day is not usable."""
    fips, la, lo, cust = county_table(); W = haversine(la, lo, la, lo); W = ((W > near) & (W <= upto)).astype(np.float32); n = int((pd.Timestamp("2026-01-01") - DAY0) / pd.Timedelta(days=1)); F = np.full((len(fips), n), np.nan, np.float32)
    for y in years: S = np.load(EVIDENCE_CACHE / f"daily_out_{y}.npy"); d0 = int((pd.Timestamp(f"{y}-01-01") - DAY0) / pd.Timedelta(days=1)); bad = np.isnan(S).all(0); F[:, d0:d0 + S.shape[1]] = np.where(bad[None], np.nan, W @ np.nan_to_num(S) / 1e6)
    return F


def window(F, c, d, a, b):
    """Largest value over days d + a .. d + b; NaN if fewer than 3 of them are usable."""
    V = np.stack([F[c, np.clip(d + k, 0, F.shape[1] - 1)] for k in range(a, b + 1)]); n = np.isfinite(V).sum(0); return np.where(n >= 3, np.nanmax(np.where(np.isfinite(V), V, -1), 0), np.nan)


def outages(src, F, over=False):
    D.SRC[0] = src; E = D.episodes(over=over); d = ((T_ABS0 - DAY0).days + E.t.to_numpy() // 24).astype(int); c = E.cty.to_numpy(); E["far"], E["later"], E["day"] = window(F, c, d, -10, 0), window(F, c, d, 15, 25), d; ts = T_ABS0 + pd.to_timedelta(E.t, unit="h"); E["month"], E["year"] = ts.dt.month.to_numpy(), ts.dt.year.to_numpy(); return E


def fit(S, X, fe, cl):
    """Coefficients of X with effects of the listed groups, errors by cl."""
    G = [np.unique(g, return_inverse=True)[1] for g in fe]; V = fast_demean(np.c_[np.log(S.H.to_numpy()), X], G, None, 1e-7); b, C, _ = D.ols(V[:, 0], V[:, 1:], cl); s = np.sqrt(np.diag(C)); return [[float(x), float(x - 1.96 * e), float(x + 1.96 * e)] for x, e in zip(b, s)]


def dev():
    """2018-2025. For 2014-2017 only the number of exposed outages is counted; their hours are not read."""
    F = far(range(2018, 2026)); st = np.array([f[:2] for f in county_table()[0]]); E = outages(BSTEPS, F); E = E[E.far.notna()]; E = E[E.groupby("cty").cty.transform("size") > 1].reset_index(drop=True); cl = (E.day // 14).to_numpy(); Z = np.stack([L(E[c]) for c in COL], 1); sm = np.char.add(st[E.cty], E.month.astype(str).to_numpy().astype(str)); b = np.digitize(E.far, [.25, .5, 1, 2]); lg = lambda v: np.log2(np.maximum(v, .1)); fe = [E.cty, E.clock, sm, E.year]; sh = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"; R = dict(outages=len(E), fortnights=int(len(np.unique(cl))))  # noqa: E731
    v = fit(E, np.c_[np.eye(5)[b][:, 1:], Z], fe, cl); R["by millions out beyond 1,000 km, against < 0.25"] = {k: dict(longer=x, outages=int((b == q + 1).sum()), fortnights=int(len(np.unique(cl[b == q + 1])))) for q, (k, x) in enumerate(zip(("0.25-0.5", "0.5-1", "1-2", "> 2"), v))}; R["per doubling"] = fit(E, np.c_[lg(E.far), Z], fe, cl)[0]
    k = E.later.notna().to_numpy(); v = fit(E[k], np.c_[lg(E.far[k]), lg(E.later[k]), Z[k]], [x[k] for x in fe], cl[k]); R["per doubling, with later outages as placebo"] = dict(far=v[0], later=v[1]); O = outages(D.OLD, far(range(2014, 2018))); R["2014-2017, exposure only"] = {f"> {m} million": dict(outages=int((O.far > m).sum()), fortnights=int(len(np.unique(O.day[O.far > m] // 14)))) for m in (1, 2)}
    print(f"{R['outages']} outages, {R['fortnights']} fortnights | longer at home, by millions out beyond 1,000 km: " + " | ".join(f"{k} {sh(x['longer'])} ({x['outages']}, {x['fortnights']})" for k, x in R["by millions out beyond 1,000 km, against < 0.25"].items()) + f" | per doubling {sh(R['per doubling'])}; with placebo: far {sh(v[0])}, later {sh(v[1])} | 2014-2017 exposure {R['2014-2017, exposure only']}"); (RES / "dm_far_crews.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[0] == "build":
        for y in map(int, _ARGS[1:]): build(y)
    else: dev()
