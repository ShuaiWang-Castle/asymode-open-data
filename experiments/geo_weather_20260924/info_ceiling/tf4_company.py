"""Second company (notes/SECOND_COMPANY_SCOPE_20261223_ZH.md): do outages queue there too? Fault records with a start and a restoration time of one
company over many years (Electricity North West, historic unplanned outages since 2000, CC BY 4.0). No forecasting model is involved.

Everything is taken from the first company (tf3_blind.py); what depends on the records (which causes are weather, which equipment storms hit, the usual
number of open faults) follows from fixed rules on counts, never on durations. Rules, on the years analysed:
  storm day       at least 3 times the median number of faults per day of that year
  weather cause   at least 4 times as many per day on storm days as on other days; other cause: less than twice as many (50 faults or more)
  storm-hit kind  kinds of equipment with at least 200 faults, at least 15% of them from weather causes
  usual           median number of open faults on storm-hit equipment in that year, at least 1

usage: python -I tf4_company.py look <csv>            years, missing fields, ranges; no durations against backlog
       python -I tf4_company.py dev <csv>             years up to 2012/13: may be read again and again
       python -I tf4_company.py confirm <csv>         years from 2013/14: read once
       python -I tf4_company.py rehearse              the same code on the development years of the first company, one licence area at a time
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGE_BINS, ci, ppml
from tf3_blind import AGE2, LAST, NORMAL, OVER, backlog, periods, rows

SPLIT = 2013                                                                            # reporting years starting before April 2013: development
NAMES = dict(inc="incident_reference_number", s="incident_date_time", e="restoration_date_time", dur="incident_duration", cml="total_customer_minutes_lost", n="customer_affected", ccat="direct_cause_category", cause="direct_cause",
             mei="main_equipment_involved_1", volt="voltage", site="primary_substation", dist="district_name", yr="incident_reporting_year", xy="geometry", exc="exceptional_event_id")


def read(path):
    head = open(path, encoding="utf-8-sig").readline(); sep = max(";,\t|", key=head.count); d = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str, low_memory=False); key = lambda c: re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_"); have = {key(c): c for c in d.columns}  # noqa: E731
    miss = [v for v in NAMES.values() if v not in have]; print("columns not found:", miss or "none"); d = pd.DataFrame({k: d[have[v]] if v in have else np.nan for k, v in NAMES.items()})
    for c in ("s", "e"): d[c] = pd.to_datetime(d[c], utc=True, errors="coerce", format="mixed").dt.tz_localize(None)
    for c in ("dur", "cml", "n"): d[c] = pd.to_numeric(d[c], errors="coerce")
    v = d.xy.astype(str).str.extractall(r"(-?\d+\.\d+)")[0].unstack().astype(float) if d.xy.notna().any() else pd.DataFrame(index=d.index, columns=[0, 1], dtype=float); v = v.reindex(d.index); a, b = v[0], v[1]; swap = a < 20; d["lat"], d["lon"] = np.where(swap, b, a), np.where(swap, a, b); d["y"] = np.where(d.s.dt.month >= 4, d.s.dt.year, d.s.dt.year - 1)
    return d


def jobs(d):
    """One row per fault: at least one customer, a start, an end after the start; repeated references merged."""
    d = d[(d.n > 0) & d.s.notna() & d.e.notna() & (d.e > d.s)]; g = d.groupby("inc"); j = pd.DataFrame(dict(s=g.s.min(), e=g.e.max(), n=g.n.sum())); f = d.drop_duplicates("inc").set_index("inc")
    for c in ("cause", "mei", "site", "lat", "lon", "y"): j[c] = f[c]
    j["cause"], j["mei"], j["site"] = j.cause.fillna("?").astype(str), j.mei.fillna("?").astype(str), j.site.fillna("?").astype(str); j["area"] = "one"; return j.reset_index(drop=True)


def codes(j):
    day = j.s.dt.floor("D"); n = day.value_counts().sort_index(); n = n.reindex(pd.date_range(n.index[0], n.index[-1]), fill_value=0); y = np.where(n.index.month >= 4, n.index.year, n.index.year - 1); med = n.groupby(y).transform("median"); storm = n >= 3 * med.clip(lower=1); st = storm.reindex(day).to_numpy(); a, b = storm.sum(), (~storm).sum()
    c = j.cause.value_counts(); c = c[c >= 50].index; r = {k: float(((j.cause == k) & st).sum() / a / max(((j.cause == k) & ~st).sum() / b, 1e-9)) for k in c}; w = sorted(k for k in c if r[k] >= 4); o = sorted(k for k in c if r[k] < 2); wx = j.cause.isin(w); k = j.mei.value_counts(); s = wx.groupby(j.mei).mean(); hit = sorted(q for q in k.index if k[q] >= 200 and s[q] >= .15)
    return dict(storm_days=int(a), days=int(a + b), weather=w, other=o, storm_hit=hit, ratio={q: round(v, 2) for q, v in r.items()})


def analyse(j, S, tag, B2=4000):
    if len(S["storm_hit"]) < 2 or not S["weather"]:                                     # an underground network: storms leave no backlog to study
        print(f"{tag}: fewer than two kinds of storm-hit equipment, the test does not apply"); return dict(skipped="fewer than two kinds of storm-hit equipment")
    j = j.reset_index(drop=True); hit, o, w = j.mei.isin(S["storm_hit"]).to_numpy(), j.cause.isin(S["other"]).to_numpy(), j.cause.isin(S["weather"]).to_numpy(); B = backlog(j, hit, ["one"]); T = B["T"]; ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour); yr = np.where(ts.month >= 4, ts.year, ts.year - 1); y0 = np.unique(yr); us = {q: max(float(np.median(B["open"][0, yr == q])), 1.) for q in y0}; usual = np.array([us[q] for q in yr]); X = B["open"] / usual
    L = X >= 2; ep = periods(L); day = ((hod >= 8) & (hod < 20)).astype(int); clock = np.asarray((ts.month - 1) // 3 * 48 + hod + 24 * (ts.dayofweek >= 5)); size = np.digitize(j.n.to_numpy(float), [2, 21, 201]); site = pd.factorize(j.site)[0]; R = dict(faults=len(j), storm_hit=int(hit.sum()), periods=int(ep.max() + 1), years=[int(v) for v in y0], usual=sorted(set(us.values())))
    # Q1 (primary): faults from other causes on storm-hit equipment, chance per hour of being finished, on log(1 + open faults over usual)
    i, t, k, y = rows(B, np.flatnonzero(hit & o)); m = ep[t] >= 0; i, t, k, y = i[m], t[m], k[m], y[m]; g = np.digitize(k + 1, AGE_BINS); code = {v: q for q, v in enumerate(S["storm_hit"])}; cd = j.mei.map(code).fillna(-1).to_numpy().astype(int)[i]
    C = [g == v for v in range(2, len(AGE_BINS) + 1)] + [cd == v for v in range(1, len(code))] + [size[i] == v for v in (1, 2, 3)] + [yr[t] == v for v in y0[1:]]; C = [c.astype(float) for c in C if 20 < c.sum() < len(c) - 20]
    x = np.log1p(np.maximum(B["open"][0, t] - 1, 0) / usual[t]); f = ppml(y, np.column_stack([x] + C), site[i], clock[t], ep[t]); R["Q1"] = dict(coef=ci(f, 0), repairs=f["events"], periods=f["G"], share_above_4x=float((np.expm1(x) >= 4).mean()))
    # Q2: all faults on storm-hit equipment, finished in overloaded hours against what the same faults would show in normal hours
    i, t, k, y = rows(B, np.flatnonzero(hit)); q = X[0, t] <= NORMAL; c = size[i] * 100 + np.digitize(k + 1, AGE2) * 2 + day[t]; ex, ev = np.bincount(c[q], minlength=c.max() + 1), np.bincount(c[q], y[q], minlength=c.max() + 1); h = np.where(ex > 0, ev / np.maximum(ex, 1), ev.sum() / ex.sum()); over = X[0, t] >= OVER
    u, z = np.unique(ep[t][over], return_inverse=True); end, nor = np.bincount(z, y[over]), np.bincount(z, h[c][over]); rng = np.random.default_rng(1); bt = lambda a, b: [(lambda w_: a[w_].sum() / b[w_].sum())(rng.integers(0, len(a), len(a))) for _ in range(B2)]; big = np.arange(len(u)) != int(np.argmax(nor))  # noqa: E731
    R["Q2"] = dict(speed=[float(end.sum() / nor.sum()), *np.quantile(bt(end, nor), [.025, .975]).tolist()], without_the_largest_period=[float(end[big].sum() / max(nor[big].sum(), 1e-9)), *np.quantile(bt(end[big], nor[big]), [.025, .975]).tolist()], periods=int(len(u)), effective_periods=float(nor.sum() ** 2 / (nor ** 2).sum()))
    # S1: new faults from other causes per zone and hour on the zone's own open faults that are more than 3 h old; hours without a weather fault in the
    #     zone from 3 h before to 3 h after; zone x month and calendar-hour effects
    zc = (np.floor(j.lat / .4) * 1000 + np.floor(j.lon / .65)).fillna(-1).to_numpy(); v, n = np.unique(zc, return_counts=True); keep = v[(n >= 500) & (v != -1)]; z = pd.Index(keep).get_indexer(zc); K = len(keep); st = np.floor(B["s"]).astype(int); en = np.maximum(np.minimum(np.ceil(B["e"]).astype(int), st + 1 + LAST), st + 4); d = np.zeros((K, T + 200), np.float32); m = (np.ceil(B["e"]).astype(int) > st + 1) & (z >= 0); np.add.at(d, (z[m], st[m] + 4), 1); np.add.at(d, (z[m], en[m]), -1); old = np.cumsum(d, 1)[:, :T]
    N, W = np.zeros((K, T), np.float32), np.zeros((K, T), np.float32); m = o & (z >= 0) & (st < T); np.add.at(N, (z[m], st[m]), 1); m = w & (z >= 0) & (st < T); np.add.at(W, (z[m], st[m]), 1); cs = np.cumsum(np.pad(W, ((0, 0), (1, 0))), 1); r = np.arange(T); calm = cs[:, np.clip(r + 4, 0, T)] - cs[:, np.clip(r - 3, 0, T)] == 0; hot = calm & (N.sum(0) > 0)
    A, H = np.nonzero(hot); mon = np.asarray(ts.year * 12 + ts.month); lt = np.log1p(old[A, H] / np.maximum(np.median(old, 1), 1)[A]); f = ppml(N[A, H].astype(float), lt[:, None], np.unique(A * 100000 + mon[H], return_inverse=True)[1], H, H // 168); R["S1"] = dict(coef=ci(f, 0), coef90=ci(f, 0, .90), new_faults=f["events"], weeks=f["G"], zones=K)
    # size of the storm: hours open per fault against the number of faults, periods with at least 50 faults on storm-hit equipment
    pe = np.where(st < T, ep[np.minimum(st, T - 1)], -1); dur = np.minimum(B["e"] - B["s"], LAST); m = hit & (pe >= 0); nj, hj = np.bincount(pe[m], minlength=ep.max() + 1), np.bincount(pe[m], dur[m], minlength=ep.max() + 1); q = np.flatnonzero(nj >= 50); lx, ly = np.log(nj[q]), np.log(hj[q] / nj[q]); sl = lambda e: np.polyfit(lx[e], ly[e], 1)[0]; bs = [sl(rng.integers(0, len(q), len(q))) for _ in range(B2)] if len(q) >= 5 else [np.nan]  # noqa: E731
    R["size"] = dict(elasticity=[float(sl(slice(None))) if len(q) >= 5 else None, *(np.nanquantile(bs, [.025, .975]).tolist() if len(q) >= 5 else [None, None])], storms=int(len(q)), largest=[dict(start=str(ts[np.flatnonzero(ep == p)[0]].date()), faults=int(nj[p]), hours_per_fault=round(float(hj[p] / nj[p]), 1)) for p in sorted(q, key=lambda p: -nj[p])[:12]])
    s = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" if v[0] is not None else "-"  # noqa: E731
    print(f"{tag}: faults {R['faults']}, storm-hit {R['storm_hit']}, periods {R['periods']}, usual open {R['usual']}\n   Q1 {s(R['Q1']['coef'])} | repairs {R['Q1']['repairs']:.0f}, effective periods {R['Q1']['periods']:.1f}, above 4x {R['Q1']['share_above_4x']:.0%}\n   Q2 {s(R['Q2']['speed'])}, without the largest {s(R['Q2']['without_the_largest_period'])}, periods {R['Q2']['periods']}, effective {R['Q2']['effective_periods']:.1f}\n   S1 {s(R['S1']['coef'])}, 90% {s(R['S1']['coef90'])}, new faults {R['S1']['new_faults']:.0f}, zones {R['S1']['zones']}\n   size: hours per fault, elasticity {s(R['size']['elasticity'])} over {R['size']['storms']} storms; largest " + ", ".join(f"{v['start']} {v['faults']}/{v['hours_per_fault']}h" for v in R["size"]["largest"][:5]), flush=True); return R


def look(path):
    d = read(path); print(f"{len(d)} rows, {d.inc.nunique()} references; start {d.s.min()} to {d.s.max()}; missing: " + ", ".join(f"{c} {d[c].isna().mean():.1%}" for c in ("s", "e", "n", "cause", "mei", "site", "lat", "exc"))); g = d.groupby("y")
    print(pd.DataFrame(dict(rows=g.size(), no_end=g.e.apply(lambda v: v.isna().mean().round(3)), end_before_start=g.apply(lambda v: float((v.e <= v.s).mean()), include_groups=False).round(3), one_customer=g.n.apply(lambda v: float((v == 1).mean())).round(2), zero=g.n.apply(lambda v: float((v == 0).mean())).round(2), exceptional=g.exc.apply(lambda v: v.notna().sum()))).to_string()); print(d.volt.value_counts().head(12).to_string())


def run(path, which):
    d = read(path); d = d[d.y < SPLIT] if which == "dev" else d[d.y >= SPLIT]; j = jobs(d); S = codes(j); print("weather:", S["weather"], "\nother:", S["other"], "\nstorm-hit:", S["storm_hit"]); f = RES / f"tf4_{which}.json"; assert which == "dev" or not f.exists(), "already read once"; f.write_text(json.dumps(dict(codes=S, **analyse(j, S, which)), indent=1) + "\n")


def rehearse():
    """The first company's development years in the shape of the new file: no damage flag, one start and one end, rules instead of code lists."""
    from tf2_ukpn import COLS, CSV, DEV
    d = pd.read_csv(CSV, encoding="utf-8-sig", low_memory=False); d.columns = COLS; d = d[d.yr.isin(DEV)].copy()
    for c in ("s", "e"): d[c] = pd.to_datetime(d[c], utc=True).dt.tz_localize(None)
    d["n"] = d.n.where(d.reint != "Y", 0); g = d.groupby("inc"); f = d.drop_duplicates("inc").set_index("inc"); j = pd.DataFrame(dict(s=g.s.min(), e=g.e.max(), n=g.n.sum())).join(f[["cause", "mei", "area", "xy"]]); j["cause"], j["mei"] = j.cause.astype(str).str.lstrip("0"), j.mei.astype(str); xy = j.xy.astype(str).str.split(",", expand=True).reindex(columns=[0, 1]); j["lat"], j["lon"] = pd.to_numeric(xy[0], errors="coerce"), pd.to_numeric(xy[1], errors="coerce"); j["site"] = j.xy.fillna("?"); j = j[(j.n > 0) & (j.e > j.s)]; out = {}
    for a in ("EPN", "SPN", "LPN"):
        q = j[j.area == a].assign(area="one"); S = codes(q); print(f"{a}: storm days {S['storm_days']} of {S['days']}; weather {S['weather']}; other {S['other']}; storm-hit {S['storm_hit']}"); out[a] = dict(codes=S, **analyse(q, S, a))
    (RES / "tf4_rehearsal.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"look": lambda: look(a[1]), "dev": lambda: run(a[1], "dev"), "confirm": lambda: run(a[1], "confirm"), "rehearse": rehearse}[a[0]]()
