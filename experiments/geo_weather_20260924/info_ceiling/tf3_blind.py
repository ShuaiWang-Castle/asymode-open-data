"""Blind-year test of the queue on recorded faults (notes/BLIND_YEAR_SCOPE_20261222_ZH.md). UK Power Networks IIS restoration stages, CC BY 4.0.

Everything that could be tuned is fixed on the development years 2021-22 to 2023-24: the storm-hit equipment codes, the usual number of open faults
per licence area, the age, size and time-of-day classes. No forecasting model is involved.

Q1 (primary)  faults the weather did not cause, on storm-hit equipment: chance per hour of being finished, on log(1 + open faults of the same
              licence area and equipment type, over the usual number). Queue: negative.
Q2            how fast faults are finished in overloaded hours (at least 4 x usual), against what the same open faults (age, size, time of day)
              would show in the same year's normal hours (at most 1.5 x usual). Queue: below 1.
S1            new faults the weather did not cause, per licence area and hour, on the area's open faults, in hours without a weather fault within 3 h;
              area x month and calendar-hour effects. Contagion: positive.

usage: python tf3_blind.py codes | dev <year> [...] | blind <file with the permission line>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import AGE_BINS, AGEING, DEV, GAP, LOCK, WEATHER, ci, load, ppml

SPEC = RES / "tf3_spec.json"
AGE2 = np.array([1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72])
LAST, OVER, NORMAL = 120, 4.0, 1.5


def codes():
    """Storm-hit equipment codes and usual open faults per licence area, development years only."""
    j, _ = load(DEV); mei = j.mei.astype(str); w = j.cause.isin(WEATHER).to_numpy(); s = pd.Series(w).groupby(mei.to_numpy()).mean(); n = mei.value_counts(); hit = sorted(k for k in s.index if s[k] >= .15 and n[k] >= 200)
    areas = sorted(j.area.unique()); B = backlog(j, mei.isin(hit).to_numpy(), areas); out = dict(storm_hit=hit, areas=areas, usual=[float(max(np.median(b), 1)) for b in B["open"]], faults=int(len(j)), storm_hit_faults=int(mei.isin(hit).sum()))
    SPEC.write_text(json.dumps(out, indent=1) + "\n"); print(out); return out


def backlog(j, sel, areas):
    t0 = j.s.min().floor("h"); s = ((j.s - t0) / pd.Timedelta(hours=1)).to_numpy(); e = ((j.e - t0) / pd.Timedelta(hours=1)).to_numpy(); T = int(np.ceil(s.max())) + 1; a = j.area.map({v: k for k, v in enumerate(areas)}).to_numpy()
    st = np.floor(s).astype(int) + 1; en = np.minimum(np.ceil(e).astype(int), st + LAST); d = np.zeros((len(areas), T + LAST + 8)); m = sel & (en > st); np.add.at(d, (a[m], st[m]), 1); np.add.at(d, (a[m], en[m]), -1)
    return dict(open=np.cumsum(d, 1)[:, :T], t0=t0, s=s, e=e, T=T, a=a)


def periods(L):
    on = np.flatnonzero(L.any(0)); ep = np.full(L.shape[1], -1); ep[on] = np.concatenate([[0], np.cumsum(np.diff(on) > GAP)]) if len(on) else []; return ep


def rows(B, q, registered=False):
    """One row per fault and full hour it is open (from the first full hour, at most LAST h): fault, hour, age class, finished in this hour. An end exactly on the hour
    belongs to the hour before it. The version that was registered and read on 23 December put it into the hour that follows, in which the fault is no longer among
    the open ones, so the load at these ends was one too low (registered=True; found and corrected on 25 December, both versions in uk_edge.py)."""
    s, e, T = B["s"][q], B["e"][q], B["T"]; last = np.floor(e).astype(int) if registered else np.ceil(e).astype(int) - 1; a = np.floor(s).astype(int) + 1; b = np.minimum(np.minimum(last, a + LAST - 1), T - 1); n = np.maximum(b - a + 1, 0); i = np.repeat(np.arange(len(q)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = a[i] + k
    return q[i], t, k, (t == last[i]).astype(float)


def analyse(years, tag):
    S = json.loads(SPEC.read_text()); j, _ = load(years); cause = j.cause.to_numpy(str); mei = j.mei.astype(str); hit = mei.isin(S["storm_hit"]).to_numpy(); o = np.isin(cause, list(AGEING)); assert set(j.area.unique()) <= set(S["areas"])
    B = backlog(j, hit, S["areas"]); T, usual = B["T"], np.array(S["usual"])[:, None]; X = B["open"] / usual; L = X >= 2; ep = periods(L); ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour); day = ((hod >= 8) & (hod < 20)).astype(int)
    clock = np.asarray((ts.month - 1) // 3 * 48 + hod + 24 * (ts.dayofweek >= 5)); size = np.digitize(j.n.to_numpy(float), [2, 21, 201]); R = dict(years=list(years), faults=int(len(j)), storm_hit=int(hit.sum()), periods=int(ep.max() + 1)); site = pd.factorize(j.xy)[0]
    # Q1: hours in which any area has at least 2 x usual; site and clock effects; errors by period
    i, t, k, y = rows(B, np.flatnonzero(hit & o)); m = ep[t] >= 0; i, t, k, y = i[m], t[m], k[m], y[m]; g = np.digitize(k + 1, AGE_BINS); code = {v: q for q, v in enumerate(S["storm_hit"])}; cd = mei.map(code).fillna(-1).to_numpy().astype(int)[i]
    C = [g == v for v in range(2, len(AGE_BINS) + 1)] + [cd == v for v in range(1, len(code))] + [size[i] == v for v in (1, 2, 3)]; C = [c.astype(float) for c in C if 20 < c.sum() < len(c) - 20]
    x = np.log1p(np.maximum(B["open"][B["a"][i], t] - 1, 0) / usual[B["a"][i], 0]); f = ppml(y, np.column_stack([x] + C), site[i], clock[t], ep[t]); R["Q1"] = dict(coef=ci(f, 0), repairs=f["events"], periods=f["G"], share_above_4x=float((np.expm1(x) >= 4).mean()))
    # Q2: finished against normal, all storm-hit faults
    i, t, k, y = rows(B, np.flatnonzero(hit)); a = B["a"][i]; q = X[a, t] <= NORMAL; c = size[i] * 100 + np.digitize(k + 1, AGE2) * 2 + day[t]; ex, ev = np.bincount(c[q], minlength=c.max() + 1), np.bincount(c[q], y[q], minlength=c.max() + 1); h = np.where(ex > 0, ev / np.maximum(ex, 1), ev.sum() / ex.sum()); over = X[a, t] >= OVER
    e = ep[t]; u, z = np.unique(e[over], return_inverse=True); end, nor = np.bincount(z, y[over]), np.bincount(z, h[c][over]); rng = np.random.default_rng(1); bs = [(lambda w: end[w].sum() / nor[w].sum())(rng.integers(0, len(u), len(u))) for _ in range(4000)]
    ent = np.floor(B["s"]).astype(int); new = float(((X[B["a"], np.minimum(ent, T - 1)] >= OVER) & hit & (np.floor(B["e"]) > ent)).sum()); big = int(np.argmax(nor)); rest = np.arange(len(u)) != big
    bs2 = [(lambda w: end[rest][w].sum() / nor[rest][w].sum())(rng.integers(0, rest.sum(), rest.sum())) for _ in range(4000)] if rest.sum() >= 10 else [np.nan] * 2
    R["Q2"] = dict(speed=[float(end.sum() / nor.sum()), *np.quantile(bs, [.025, .975]).tolist()], without_the_largest_period=[float(end[rest].sum() / max(nor[rest].sum(), 1e-9)), *np.quantile(bs2, [.025, .975]).tolist()], periods=int(len(u)), effective_periods=float(nor.sum() ** 2 / (nor ** 2).sum()), open_fault_hours_without_a_normal_rate=float((ex[c][over] == 0).mean()), recorded_new=new, needed_new=float(new - end.sum() + nor.sum()))
    # S1: new faults the weather did not cause, per area and hour, on the area's open faults that are more than 3 h old; hours without a weather
    #     fault in the area from 3 h before to 3 h after (the damage side can only be read there: simulations in the first registration)
    w = np.isin(cause, list(WEATHER)); st = ent + 1; en = np.maximum(np.minimum(np.ceil(B["e"]).astype(int), st + LAST), st + 3); d = np.zeros((3, T + 200)); m = np.ceil(B["e"]).astype(int) > st; np.add.at(d, (B["a"][m], st[m] + 3), 1); np.add.at(d, (B["a"][m], en[m]), -1); old = np.cumsum(d, 1)[:, :T]
    N, W = np.zeros((3, T)), np.zeros((3, T)); m = o & (ent < T); np.add.at(N, (B["a"][m], ent[m]), 1); m = w & (ent < T); np.add.at(W, (B["a"][m], ent[m]), 1); cs = np.cumsum(np.pad(W, ((0, 0), (1, 0))), 1); u = np.arange(T); near = cs[:, np.clip(u + 4, 0, T)] - cs[:, np.clip(u - 3, 0, T)]
    lt = np.log1p(old / np.maximum(np.median(old, 1), 1)[:, None]); mon = np.asarray((ts.year - 2021) * 12 + ts.month); R["S1"] = {}
    for nm, keep in (("calm hours", near == 0), ("all hours (shared weather included, description only)", np.ones((3, T), bool))):
        A, H = np.nonzero(keep); f = ppml(N[A, H], lt[A, H][:, None], np.unique(A * 100 + mon[H], return_inverse=True)[1], H, H // 168); R["S1"][nm] = dict(coef=ci(f, 0), coef90=ci(f, 0, .90), new_faults=f["events"], weeks=f["G"])
    s = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    print(f"{tag}: faults {R['faults']}, storm-hit {R['storm_hit']}, periods {R['periods']}\n   Q1 repair speed on own backlog {s(R['Q1']['coef'])} | repairs {R['Q1']['repairs']:.0f}, effective periods {R['Q1']['periods']:.1f}\n   Q2 speed in overload against normal {s(R['Q2']['speed'])}, without the largest period {s(R['Q2']['without_the_largest_period'])} | periods {R['Q2']['periods']}, effective {R['Q2']['effective_periods']:.1f}, no normal rate for {R['Q2']['open_fault_hours_without_a_normal_rate']:.1%} | new faults recorded {R['Q2']['recorded_new']:.0f}, needed without a queue {R['Q2']['needed_new']:.0f}" + "".join(f"\n   S1 new faults on own backlog, {k}: {s(v['coef'])}, 90% {s(v['coef90'])} | new faults {v['new_faults']:.0f}" for k, v in R["S1"].items()), flush=True); return R


def main(a):
    if a[0] == "codes":
        codes(); return
    if a[0] == "dev":
        years = tuple(a[1:]); assert years and set(years) <= set(DEV); tag = "+".join(years); (RES / f"tf3_dev_{'_'.join(years)}.json").write_text(json.dumps(analyse(years, tag), indent=1) + "\n"); return
    assert a[0] == "blind" and "the blind year may be read once" in Path(a[1]).read_text(), "no permission recorded"
    out = RES / "tf3_blind.json"; assert not out.exists(), "already read once"; out.write_text(json.dumps(analyse(LOCK, "blind year"), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
