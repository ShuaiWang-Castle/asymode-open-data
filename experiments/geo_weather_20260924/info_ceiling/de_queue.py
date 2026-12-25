"""Does the load slow repair, and does it bring new faults? The same question as in tf3_blind.py (one UK company), on the single outage records of the German network operators
(de_records.py): anonymous operator, start, minutes, cause, voltage. No equipment, no place, no crews are recorded.

Unit: an operator in a year with at least 100 unplanned faults. Load of a fault in an hour: the operator's other open faults, without those that started within an hour of it (parts of
one incident). Other causes: third parties (excavators, vehicles, animals) and the operator's own responsibility; weather: atmospheric causes and force majeure.
  slow   chance per hour that a weather fault is finished, on log(1 + load), in hours without a new weather fault at the operator within three hours before and after (so the fault itself
         is older than that); operator-year, season x hour x weekend, age, voltage and extent effects; errors by calendar week
  new    new faults from other causes per operator and hour on log(1 + open faults older than three hours); hours without a new weather fault at the operator within three hours;
         operator-year x month and calendar-hour effects; errors by calendar week
  other  as slow, for faults from other causes, all hours, with the new weather faults of 3, 6 and 12 hours before and after as further regressors
  report: weather faults in all hours and inside one storm (operator x week effects), other causes by voltage, by cause, in calm hours and without the weather terms, classes of load, hours per
          fault against the number of faults of the day

usage: python de_queue.py dev | confirm          (2013-2016, again and again | 2017-2024, once)"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import tf2_ukpn as U
from de_records import OUT
from probe import RES
from tf2_ukpn import AGE_BINS, Absorb, ci, ppml

LAST, LEAST, SIB = 120, 100, 1.0
YEARS = dict(dev=range(2013, 2017), confirm=range(2017, 2025))
EDGES, LAB = np.array([1, 3, 9, 33]), ("1-2", "3-8", "9-32", "over 32")


def year(y):
    """one year: faults of the operators with at least LEAST unplanned faults, open counts by hour, everything inside the year"""
    q = np.load(OUT / f"{y}.npz"); u = ~q["planned"] & (q["minutes"] > 0); op = q["op"][u]; keep = np.flatnonzero(np.bincount(op) >= LEAST); k = np.isin(op, keep); t0 = np.datetime64(f"{y}-01-01T00:00"); T = int((np.datetime64(f"{y + 1}-01-01T00:00") - t0).astype(float) / 60)
    s = (q["start"][u][k] - t0).astype(float) / 60; m = q["minutes"][u][k].astype(float) / 60; a = np.searchsorted(keep, op[k]); o = np.lexsort((s, a)); c = q["cause"][u][k][o]; e = q["extent"][u][k][o]; z = dict(a=a[o], s=s[o], e=(s + m)[o], third=c == "third party", own=c == "operator", wx=np.isin(c, ["weather", "force majeure"]), mv=q["level"][u][k][o][:, 3] == 0, size=np.digitize(e[:, 2], [2, 11, 51]), K=len(keep), T=T, y=y)
    z["other"] = z["third"] | z["own"]; ts = pd.Timestamp(t0) + pd.to_timedelta(np.arange(T), unit="h"); z["clock"] = np.asarray((ts.month - 1) // 3 * 48 + ts.hour + 24 * (ts.dayofweek >= 5)); z["month"] = np.asarray(ts.month) - 1; z["week"] = (np.arange(T) + int((t0 - np.datetime64("2013-01-01T00:00")).astype(float) / 60)) // 168
    N = np.zeros((z["K"], T), np.float32); np.add.at(N, (z["a"][z["wx"]], np.minimum(np.floor(z["s"][z["wx"]]).astype(int), T - 1)), 1); C = np.cumsum(np.pad(N, ((0, 0), (1, 0))), 1); h = np.arange(T); z["near"] = {w: C[:, np.clip(h + w + 1, 0, T)] - C[:, np.clip(h - w, 0, T)] for w in (3, 6, 12)}; return z


def opened(z, m, lag=0):
    st = np.floor(z["s"][m]).astype(int) + 1; en = np.minimum(np.ceil(z["e"][m]).astype(int), st + LAST); st = st + lag; d = np.zeros((z["K"], z["T"] + 2 * LAST), np.float32); k = en > st; a = z["a"][m][k]; np.add.at(d, (a, st[k]), 1); np.add.at(d, (a, en[k]), -1); return np.cumsum(d, 1)[:, :z["T"]]


def rows(z, q):
    """one row per fault and full hour it is open; an end exactly on the hour belongs to the hour before it, as in opened"""
    s, e = z["s"][q], z["e"][q]; last = np.ceil(e).astype(int) - 1; a = np.floor(s).astype(int) + 1; b = np.minimum(np.minimum(last, a + LAST - 1), z["T"] - 1); n = np.maximum(b - a + 1, 0); i = np.repeat(np.arange(len(q)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); t = a[i] + k; return q[i], t, k, (t == last[i]).astype(float)


def siblings(z, i, t):
    """other faults of the operator that started within SIB hours of fault i and are open at the start of hour t (faults are sorted by operator and start)"""
    out = np.zeros(len(i), np.int32); s, a = z["s"], z["a"]; en = np.minimum(np.ceil(z["e"]), np.floor(s) + 1 + LAST)
    for step in (1, -1):
        k, live = i + step, np.ones(len(i), bool)
        while True:
            ok = live & (k >= 0) & (k < len(s)); ok[ok] &= (a[k[ok]] == a[i[ok]]) & (np.abs(s[k[ok]] - s[i[ok]]) <= SIB)
            if not ok.any(): break
            out[ok] += (np.floor(s[k[ok]]) + 1 <= t[ok]) & (en[k[ok]] > t[ok]); live, k = ok, k + step
    return out


def repairs(Z, which):
    """fault-hours of all years for one kind of fault"""
    R = {k: [] for k in ("y", "load", "unit", "clock", "week", "age", "mv", "size", "w3", "w6", "w12", "third")}; base = 0
    for z in Z:
        i, t, k, y = rows(z, np.flatnonzero(z[which])); a = z["a"][i]; O = opened(z, np.ones(len(z["s"]), bool)); n = np.maximum(O[a, t] - 1, 0); r = siblings(z, i, t)
        for q, v in dict(y=y, load=np.maximum(n - r, 0), unit=base + a, clock=z["clock"][t], week=z["week"][t], age=np.digitize(k + 1, AGE_BINS), mv=z["mv"][i], size=z["size"][i], w3=z["near"][3][a, t], w6=z["near"][6][a, t], w12=z["near"][12][a, t], third=z["third"][i]).items(): R[q].append(v)
        base += z["K"]
    return {k: np.concatenate(v) for k, v in R.items()}


def slope(R, keep=None, weather=True, classes=False, storm=False):
    """storm: effects of operator and calendar week instead of operator and year, cells with at least ten fault-hours"""
    keep = np.ones(len(R["y"]), bool) if keep is None else keep.copy()
    if storm: g = np.unique(R["unit"].astype(np.int64)[keep] * 10000 + R["week"][keep], return_inverse=True)[1]; big = np.bincount(g)[g] >= 10; keep[np.flatnonzero(keep)[~big]] = False
    r = {k: v[keep] for k, v in R.items()}; r["unit"] = np.unique(r["unit"].astype(np.int64) * 10000 + r["week"] if storm else r["unit"], return_inverse=True)[1]; D = [r["age"] == v for v in range(2, len(AGE_BINS) + 1)] + [r["mv"]] + [r["size"] == v for v in (1, 2, 3)]; D = [d.astype(float) for d in D if 20 < d.sum() < len(d) - 20]; w = [np.log1p(r[k]) for k in ("w3", "w6", "w12")] if weather else []
    if classes: c = np.digitize(r["load"], EDGES); X = [(c == v).astype(float) for v in range(1, 5)]
    else: X = [np.log1p(r["load"])]
    f = ppml(r["y"], np.column_stack(X + w + D), r["unit"], r["clock"], r["week"])
    if classes: return {LAB[v]: dict(chance=[float(np.exp(q)) for q in ci(f, v)], repairs=float((X[v] * r["y"]).sum())) for v in range(4)}
    return dict(slope=ci(f, 0), repairs=f["events"], weeks=f["G"], largest_load=float(r["load"].max()), share_above_4=float((r["load"] > 4).mean()))


class Blocks:
    """The same demeaning as Absorb, one connected block of cells and hours at a time: here a cell is an operator and a month, so every calendar month is a problem of its own. With eight
    years the one dense table of all cells and hours would need 4 GB; the estimates are the same (checked on the development years)."""

    def __init__(self, w, a, h, nA, nH):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        k = connected_components(coo_matrix((np.ones(len(a), np.float32), (a, nA + h)), (nA + nH, nA + nH)), directed=False)[1][a]; o = np.argsort(k, kind="stable"); self.P = []
        for q in np.split(o, np.flatnonzero(np.diff(k[o])) + 1): ua, ia = np.unique(a[q], return_inverse=True); uh, ih = np.unique(h[q], return_inverse=True); self.P.append((q, Absorb(w[q], ia, ih, len(ua), len(uh))))

    def __call__(self, V):
        out = np.empty_like(V)
        for q, f in self.P: out[q] = f(V[q])
        return out


def damage(Z, which):
    y, x, cell, hour, week, base, bh = [], [], [], [], [], 0, 0
    for z in Z:
        O = opened(z, np.ones(len(z["s"]), bool), 3); N = np.zeros((z["K"], z["T"]), np.float32); m = z[which]; np.add.at(N, (z["a"][m], np.minimum(np.floor(z["s"][m]).astype(int), z["T"] - 1)), 1); A, H = np.nonzero(z["near"][3] == 0)
        y.append(N[A, H]); x.append(np.log1p(O[A, H])); cell.append(base + A * 12 + z["month"][H]); hour.append(bh + H); week.append(z["week"][H]); base += 12 * z["K"]; bh += z["T"]
    y, x, cell, hour, week = (np.concatenate(v) for v in (y, x, cell, hour, week)); U.Absorb = Blocks
    try: f = ppml(y.astype(float), x[:, None], cell, hour, week)
    finally: U.Absorb = Absorb
    return dict(slope90=ci(f, 0, .9), slope95=ci(f, 0), new_faults=f["events"], hours_with_3_or_more_open=int((np.expm1(x) >= 2.5).sum()), largest_load=float(np.expm1(x).max()))


def days(Z):
    """hours per fault against the number of unplanned faults of the day (days with at least five faults and 1.5 times the operator's daily mean), operator-year effects, errors by week"""
    G = {k: [] for k in ("unit", "n", "h", "ho", "wk", "nw", "no")}; base = 0
    for z in Z:
        d = np.floor(z["s"] / 24).astype(int); D = z["T"] // 24; key = z["a"] * D + d; dur = np.minimum(z["e"] - z["s"], LAST); n = np.bincount(key, minlength=z["K"] * D).astype(float); H = np.bincount(key, dur, z["K"] * D); m = z["other"]; no, Ho = np.bincount(key[m], minlength=z["K"] * D), np.bincount(key[m], dur[m], z["K"] * D); mean = n.reshape(z["K"], D).mean(1).repeat(D); q = np.flatnonzero((n >= 5) & (n >= 1.5 * mean))
        for k, v in dict(unit=base + q // D, n=n[q], h=H[q] / n[q], ho=np.where(no[q] > 0, Ho[q] / np.maximum(no[q], 1), np.nan), wk=z["week"][np.minimum(q % D * 24, z["T"] - 1)], no=no[q], nw=n[q] - no[q]).items(): G[k].append(v)
        base += z["K"]
    G = {k: np.concatenate(v) for k, v in G.items()}
    def el(y, keep):
        u, a = np.unique(G["unit"][keep], return_inverse=True); x, v = np.log(G["n"][keep]), np.log(y[keep]); de = lambda q: q - (np.bincount(a, q) / np.bincount(a))[a]; x, v = de(x), de(v); b = (x @ v) / (x @ x); w, c = np.unique(G["wk"][keep], return_inverse=True); s = np.bincount(c, x * (v - b * x)); se = np.sqrt((s ** 2).sum()) / (x @ x) * np.sqrt(len(w) / (len(w) - 1)); return dict(elasticity=[float(b), float(b - 1.96 * se), float(b + 1.96 * se)], days=int(keep.sum()), largest=float(G["n"][keep].max()))  # noqa: E731
    return dict(all_faults=el(G["h"], G["h"] > 0), faults_from_other_causes=el(np.nan_to_num(G["ho"]), np.nan_to_num(G["ho"]) > 0))


def run(which):
    f = RES / f"de_queue_{which}.json"; assert which == "dev" or not f.exists(), "the confirmation years are read once"; Z = [year(y) for y in YEARS[which]]; O = dict(years=list(YEARS[which]), operator_years=int(sum(z["K"] for z in Z)), faults=int(sum(len(z["s"]) for z in Z)), other_causes=int(sum(z["other"].sum() for z in Z)), third_parties=int(sum(z["third"].sum() for z in Z)), weather=int(sum(z["wx"].sum() for z in Z)))
    W = repairs(Z, "wx"); c = W["w3"] == 0; O["slow"] = slope(W, c, weather=False); O["weather faults, all hours"] = slope(W); O["one storm, all hours"] = slope(W, storm=True); O["one storm, calm hours"] = slope(W, c, weather=False, storm=True); O["classes, weather faults"] = slope(W, classes=True); O["days"] = days(Z); show(O, 1)
    R = repairs(Z, "other"); O["other"] = slope(R); O["other, calm for 12 h"] = slope(R, R["w12"] == 0, weather=False); O["other, without the weather terms"] = slope(R, weather=False); O["third parties"] = slope(R, R["third"]); O["operator"] = slope(R, ~R["third"]); O["medium voltage"], O["low voltage"] = slope(R, R["mv"]), slope(R, ~R["mv"]); O["classes, other causes"] = slope(R, classes=True); show(O, 2)
    O["new"] = damage(Z, "other"); O["new, third parties"], O["new, operator"] = damage(Z, "third"), damage(Z, "own"); show(O, 3)
    if which == "confirm": a, b = bool(O["slow"]["slope"][2] < 0), bool(O["new"]["slope90"][2] < .10); O["readings"] = dict(primary=a and b, slow=a, new=b, other=bool(O["other"]["slope"][2] < -.05)); print(O["readings"])
    f.write_text(json.dumps(O, indent=1) + "\n")


def show(O, part):
    s = lambda v: "%+.3f [%+.3f, %+.3f]" % tuple(v)  # noqa: E731
    if part == 1: print({k: O[k] for k in ("operator_years", "faults", "other_causes", "third_parties", "weather")})
    for k in (("slow", "weather faults, all hours", "one storm, all hours", "one storm, calm hours") if part == 1 else ("other", "other, calm for 12 h", "other, without the weather terms", "third parties", "operator", "medium voltage", "low voltage") if part == 2 else ()): v = O[k]; print("  %-34s" % k, s(v["slope"]), "| repairs %.0f, weeks %.0f, largest load %.0f, share above 4: %.3f" % (v["repairs"], v["weeks"], v["largest_load"], v["share_above_4"]))  # noqa: E702
    if part == 1: print("   days:", {k: (s(v["elasticity"]), v["days"], v["largest"]) for k, v in O["days"].items()})
    if part in (1, 2): v = O["classes, weather faults" if part == 1 else "classes, other causes"]; print("   ", " ".join("%s: %.2f [%.2f, %.2f] n=%.0f |" % (k, *q["chance"], q["repairs"]) for k, q in v.items()))  # noqa: E702
    if part == 3: print("  new faults (90%%) %s, %.0f of them, operator-hours with 3 or more open %d; third parties (90%%) %s, operator (90%%) %s" % (s(O["new"]["slope90"]), O["new"]["new_faults"], O["new"]["hours_with_3_or_more_open"], s(O["new, third parties"]["slope90"]), s(O["new, operator"]["slope90"])))
    sys.stdout.flush()


if __name__ == "__main__": run(sys.argv[1])
