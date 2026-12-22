"""Data mining for the design on the public US panel (exploratory; the used county-events of the design panel only).
Hourly outage share, hours -72 .. 143 around the origin. Work hours, shape of the restoration curve, how customer-hours grow with damage.

usage: python dm_panel.py clock | shape | convex
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from probe import RES, ROOT

RNG = np.random.default_rng(20261221)
z = np.load(ROOT / "data" / "interim" / "panel_v1" / "features_v1D.npz", allow_pickle=False)
U = z["used"].astype(bool); Y = z["y_full"][U].astype(float); OB = z["obs_full"][U].astype(bool); W = z["w"][U].astype(float); FIPS = z["fips"][U].astype(str); FAM = z["family"][U].astype(str); SYS = z["system"][U].astype(str)
REG = z["regime"][U].astype(str); CUST = z["cust"][U].astype(float); ORG = pd.to_datetime(z["origin"][U].astype(str)); Y[~OB] = np.nan
st = pd.read_parquet(ROOT / "data" / "interim" / "panel_v1" / "county_statics_v1.parquet"); st["fips"] = st.fips.astype(str).str.zfill(5); LON = st.set_index("fips").lon.reindex(FIPS).to_numpy(float)
HR = ((ORG.hour.to_numpy()[:, None] + (np.arange(216) - 72)[None] + LON[:, None] / 15) % 24)          # local solar hour at the start of each hour
PK = np.nanmax(np.where(np.isfinite(Y), Y, -1), 1); TP = np.nanargmax(np.where(np.isfinite(Y), Y, -1), 1)


def fam_boot(f, B=400):
    u = np.unique(FAM); ix = {k: np.flatnonzero(FAM == k) for k in u}; return np.quantile([f(np.concatenate([ix[k] for k in RNG.choice(u, len(u))])) for _ in range(B)], [.025, .975])


def clock():
    """Restoration per customer out and new outages by local hour, standardised by hours since the peak; per-family sums, so the bootstrap is cheap."""
    out = {}; d = np.diff(Y, axis=1); p = Y[:, :-1]; age = np.arange(215)[None] - TP[:, None]; hb = np.floor(HR[:, :-1]).astype(int) % 24; ab = np.digitize(age, [0, 6, 12, 24, 48, 96]); fu, fi = np.unique(FAM, return_inverse=True)
    key = (fi[:, None] * 7 + ab) * 24 + hb; size = len(fu) * 7 * 24; add = lambda v: np.bincount(key.ravel(), (v * W[:, None]).ravel(), size).reshape(len(fu), 7, 24)  # noqa: E731
    def prof(n, m):
        r = n.sum(-1, keepdims=True) / np.maximum(m.sum(-1, keepdims=True), 1e-300); return n.sum(-2) / np.maximum((m * r).sum(-2), 1e-300)
    dayn = lambda v: v[..., 8:20].mean(-1) / np.concatenate([v[..., 22:], v[..., :6]], -1).mean(-1)  # noqa: E731
    draws = np.array([np.bincount(RNG.integers(0, len(fu), len(fu)), minlength=len(fu)) for _ in range(1000)], float)
    for nm, lo, hi in (("peak 2-10%", .02, .10), ("peak 10-25%", .10, .25), ("peak >= 25%", .25, 1.01), ("all peaks >= 2%", .02, 1.01)):
        row = ((PK >= lo) & (PK < hi))[:, None]; fin = np.isfinite(d) & row; good = fin & (p >= .005) & (age >= 0); T = {k: (add(np.where(g, v, 0)), add(np.where(g, m, 0))) for k, g, v, m in (("restoration", good, np.maximum(-d, 0), p), ("damage", fin, np.maximum(d, 0), np.ones_like(d)))}; out[nm] = dict(n=int(row.sum()))
        for k, (n, m) in T.items():
            v = prof(n.sum(0), m.sum(0)); B = dayn(prof(np.einsum("bf,fah->bah", draws, n), np.einsum("bf,fah->bah", draws, m))); ci = np.quantile(B, [.025, .975]); out[nm][k] = dict(profile=v.tolist(), day_night=[float(dayn(v)), *map(float, ci)])
            print(f"{nm:16s} ({row.sum()} county-events) {k:11s} day (08-19) / night (22-05) {dayn(v):.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | local hour 0..23:", np.round(v, 2).tolist())
    return out


def shape():
    """T90 / T50 from the peak: 1.8 = fixed number of customers per hour, 3.3 = a fixed share per hour, larger = a slow tail."""
    out = {}; rows = []
    for i in np.flatnonzero(PK >= .05):
        v = Y[i, TP[i]:]; v = v[np.isfinite(v)]
        if len(v) < 24: continue
        t = [next((k for k in range(len(v)) if v[k] <= q * PK[i]), np.nan) for q in (.5, .1)]; rows.append(dict(i=i, peak=PK[i], t50=t[0], t90=t[1], reg=REG[i], w=W[i], fam=FAM[i], left=len(v)))
    E = pd.DataFrame(rows)
    for nm, lo, hi in (("5-10%", .05, .10), ("10-25%", .10, .25), (">= 25%", .25, 1.01)):
        q = E[(E.peak >= lo) & (E.peak < hi)]; k = q[(q.t50 >= 4)]; r = k.t90 / k.t50; done = np.isfinite(k.t90); med = float(np.median(np.where(done, r, np.inf))); out[nm] = dict(n=len(q), median_t50=float(q.t50.median()), median_t90=float(np.median(q.t90.fillna(np.inf))), slow=len(k), ratio=med, not_done=float((~done).mean()))
        print(f"peak {nm}: n {len(q)} | median hours to half {q.t50.median():.0f}, to 90% {np.median(q.t90.fillna(np.inf)):.0f} | among those with at least 4 h to half (n {len(k)}): T90/T50 median {med:.2f}, quartiles {np.round(np.quantile(np.where(done, r, 1e9), [.25, .75]), 1).tolist()}, not at 90% in the window {(~done).mean():.2f}")
    return out


def convex():
    """Customer-hours against customers hit, one row per storm system; counties weighted to the region. Customers hit: sum of the hourly rises (a lower bound)."""
    A = np.where(np.isfinite(Y), Y, 0); wn = W * CUST; rise = np.maximum(np.diff(np.pad(A, ((0, 0), (1, 0))), axis=1), 0).sum(1); rows = []
    for s in np.unique(SYS):
        m = SYS == s; tot = (wn[m, None] * A[m]).sum(0); rows.append(dict(sys=s, fam=FAM[m][0], reg=REG[m][0], hit=(wn[m] * rise[m]).sum(), ch=tot.sum(), peak=tot.max(), base=(wn[m] * CUST[m]).sum() / CUST[m].mean()))
    E = pd.DataFrame(rows); E["share"] = E.hit / np.array([wn[SYS == s].sum() for s in E.sys]); E["mean_out"] = E.ch / E.hit; out = {}
    def slope(F, x, y, reg):
        X = [np.ones(len(F)), np.log(F[x])] + ([(F.reg == r).astype(float) for r in sorted(E.reg.unique())[1:]] if reg else []); return np.linalg.lstsq(np.column_stack(X), np.log(F[y]), rcond=None)[0][1]
    u = E.fam.unique()
    for x, y in (("hit", "ch"), ("peak", "ch"), ("share", "mean_out")):
        for reg in (False, True):
            b = slope(E, x, y, reg); bs = [slope(pd.concat([E[E.fam == f] for f in RNG.choice(u, len(u))]), x, y, reg) for _ in range(500)]; ci = np.quantile(bs, [.025, .975]); out[f"{y} on {x}{' | type' if reg else ''}"] = [float(b), *map(float, ci)]; print(f"log {y} on log {x}{' with storm-type effects' if reg else ''}: slope {b:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] ({len(E)} storms, {len(u)} families)")
    q = E.sort_values("share"); k = len(q) // 3; print("mean hours out per customer hit, by third of the storms (share of customers hit):", [(round(float(q.share.iloc[a:b].median()), 4), round(float(q.ch.iloc[a:b].sum() / q.hit.iloc[a:b].sum()), 1)) for a, b in ((0, k), (k, 2 * k), (2 * k, len(q)))])
    t = E.sort_values("ch", ascending=False); out["top"] = [float(t.ch.head(k).sum() / t.ch.sum()) for k in (3, 5, 10)]; print("share of all customer-hours in the 3 / 5 / 10 largest of", len(E), "storms:", np.round(out["top"], 2)); w = t.ch / t.ch.sum(); out["effective_storms"] = float(1 / (w ** 2).sum()); print("effective number of storms by customer-hours:", round(out["effective_storms"], 1))
    # inside a county: does the mean time out grow with the neighbourhood's outage or with its own? (weighted, storm-family bootstrap)
    return out


if __name__ == "__main__":
    what = sys.argv[1]; res = globals()[what](); (RES / f"dm_panel_{what}.json").write_text(json.dumps(res, indent=1))
