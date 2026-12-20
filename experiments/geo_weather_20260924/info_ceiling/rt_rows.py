"""J30 (notes/SCC_20261220_ZH.md, registered before running): rows at a real-time origin. Every day at 12:00 UTC, 2014-2025,
the footprint is the set of counties whose hourly outage share is >= 5% at that hour (customers >= 1,000, CONUS, collection ran,
a positive report in the previous 30 days); 2018-2025 origins inside a designed-panel window are dropped (as the existing sample).
Hourly values follow congestion_replication.py: mean of the quarter-hours in the hour at which collection ran (>= 5 counties).
Per row: n = customers out at the origin; r(h) = share(t0 + h) / share(t0) for h = 6, 12, 24, 48 (NaN if not collected); past-only
features; snapshot storm = connected component of footprint counties <= 300 km apart; event chain = snapshot storms of
consecutive days that share a county.
  python rt_rows.py smoke    one month of 2023: shapes and counts only
  python rt_rows.py          -> evidence_cache/rt_rows.parquet (not in git)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, haversine, load_span, panel_windows  # noqa: E402
from probe import ROOT  # noqa: E402

CACHE = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
OUT = lambda smoke: CACHE / f"rt_rows{'_smoke' if smoke else ''}.parquet"  # noqa: E731
LEADS = (6, 12, 24, 48)
ARR = (1, 3, 6, 12, 24)
RINGS = ((0, 50), (50, 150), (150, 300))
T_REF = pd.Timestamp("2018-01-01")
LINK_KM = 300.0


def hourly(df, t0, NH, col, C, cust):
    """Hourly outage share [C, NH] (NaN where no collection ran) and the positive-report day matrix."""
    q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy(); ok = (q >= 0) & (q < 4 * NH); df, q = df[ok], q[ok]
    ranq = np.bincount(q, minlength=4 * NH) >= 5; keep = ranq[q]; df, q = df[keep], q[keep]
    nranh = ranq.reshape(NH, 4).sum(1)
    j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy(); h = q // 4
    counts = np.zeros((C, NH), np.float64); np.add.at(counts, (jj, h), df.customers_out.to_numpy(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan)
    pos = df.customers_out.to_numpy() > 0; ND = NH // 24 + 1
    posday = np.zeros((C, ND), bool); posday[jj[pos], h[pos] // 24] = True
    return np.clip(f, 0, 1).astype(np.float32), posday


def year_rows(Y, fips, la, lo, cust, D, Kr, wins, smoke):
    C = len(fips); col = {f: j for j, f in enumerate(fips)}; big = cust >= 1000
    y0 = pd.Timestamp(f"{Y}-01-01"); y1 = pd.Timestamp(f"{Y + 1}-01-01") if not smoke else pd.Timestamp(f"{Y}-02-01")
    t0 = y0 - pd.Timedelta(days=32); t1 = y1 + pd.Timedelta(days=3)
    df = load_span(t0, t1)
    if df.empty:
        return None
    NH = int((t1 - t0) / pd.Timedelta(hours=1)); f, posday = hourly(df, t0, NH, col, C, cust); del df
    ring_cust = [K @ cust for K in Kr]; lon_deg = np.degrees(lo); rows = []
    for day in pd.date_range(y0, y1 - pd.Timedelta(days=1), freq="D"):
        ts = day + pd.Timedelta(hours=12)
        if wins is not None and any(a <= ts <= b for a, b in wins):
            continue
        h0 = int((ts - t0) / pd.Timedelta(hours=1)); f0 = f[:, h0]
        if not np.isfinite(f0).any():
            continue
        d0 = h0 // 24; svc = posday[:, max(d0 - 30, 0):d0].any(1)
        fp = np.flatnonzero(np.isfinite(f0) & (f0 >= 0.05) & big & svc)
        if len(fp) == 0:
            continue
        out0 = np.nan_to_num(f0) * cust
        g = [np.asarray(K @ out0) / np.maximum(rc, 1) for K, rc in zip(Kr, ring_cust)]           # share of the ring (self excluded)
        sub = D[np.ix_(fp, fp)] <= LINK_KM; ncomp, lab = connected_components(sparse.csr_matrix(sub), directed=False)
        r = np.full((len(fp), len(LEADS)), np.nan)
        for k, L in enumerate(LEADS):
            if h0 + L < NH:
                r[:, k] = f[fp, h0 + L] / f0[fp]
        arr = np.full((len(fp), len(ARR)), np.nan)
        for k, L in enumerate(ARR):
            arr[:, k] = f[fp, h0 - L] / f0[fp]
        past = f[fp, h0 - 72:h0 + 1]; mx72 = np.nanmax(np.where(np.isfinite(past), past, -1), axis=1) / f0[fp]
        dur = np.zeros(len(fp))
        for i, c in enumerate(fp):
            k = 0
            while k < 72 and np.isfinite(f[c, h0 - k]) and f[c, h0 - k] >= 0.05:
                k += 1
            dur[i] = k
        snap_n = np.bincount(lab)[lab]; snap_out = np.bincount(lab, weights=out0[fp])[lab]
        rows.append(pd.DataFrame(dict(
            t0=ts, day=(ts - T_REF) / pd.Timedelta(hours=1), year=ts.year, month=ts.month, fips=fips[fp], ci=fp, lat=np.degrees(la[fp]), lon=lon_deg[fp],
            cust=cust[fp], share=f0[fp], n=out0[fp], snap=lab, snap_n=snap_n, snap_out=snap_out,
            g0=g[0][fp], g1=g[1][fp], g2=g[2][fp], mx72=mx72, dur=dur,
            **{f"r{L}": r[:, k] for k, L in enumerate(LEADS)}, **{f"a{L}": arr[:, k] for k, L in enumerate(ARR)})))
    if not rows:
        return None
    R = pd.concat(rows, ignore_index=True)
    print(Y, f"origins with a footprint {R.t0.nunique()}, rows {len(R)}, snapshot storms {R.groupby(['t0', 'snap']).ngroups}, "
          f"all four leads collected {float(np.isfinite(R[[f'r{L}' for L in LEADS]]).all(1).mean()):.3f}", flush=True)
    return R


def chains(R):
    """Event chains: union of snapshot storms on consecutive days that share a county."""
    key = R.t0.astype("int64").astype(str) + "|" + R.snap.astype(str); sid, uniq = pd.factorize(key); R["sid"] = sid
    parent = np.arange(len(uniq))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    by_day = {t: g for t, g in R.groupby("t0")}
    days = sorted(by_day)
    for a, b in zip(days[:-1], days[1:]):
        if b - a != pd.Timedelta(days=1):
            continue
        ga, gb = by_day[a][["fips", "sid"]], by_day[b][["fips", "sid"]]; m = ga.merge(gb, on="fips")
        for s1, s2 in zip(m.sid_x.to_numpy(), m.sid_y.to_numpy()):
            r1, r2 = find(s1), find(s2)
            if r1 != r2:
                parent[r1] = r2
    R["chain"] = pd.factorize(np.array([find(s) for s in sid]))[0]
    return R


def main(smoke=False):
    fips, la, lo, cust = county_table(); D = haversine(la, lo, la, lo).astype(np.float32)
    Kr = []
    for a, b in RINGS:
        M = ((D > a) & (D <= b)).astype(np.float64); np.fill_diagonal(M, 0.0); Kr.append(sparse.csr_matrix(M))
    wins = panel_windows()
    years = [2023] if smoke else list(range(2014, 2026))
    parts = [year_rows(Y, fips, la, lo, cust, D, Kr, wins if Y >= 2018 else None, smoke) for Y in years]
    R = pd.concat([p for p in parts if p is not None], ignore_index=True)
    R = chains(R)
    R["bcls"] = np.digitize(R.g1.to_numpy(), (0.005, 0.05))
    print(f"rows {len(R)}, snapshot storms {R.sid.nunique()}, chains {R.chain.nunique()}, years {sorted(R.year.unique())}", flush=True)
    R.to_parquet(OUT(smoke)); print("->", OUT(smoke), flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
