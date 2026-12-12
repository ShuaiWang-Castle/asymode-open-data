"""DEC0 (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, DEC0 section): how far a real-time trigger is from the
hindsight peak of sample I. Sample I's origin is the hour of a +-144 h maximum, which is known only in hindsight. A
coordinator using past data only could act at the first hour the county's outage share falls a fraction q below its
running maximum (running maximum >= 5 %, scanning from 72 h before the peak). Descriptive only: for q = 10 % and 25 %,
the distribution of trigger hour minus peak hour, the share of triggers before the peak, and for those the share of the
eventual peak already reached at the trigger. Same hourly series as R2R (valid snapshots, county customers).
  python realtime_trigger.py smoke   one year, no summary
  python realtime_trigger.py         -> results/v1/info_ceiling/realtime_trigger.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, load_span  # noqa: E402
from probe import RES, ROOT  # noqa: E402

GEOM = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache" / "regional_geometry_rows.parquet"
T_REF = pd.Timestamp("2018-01-01")
QS = (0.10, 0.25)
BACK, FWD = 72, 24


def hourly(Y, keep_fips):
    fips, la, lo, cust = county_table(); col = {f: j for j, f in enumerate(fips)}
    y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
    df = load_span(y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8))
    t0 = df.ts.min().floor("h"); NH = int((df.ts.max().floor("h") - t0) / pd.Timedelta(hours=1)) + 1
    q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
    ranq = np.bincount(q, minlength=4 * NH) >= 5
    keep = ranq[q]; df = df[keep]; q = q[keep]
    nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
    j = df.fips.map(col); ok = (j.notna() & df.fips.isin(keep_fips)).to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
    counts = np.zeros((len(fips), NH), np.float64); np.add.at(counts, (jj, q // 4), df.customers_out.to_numpy(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.clip(np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan), 0, 1)
    return f, col, t0


def triggers(s, ip):
    """s: hourly shares from BACK h before the peak (index ip) to FWD h after; returns per q (hours from peak, share reached)."""
    out = []
    v = np.where(np.isfinite(s), s, -1.0); m = np.maximum.accumulate(v); pk = s[ip]
    for qq in QS:
        hit = np.flatnonzero((m >= .05) & (v >= 0) & (v <= (1 - qq) * m))
        if len(hit) == 0:
            out += [np.nan, np.nan]
        else:
            h = int(hit[0]); out += [float(h - ip), float(m[h] / pk) if pk > 0 else np.nan]
    return out


def main(smoke=False):
    G = pd.read_parquet(GEOM)[["county", "tpk", "year", "peak"]]
    years = [2018] if smoke else sorted(G.year.unique())
    res = []
    for Y in years:
        R = G[G.year == Y]
        f, col, t0 = hourly(int(Y), set(R.county))
        off = int((t0 - T_REF) / pd.Timedelta(hours=1))
        T = np.full((len(R), 2 * len(QS)), np.nan); pkv = np.full(len(R), np.nan)
        for n, (c, tp) in enumerate(zip(R.county.to_numpy(), R.tpk.to_numpy())):
            P = int(round(tp)) - off; ci = col.get(c)
            if ci is None or P - BACK < 0 or P + FWD >= f.shape[1]:
                continue
            T[n] = triggers(f[ci, P - BACK:P + FWD + 1], BACK); pkv[n] = f[ci, P]
        okp = np.isfinite(pkv)
        print(Y, "alignment: max |hourly share at peak - sample I peak| =", float(np.abs(pkv[okp] - R.peak.to_numpy()[okp]).max()), flush=True)
        res.append(pd.DataFrame(T, index=R.index, columns=[f"{k}_{int(100 * qq)}" for qq in QS for k in ("dt", "reached")]))
        print(Y, f"episodes {len(R)}, trigger found (10%) {int(np.isfinite(T[:, 0]).sum())}", flush=True)
        del f
    D = pd.concat(res)
    if smoke:
        print("smoke:", D.shape, D.describe().T[["count", "mean", "50%"]].round(2).to_string()); return
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DEC0)", "rows": int(len(D))}
    for qq in QS:
        k = int(100 * qq); dt = D[f"dt_{k}"]; rr = D[f"reached_{k}"]; fin = dt.notna()
        early = fin & (dt < 0)
        out[f"q{k}"] = {"found": float(fin.mean()), "median_dt_h": float(dt[fin].median()), "share_before_peak": float(early.sum() / fin.sum()),
                        "share_0_to_2h_after": float(((dt >= 0) & (dt <= 2)).sum() / fin.sum()), "share_after_6h": float((dt > 6).sum() / fin.sum()),
                        "early_median_reached": float(rr[early].median()) if early.any() else None,
                        "early_share_reached_ge_80pct": float((rr[early] >= .8).mean()) if early.any() else None,
                        "share_within_2h": float((dt.abs() <= 2).sum() / fin.sum()),
                        "dt_quantiles_h": {str(p): float(dt[fin].quantile(p)) for p in (.05, .25, .5, .75, .95)}}
        e = out[f"q{k}"]
        e["proxy_ok"] = bool(e["share_within_2h"] >= .8 and (e["early_share_reached_ge_80pct"] is None or e["early_share_reached_ge_80pct"] >= .5))
    print(json.dumps(out, indent=1))
    (RES / "realtime_trigger.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(smoke=_ARGS[:1] == ["smoke"])
