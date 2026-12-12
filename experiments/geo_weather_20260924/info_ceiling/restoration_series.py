"""Hourly outage-fraction series around the peak of every sample-I episode (the R2R / R2X rows, regional_geometry_rows.parquet):
f[c, P - PRE .. P + POST] with the same processing as regional_restoration_r2.main (15-min customers_out summed per county-hour,
divided by the number of reporting quarter-hours and by the county's customers; quarter-hours with < 5 reporting counties
dropped). Input table for the cohort survival kernels (HZK66); no model, no outcome reading.
  python restoration_series.py      -> evidence_cache/restoration_series.npz  (series [rows, PRE + POST + 1], peak check)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, load_span  # noqa: E402
from restoration_curves import CACHE_DIR, GEOM  # noqa: E402

PRE, POST = 96, 72
T_REF = pd.Timestamp("2018-01-01")
OUT = CACHE_DIR / "restoration_series.npz"


def main() -> None:
    R = pd.read_parquet(GEOM, columns=["county", "tpk", "peak", "year"])
    fips, _, _, cust = county_table(); col = {f: j for j, f in enumerate(fips)}
    C = len(fips); W = PRE + POST + 1
    out = np.full((len(R), W), np.nan, np.float32); peak_chk = np.full(len(R), np.nan)
    for Y in sorted(R.year.unique()):
        idx = np.where(R.year.to_numpy() == Y)[0]
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        df = load_span(y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8))
        lo_ts, hi_ts = df.ts.min(), df.ts.max()
        t0 = lo_ts.floor("h"); NH = int((hi_ts.floor("h") - t0) / pd.Timedelta(hours=1)) + 1
        q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        ranq = np.bincount(q, minlength=4 * NH) >= 5
        keep = ranq[q]; df = df[keep]; q = q[keep]
        nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
        j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
        counts = np.zeros((C, NH), np.float64); np.add.at(counts, (jj, q // 4), df.customers_out.to_numpy(float))
        del df
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.clip(np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan), 0, 1)
        del counts
        off = int((t0 - T_REF) / pd.Timedelta(hours=1))
        for i in idx:
            c = col[str(R.county.iat[i]).zfill(5)]; P = int(round(R.tpk.iat[i])) - off
            a, b = P - PRE, P + POST + 1
            lo_, hi_ = max(a, 0), min(b, NH)
            out[i, lo_ - a:hi_ - a] = f[c, lo_:hi_]
            peak_chk[i] = f[c, P] if 0 <= P < NH else np.nan
        print(Y, "episodes", len(idx), "| max |f(P) - peak|", float(np.nanmax(np.abs(peak_chk[idx] - R.peak.to_numpy()[idx]))), flush=True)
        del f
    np.savez_compressed(OUT, series=out, pre=np.array(PRE), post=np.array(POST), county=R.county.to_numpy().astype("U5"), tpk=R.tpk.to_numpy())
    print(OUT.name, out.shape, "| peak check max abs diff", float(np.nanmax(np.abs(peak_chk - R.peak.to_numpy()))),
          "| rows with missing peak", int(np.isnan(peak_chk).sum()), "| finite share pre-peak", float(np.isfinite(out[:, :PRE]).mean()))


if __name__ == "__main__":
    main()
