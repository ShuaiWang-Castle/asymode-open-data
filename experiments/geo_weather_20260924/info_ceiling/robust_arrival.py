"""ROB (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, ROB section): is the arrival-shape result of R2G an artefact of
scraping gaps or reporting cadence? EAGLE-I is scraped from utility outage maps; a failed scrape shows a county at zero
and the next good scrape brings the count back in one 15-min step, which looks like a single large failure.
Flags in the R2G onset window [P - 24 h, P + 1 h) (same valid-snapshot rule):
  dip0    a snapshot at 0 with >= 20 % of the window maximum both before and after it
  dipx    a snapshot below half of both neighbours while both neighbours are >= 20 % of the maximum (transient dip)
Subsets, each re-running R2G's G2 (arrival block vs permuted, beyond burden + context) and G3 (share of the burden's
gain absorbed by the arrival block) with the same fixed LightGBM and storm-grouped folds:
  clean     no dip0 and no dipx
  large     counties with >= 10,000 customers
  frequent  restoration-window update share >= 0.5 (R2M upd24)
  python robust_arrival.py smoke   flags for one year, no models
  python robust_arrival.py         -> results/v1/info_ceiling/robust_arrival.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb  # noqa: F401
import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import load_span  # noqa: E402
from regional_context import CACHE as CTX, KF, gain  # noqa: E402
from regional_restoration_r2 import SEED, T_REF, oof  # noqa: E402
from probe import RES  # noqa: E402

GEOM = CTX.parent / "regional_geometry_rows.parquet"
ONSET = CTX.parent / "regional_onset_rows.parquet"
FLAGS = CTX.parent / "regional_dip_flags.parquet"
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
G = ["g0_d0", "g1_d0", "g2_d0"]
K = [f"{k}_d0" for k in KF]
S = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac", "J1_cty"]
WIN = 100


def flags(rows, years):
    out = []
    for Y in years:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        h0, h1 = (y0 - T_REF) / pd.Timedelta(hours=1), (y1 - T_REF) / pd.Timedelta(hours=1)
        R = rows[(rows.tpk >= h0) & (rows.tpk < h1)]
        if R.empty:
            continue
        df = load_span(y0 - pd.Timedelta(days=2), y1 + pd.Timedelta(days=2)); t0 = df.ts.min().floor("h")
        q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy(); ranq = np.bincount(q, minlength=q.max() + 1) >= 5
        keep = ranq[q] & df.fips.isin(set(R.county)).to_numpy()
        d = pd.DataFrame({"f": df.fips.to_numpy()[keep], "q": q[keep], "v": df.customers_out.to_numpy(float)[keep]}); del df
        d = d.groupby(["f", "q"], as_index=False).v.sum().sort_values(["f", "q"])
        uf, first = np.unique(d.f.to_numpy(), return_index=True); idx = dict(zip(uf, zip(first, np.r_[first[1:], len(d)])))
        dq, dv = d.q.to_numpy(), d.v.to_numpy()
        s0 = (((T_REF + pd.to_timedelta(R.tpk.to_numpy() - 24, unit="h")) - t0) / pd.Timedelta(minutes=15)).astype(np.int64)
        F = np.full((len(R), 2), np.nan)
        for n, (f, a) in enumerate(zip(R.county.to_numpy(), s0)):
            if a < 0 or a + WIN > len(ranq):
                continue
            vs = a + np.flatnonzero(ranq[a:a + WIN])
            if len(vs) < 60:
                continue
            ser = np.zeros(len(vs))
            if f in idx:
                lo_, hi_ = idx[f]; rq, rv = dq[lo_:hi_], dv[lo_:hi_]
                m = (rq >= a) & (rq < a + WIN); pos = np.searchsorted(vs, rq[m]); ok = (pos < len(vs)) & (vs[np.minimum(pos, len(vs) - 1)] == rq[m])
                ser[pos[ok]] = rv[m][ok]
            cpk = ser.max()
            if cpk <= 0:
                continue
            before = np.maximum.accumulate(ser); after = np.maximum.accumulate(ser[::-1])[::-1]
            inner = np.r_[False, (before[:-2] >= .2 * cpk) & (after[2:] >= .2 * cpk), False]
            dip0 = bool((inner & (ser == 0)).any())
            nb = np.r_[np.nan, np.minimum(ser[:-2], ser[2:]), np.nan]                 # both neighbours; endpoints have none
            with np.errstate(invalid="ignore"):
                dipx = bool(((ser < .5 * nb) & (nb >= .2 * cpk)).any())
            F[n] = [dip0, dipx]
        out.append(pd.DataFrame(F, columns=["dip0", "dipx"], index=R.index))
        print(Y, f"rows {len(R)}, flagged dip0 {int(np.nansum(F[:, 0]))}, dipx {int(np.nansum(F[:, 1]))}", flush=True)
    return pd.concat(out)


def g23(D, seed):
    rng = np.random.default_rng(SEED); permG = rng.permutation(len(D)); permS = np.random.default_rng(SEED + 1).permutation(len(D))
    y, g = D.a24.to_numpy(), D.storm.to_numpy(); X = lambda c: D[c].to_numpy(float)  # noqa: E731
    Gp, Sp = X(G)[permG], X(S)[permS]; allr = np.ones(len(D), bool)
    pr = {"base": oof(X(P + G + K), y, g), "full": oof(X(P + G + K + S), y, g), "full_perm": oof(np.c_[X(P + G + K), Sp], y, g),
          "PG": oof(X(P + G), y, g), "PGp": oof(np.c_[X(P), Gp], y, g), "PSG": oof(X(P + S + G), y, g), "PSGp": oof(np.c_[X(P + S), Gp], y, g)}
    r = {"rows": int(len(D)), "storms": int(len(np.unique(g))),
         "G2_vs_permuted": gain(y, pr["full"], pr["full_perm"], g, allr, seed), "G2_vs_base": gain(y, pr["full"], pr["base"], g, allr, seed + 1),
         "burden_gain_without": gain(y, pr["PG"], pr["PGp"], g, allr, seed + 2), "burden_gain_with": gain(y, pr["PSG"], pr["PSGp"], g, allr, seed + 3)}
    r["absorbed_share"] = float(1 - r["burden_gain_with"][0] / r["burden_gain_without"][0]) if r["burden_gain_without"][0] > 0 else None
    r["robust"] = bool(r["G2_vs_permuted"][1] > 0 and r["absorbed_share"] is not None and r["absorbed_share"] >= .5)
    return r


def main(smoke=False):
    rows = pd.read_parquet(CTX)
    if smoke:
        Fl = flags(rows, [2018]); print("smoke:", Fl.shape, "| share dip0", float(Fl.dip0.mean()), "| share dipx", float(Fl.dipx.mean())); return
    Fl = flags(rows, list(range(2018, 2026))); Fl.to_parquet(FLAGS)
    D = pd.read_parquet(GEOM).drop(columns="J1").join(pd.read_parquet(ONSET)).join(Fl)   # J1 from the R2G onset cache (same definition)
    D = D[D.a24.notna()].reset_index(drop=True)
    cust = np.exp(D.logcust)
    subsets = {"clean": (D.dip0 == 0) & (D.dipx == 0), "large": cust >= 10000, "frequent": D.upd24 >= .5}
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (ROB)", "share_dip0": float(D.dip0.mean()), "share_dipx": float(D.dipx.mean())}
    for k, m in subsets.items():
        out[k] = g23(D[m.to_numpy()].reset_index(drop=True), SEED + 130 + 10 * len(out))
        print(k, json.dumps(out[k]), flush=True)
    (RES / "robust_arrival.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(smoke=_ARGS[:1] == ["smoke"])
