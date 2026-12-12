"""Outage-arrival and restoration-step features of panel D at the forecast origins (GRAN design,
notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md). For county-event i and origin shift d (the forecast origin is hour 72 + d
of the window, timestamp origin + d h), from the 15-min EAGLE-I counts in the 72 h before that origin (past data only; valid
snapshots = >= 5 records nationally, as in the hourly build; a missing county record in a valid snapshot = 0):
  J1      largest 15-min rise before the window maximum / maximum
  J3      sum of the three largest rises / maximum
  Ninc5   number of rises >= 5 % of the maximum
  rise_h  hours from the last snapshot <= 10 % of the maximum to the first >= 90 % (rise_cens = 1: never <= 10 %; hours from the window start)
  start   first snapshot / maximum
  D1      largest 15-min drop after the maximum / maximum
  Ndec5   number of drops >= 5 % of the maximum after it
  tpk_h   hours from the maximum to the origin
  now     mean of the last four snapshots / maximum
  upd     share of consecutive snapshots that differ (reporting cadence of this window)
  J1_cty  the county's mean onset jump share over the independent sample-I episodes (R2M table; missing -> overall mean, flag)
Output (not in git): data/interim/panel_v1/onset_v1D.npz with X [N, len(ORIGINS_ALL), len(NAMES)], fips, system, names, origins.
  python onset_panel.py check   alignment of the 15-min series with the panel's hourly stock (window hours 48-71), no features
  python onset_panel.py         build
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from probe import ROOT

FEAT = ROOT / "data" / "interim" / "panel_v1" / "features_v1D.npz"
OUTF = ROOT / "data" / "interim" / "panel_v1" / "onset_v1D.npz"
GEOM = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache" / "regional_geometry_rows.parquet"   # R2M table
ORIGINS_ALL = (0, 24, 48, 72, 96)
NAMES = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start", "D1", "Ndec5", "tpk_h", "now", "upd", "J1_cty", "J1_cty_missing"]
WIN = 72 * 4


def load(t0, t1):
    parts = [pd.read_parquet(ROOT / "data" / "interim" / f"eaglei_outages_{yy}.parquet", columns=["fips", "ts", "customers_out"],
                             filters=[("ts", ">=", t0), ("ts", "<", t1)]) for yy in sorted({t0.year, (t1 - pd.Timedelta(minutes=1)).year})]
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.ts >= t0) & (df.ts < t1)].dropna(subset=["customers_out"])
    df["fips"] = df.fips.astype(str).str.zfill(5)
    return df


def features(s: np.ndarray) -> np.ndarray:
    out = np.full(11, np.nan)
    if len(s) < 0.5 * WIN:
        return out
    cpk = s.max()
    if cpk <= 0:
        return out
    ip = int(np.argmax(s)); inc = np.diff(s[:ip + 1]); dec = -np.diff(s[ip:])
    pinc = np.sort(inc[inc > 0])[::-1]
    below = np.flatnonzero(s[:ip + 1] <= .1 * cpk); t90 = int(np.argmax(s >= .9 * cpk))
    cens = len(below) == 0 or below[-1] > t90
    t10 = 0 if cens else int(below[below <= t90][-1]) if (below <= t90).any() else 0
    out[:] = [pinc[0] / cpk if len(pinc) else 0.0, pinc[:3].sum() / cpk if len(pinc) else 0.0, float((inc >= .05 * cpk).sum()),
              (t90 - t10) * .25, float(cens), s[0] / cpk,
              dec.max() / cpk if len(dec) and dec.max() > 0 else 0.0, float((dec >= .05 * cpk).sum()),
              (len(s) - 1 - ip) * .25, s[-4:].mean() / cpk, float((np.diff(s) != 0).mean())]
    return out


def main(check: bool = False) -> None:
    z = np.load(FEAT, allow_pickle=False)
    fips, sysv = z["fips"].astype(str), z["system"].astype(str)
    origin = pd.to_datetime(z["origin"].astype(str)); y, obs, cust = z["y_full"], z["obs_full"], z["cust"].astype(float)
    G = pd.read_parquet(GEOM, columns=["county", "J1"])                # county mean onset jump share, independent sample I
    cm = G.groupby("county").J1.mean(); jc = pd.Series(fips).map(cm).to_numpy(float).copy()
    miss = ~np.isfinite(jc); jc[miss] = float(G.J1.mean())
    X = np.full((len(fips), len(ORIGINS_ALL), 11), np.nan); chk = []
    for q in np.unique(sysv):
        ii = np.where(sysv == q)[0]; o = origin[ii[0]]
        t0 = o - pd.Timedelta(hours=72); t1 = o + pd.Timedelta(hours=max(ORIGINS_ALL))
        df = load(t0, t1)
        qi = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        nq = int((t1 - t0) / pd.Timedelta(minutes=15)); valid = np.bincount(qi, minlength=nq)[:nq] >= 5
        keep = valid[qi] & df.fips.isin(set(fips[ii])).to_numpy()
        d = pd.DataFrame({"f": df.fips.to_numpy()[keep], "q": qi[keep], "v": df.customers_out.to_numpy(float)[keep]}).groupby(["f", "q"]).v.sum()
        for i in ii:
            ser = np.zeros(nq)
            if fips[i] in d.index.get_level_values(0):
                s_ = d.loc[fips[i]]; ser[s_.index.to_numpy()] = s_.to_numpy()
            if check:                                   # hours 0-71 of the window = the 72 h before the panel origin
                hv = np.array([ser[4 * h:4 * h + 4][valid[4 * h:4 * h + 4]].mean() if valid[4 * h:4 * h + 4].any() else np.nan for h in range(72)]) / max(cust[i], 1)
                m = obs[i, :72] & np.isfinite(hv)
                if m.sum() > 10 and y[i, :72][m].max() > .01:
                    chk.append((np.corrcoef(hv[m], y[i, :72][m])[0, 1], np.median(np.abs(hv[m] - y[i, :72][m]))))
                continue
            for j, dd in enumerate(ORIGINS_ALL):
                a = 4 * dd                               # slot of the window start (origin + dd - 72 h)
                vs = a + np.flatnonzero(valid[a:a + WIN])
                X[i, j] = features(ser[vs])
        if check and len(chk) > 300:
            break
    if check:
        c = np.array(chk)
        print(f"units {len(c)}: correlation 15-min hourly mean vs panel stock median {np.nanmedian(c[:, 0]):.4f}, 5th pct {np.nanpercentile(c[:, 0], 5):.4f};"
              f" median abs difference {np.median(c[:, 1]):.2e}")
        return
    Xa = np.concatenate([X, np.repeat(jc[:, None, None], len(ORIGINS_ALL), 1), np.repeat(miss[:, None, None].astype(float), len(ORIGINS_ALL), 1)], -1)
    np.savez_compressed(OUTF, X=Xa.astype(np.float32), fips=fips, system=sysv, names=np.array(NAMES), origins=np.array(ORIGINS_ALL))
    for j, dd in enumerate(ORIGINS_ALL):
        ok = np.isfinite(Xa[:, j, 0]); act = obs[:, 71 + dd] & (y[:, 71 + dd] >= .01)
        print(f"origin +{dd}: features for {ok.sum()} units, {(ok & act).sum()} of {act.sum()} out >= 1%")
    print("county J1 missing:", int(miss.sum()), "units")


if __name__ == "__main__":
    main(check=sys.argv[1:2] == ["check"])
