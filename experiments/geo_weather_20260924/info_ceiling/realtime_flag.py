"""DEC-T (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, DEC-T section): DEC redone at a real-time trigger. For each
sample-I episode the trigger t* is the first hour (from 72 h before the peak) at which the county's outage share falls
10% below its running maximum m (m >= 5%), as in DEC0. Everything is recomputed at t* from past data only:
  P*  log m, log customers, hour, month (sin, cos), year
  G*  outage share of the other counties in the 0-50 / 50-150 / 150-300 km rings at hour t*, log1p(100 x)
  S*  the R2G arrival features on the 15-min window [t* - 24 h, t* + 1 h) (J1, J3, Ninc5, rise_h, rise_cens, start_frac)
      plus the county's leave-one-out mean J1*
Target: A24* = mean over hours t*+1..t*+24 of share / m (>= 12 observed hours); long outage = A24* >= 0.5.
Classifier, folds, top-10% flagging and bootstrap as DEC (context K is not recomputed at t*).
  python realtime_flag.py smoke   one year, features only
  python realtime_flag.py         -> results/v1/info_ceiling/realtime_flag.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb  # noqa: F401
import numpy as np
import pandas as pd
from scipy import sparse

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, haversine, load_span  # noqa: E402
from early_flag import TOP, auc, flag_metrics, oof_prob  # noqa: E402
from regional_restoration_r2 import RINGS, SEED  # noqa: E402
from probe import RES, ROOT  # noqa: E402

CACHE_DIR = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
GEOM = CACHE_DIR / "regional_geometry_rows.parquet"
OUTROWS = CACHE_DIR / "realtime_flag_rows.parquet"                       # not in git
T_REF = pd.Timestamp("2018-01-01")
Q, BACK, FWD, WIN = 0.10, 72, 24, 100
S6 = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac"]
B = 2000


def year_rows(Y, R, fips, la, lo, cust, Ks, rc):
    col = {f: j for j, f in enumerate(fips)}
    y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
    df = load_span(y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8))
    t0 = df.ts.min().floor("h"); NH = int((df.ts.max().floor("h") - t0) / pd.Timedelta(hours=1)) + 1
    q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
    ranq = np.bincount(q, minlength=4 * NH) >= 5
    keep = ranq[q]; df = df[keep]; q = q[keep]
    nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
    j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
    v = df.customers_out.to_numpy(float)
    counts = np.zeros((len(fips), NH), np.float64); np.add.at(counts, (jj, q // 4), v)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.clip(np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan), 0, 1)
    # 15-min series of the episode counties
    sel = np.isin(jj, [col[c] for c in set(R.county) if c in col])
    d = pd.DataFrame({"j": jj[sel], "q": q[sel], "v": v[sel]}).groupby(["j", "q"], as_index=False).v.sum().sort_values(["j", "q"])
    uj, first = np.unique(d.j.to_numpy(), return_index=True); idx = dict(zip(uj, zip(first, np.r_[first[1:], len(d)])))
    dq, dv = d.q.to_numpy(), d.v.to_numpy(); del df, d
    off = int((t0 - T_REF) / pd.Timedelta(hours=1))
    out = np.full((len(R), 3 + 3 + 6 + 2), np.nan)                      # logm, hour, month | g0..g2 | S6 | a24*, tstar
    trig_hours = {}
    for n, (c, tp) in enumerate(zip(R.county.to_numpy(), R.tpk.to_numpy())):
        ci = col.get(c); P = int(round(tp)) - off
        if ci is None or P - BACK < 0 or P + FWD + 25 >= NH:
            continue
        s = f[ci, P - BACK:P + FWD + 1]; vv = np.where(np.isfinite(s), s, -1.0); m = np.maximum.accumulate(vv)
        hit = np.flatnonzero((m >= .05) & (vv >= 0) & (vv <= (1 - Q) * m))
        if len(hit) == 0:
            continue
        h = P - BACK + int(hit[0]); mt = float(m[hit[0]])
        seg = f[ci, h + 1:h + 25] / mt
        if np.isfinite(seg).sum() < 12:
            continue
        ts = t0 + pd.Timedelta(hours=h)
        out[n, :3] = [np.log(mt), ts.hour, ts.month]; out[n, 12] = float(np.clip(np.nanmean(seg), 0, 2)); out[n, 13] = h + off
        trig_hours.setdefault(h, []).append(n)
        a = 4 * (h - 24)                                                   # 15-min slot of t* - 24 h: window [t* - 24 h, t* + 1 h)
        if a < 0 or a + WIN > len(ranq):
            continue
        vs = a + np.flatnonzero(ranq[a:a + WIN])
        if len(vs) < 60:
            continue
        ser = np.zeros(len(vs))
        if ci in idx:
            lo_, hi_ = idx[ci]; rq, rv = dq[lo_:hi_], dv[lo_:hi_]
            mm = (rq >= a) & (rq < a + WIN); pos = np.searchsorted(vs, rq[mm]); okk = (pos < len(vs)) & (vs[np.minimum(pos, len(vs) - 1)] == rq[mm])
            ser[pos[okk]] = rv[mm][okk]
        cpk = ser.max()
        if cpk <= 0:
            continue
        inc = np.diff(ser); pinc = np.sort(inc[inc > 0])[::-1]
        t90 = int(np.argmax(ser >= .9 * cpk)); below = np.flatnonzero(ser[:t90 + 1] <= .1 * cpk)
        cens = len(below) == 0; t10 = 0 if cens else int(below[-1])
        out[n, 6:12] = [pinc[0] / cpk if len(pinc) else 0.0, pinc[:3].sum() / cpk if len(pinc) else 0.0, float((inc >= .05 * cpk).sum()),
                        (vs[t90] - vs[t10]) * .25, float(cens), ser[0] / cpk]
    hrs = np.array(sorted(trig_hours))
    if len(hrs):
        sub = counts[:, hrs] / np.maximum(nranh[hrs], 1)[None, :]
        rb = [np.clip((K @ sub) / np.maximum(r_, 1)[:, None], 0, 1) for K, r_ in zip(Ks, rc)]
        for k_, hh in enumerate(hrs):
            for n in trig_hours[hh]:
                ci = col[R.county.to_numpy()[n]]
                out[n, 3:6] = [np.log1p(100 * rb[i][ci, k_]) for i in range(3)]
    del f, counts
    return pd.DataFrame(out, index=R.index, columns=["logm", "hour_t", "month_t", "g0_t", "g1_t", "g2_t"] + [f"{c}_t" for c in S6] + ["a24_t", "tstar"])


def main(smoke=False):
    fips, la, lo, cust = county_table()
    Dm = haversine(la, lo, la, lo)
    Ks = [sparse.csr_matrix(((Dm > a) & (Dm <= b)).astype(np.float64)) for a, b in RINGS]; rc = [K @ cust for K in Ks]
    G = pd.read_parquet(GEOM)[["county", "tpk", "year", "storm", "logcust", "C0", "a24"]]
    years = [2018] if smoke else sorted(G.year.unique())
    parts = []
    for Y in years:
        R = G[G.year == Y]
        F = year_rows(int(Y), R, fips, la, lo, cust, Ks, rc); parts.append(F)
        print(Y, f"episodes {len(R)}, trigger rows {int(F.a24_t.notna().sum())}, arrival rows {int(F.J1_t.notna().sum())}", flush=True)
    F = pd.concat(parts); D = G.join(F, how="inner")
    if smoke:
        print("smoke:", D.shape); print(D[["logm", "g0_t", "J1_t", "a24_t"]].describe().T[["count", "mean"]].round(3).to_string()); return
    D.to_parquet(OUTROWS)
    D = D[D.a24_t.notna()].reset_index(drop=True)
    j = D.J1_t.to_numpy(); c = D.county.to_numpy()
    sj = pd.Series(np.nan_to_num(j)).groupby(c).transform("sum").to_numpy(); kj = pd.Series(np.isfinite(j).astype(float)).groupby(c).transform("sum").to_numpy()
    D["J1cty_t"] = np.where(kj - np.isfinite(j) > 0, (sj - np.nan_to_num(j)) / np.maximum(kj - np.isfinite(j), 1), np.nan)
    D["msin_t"] = np.sin(2 * np.pi * D.month_t / 12); D["mcos_t"] = np.cos(2 * np.pi * D.month_t / 12)
    P = ["logm", "logcust", "hour_t", "msin_t", "mcos_t", "year"]; Gt = ["g0_t", "g1_t", "g2_t"]; St = [f"{s}_t" for s in S6] + ["J1cty_t"]
    sets = {"P": P, "P+G": P + Gt, "P+S": P + St, "P+G+S": P + Gt + St}
    y = (D.a24_t.to_numpy() >= .5).astype(int); m_lvl = np.exp(D.logm.to_numpy()); ch = D.a24_t.to_numpy() * m_lvl * np.exp(D.logcust.to_numpy()) * 24
    g = D.storm.to_numpy()
    sc = {k: oof_prob(D[v].to_numpy(float), y, g) for k, v in sets.items()}
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DEC-T)", "rows": int(len(D)), "long_share": float(y.mean()),
           "trigger_before_peak": float((D.tstar < D.tpk).mean()), "auc": {k: auc(y, v) for k, v in sc.items()}, "recall_top10": {}, "custhours_top10": {}}
    for k, v in sc.items():
        out["recall_top10"][k], out["custhours_top10"][k] = flag_metrics(y, ch, v)
    _, gi = np.unique(g, return_inverse=True); blocks = pd.Series(np.arange(len(g))).groupby(gi).apply(lambda s: s.to_numpy()).tolist()
    rng = np.random.default_rng(SEED + 150); dif = {"S_over_G": [], "G_over_P": []}
    for _ in range(B):
        idx = np.concatenate([blocks[jx] for jx in rng.integers(0, len(blocks), len(blocks))])
        r = {k: flag_metrics(y, ch, sc[k], idx)[0] for k in ("P", "P+G", "P+G+S")}
        dif["S_over_G"].append(r["P+G+S"] - r["P+G"]); dif["G_over_P"].append(r["P+G"] - r["P"])
    qq = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]  # noqa: E731
    out["D1T_recall_gain_arrival_over_burden"] = [out["recall_top10"]["P+G+S"] - out["recall_top10"]["P+G"], *qq(dif["S_over_G"])]
    out["recall_gain_burden_over_size"] = [out["recall_top10"]["P+G"] - out["recall_top10"]["P"], *qq(dif["G_over_P"])]
    out["D1T"] = bool(out["D1T_recall_gain_arrival_over_burden"][1] > 0)
    print(json.dumps(out, indent=1))
    (RES / "realtime_flag.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(smoke=_ARGS[:1] == ["smoke"])
