"""FLD (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, FLD section): can the regional restoration field be read online?
R2F found an event-level restoration field (~150 km) of which the regional burden level absorbs about half. At origin
o = t* + 12 h (t* = the DEC-T real-time trigger) a field block F read from the neighbours' realised restoration is added
to a base set. Everything is computed from data up to o.
  own   log M_o (running maximum over [t* - 72 h, o]), share / M_o at o, o - 6 h, o - 12 h, log customers, hour, month, year
  G     ring burden levels at o (0-50 / 50-150 / 150-300 km), log1p(100 b)
  S     the DEC-T arrival block (J1 ... start_frac at t*) and the county's leave-one-out mean J1
  F     for the 0-50 and 50-150 km rings: progress 1 - b(o) / max b over [o - 96 h, o], the 6-h change of log1p(100 b),
        and the hours since that maximum
Target A24_o = mean share over o+1..o+24 / M_o (>= 12 hours observed). LightGBM-L1 (R2X settings), storm GroupKFold(5).
Arms: BASE = own + G + S, NEW = BASE + F, NULL = BASE + F with rows permuted. Gains 1 - sum|e| / sum|e_ref|, storm
bootstrap (2,000). The same at o = t* + 24 h is descriptive.
  python field_reading.py smoke   one year, shapes only
  python field_reading.py         -> results/v1/info_ceiling/field_reading.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, haversine, load_span  # noqa: E402
from regional_restoration_r2 import RINGS, SEED  # noqa: E402
from probe import RES, ROOT  # noqa: E402

CACHE_DIR = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
DECT = CACHE_DIR / "realtime_flag_rows.parquet"
OUTROWS = CACHE_DIR / "field_reading_rows.parquet"                      # not in git
T_REF = pd.Timestamp("2018-01-01")
OFFS = (12, 24)
BACK, WF = 72, 96
S6 = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac"]
B = 2000
PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=1.0,
              seed=SEED, deterministic=True, num_threads=2, verbose=-1)


def year_feats(Y, R, fips, cust, Ks, rc):
    col = {f: j for j, f in enumerate(fips)}
    y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
    df = load_span(y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8))
    t0 = df.ts.min().floor("h"); NH = int((df.ts.max().floor("h") - t0) / pd.Timedelta(hours=1)) + 1
    q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
    ranq = np.bincount(q, minlength=4 * NH) >= 5
    keep = ranq[q]; df = df[keep]; q = q[keep]
    nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
    j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
    counts = np.zeros((len(fips), NH), np.float64); np.add.at(counts, (jj, q // 4), df.customers_out.to_numpy(float)); del df
    sh = counts / np.maximum(nranh, 1)[None, :]; del counts                 # mean customers out per valid snapshot in the hour
    bad = nranh == 0
    f = np.clip(sh / np.maximum(cust, 1)[:, None], 0, 1).astype(np.float32); f[:, bad] = np.nan
    rb = []
    for K, r_ in zip(Ks, rc):
        x = np.clip((K @ sh) / np.maximum(r_, 1)[:, None], 0, 1).astype(np.float32); x[:, bad] = np.nan; rb.append(x)
    del sh
    off = int((t0 - T_REF) / pd.Timedelta(hours=1))
    ci = R.county.map(col).to_numpy(); okc = pd.notna(ci); ci = np.where(okc, ci, 0).astype(int)
    ts = np.round(R.tstar.to_numpy()).astype(int) - off
    out = {}
    for d in OFFS:
        o = ts + d
        ok = okc & (ts - BACK >= 0) & (o - WF >= 0) & (o + 24 < NH)
        o_ = np.where(ok, o, WF)
        own = f[ci[:, None], (o_[:, None] + np.arange(-(d + BACK), 1)[None, :])]       # [n, d + BACK + 1], ends at o
        with np.errstate(invalid="ignore", all="ignore"):
            M = np.nanmax(np.where(np.isfinite(own), own, -1.0), axis=1); M = np.where(M > 0, M, np.nan)
            fut = f[ci[:, None], (o_[:, None] + np.arange(1, 25)[None, :])]
            nfut = np.isfinite(fut).sum(1)
            a24 = np.where(nfut >= 12, np.nanmean(fut, axis=1) / M, np.nan)
            F = {"logM": np.log(M), "r0": own[:, -1] / M, "r6": own[:, -7] / M, "r12": own[:, -13] / M}
            for k in range(3):
                F[f"g{k}_o"] = np.log1p(100 * rb[k][ci, o_])
            for k in range(2):
                w = rb[k][ci[:, None], (o_[:, None] + np.arange(-WF, 1)[None, :])]           # [n, WF + 1]
                wm = np.where(np.isfinite(w), w, -1.0); Mk = wm.max(1); am = wm.argmax(1)
                F[f"prog{k}"] = np.where(Mk > 0, 1 - w[:, -1] / np.where(Mk > 0, Mk, 1), 0.0)
                F[f"slope{k}"] = np.log1p(100 * w[:, -1]) - np.log1p(100 * w[:, -7])
                F[f"hmax{k}"] = (WF - am).astype(float)
        ts_o = t0 + pd.to_timedelta(o_, unit="h")
        F["hour_o"] = ts_o.hour.to_numpy().astype(float); F["month_o"] = ts_o.month.to_numpy().astype(float)
        F["a24_o"] = a24
        for k_ in F:
            F[k_] = np.where(ok, F[k_], np.nan)
        out[d] = pd.DataFrame(F, index=R.index)
    del f, rb
    return out


def oof_l1(X, y, g):
    from sklearn.model_selection import GroupKFold
    out = np.full(len(y), np.nan); gain = np.zeros(X.shape[1])
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        bst = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), 400); out[te] = bst.predict(X[te]); gain += bst.feature_importance("gain")
    return out, gain / gain.sum()


def boot_gain(ea, eb, g, seed):
    _, gi = np.unique(g, return_inverse=True); A = np.bincount(gi, ea); Bb = np.bincount(gi, eb); rng = np.random.default_rng(seed)
    pt = 1 - A.sum() / Bb.sum(); d = []
    for _ in range(B):
        k = rng.integers(0, len(A), len(A)); d.append(1 - A[k].sum() / Bb[k].sum())
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def analyse(D, d, seed):
    D = D[D[f"a24_o_{d}"].notna() & D[f"logM_{d}"].notna()].reset_index(drop=True)
    j = D.J1_t.to_numpy(); c = D.county.to_numpy(); fin = np.isfinite(j)
    sj = pd.Series(np.where(fin, j, 0.0)).groupby(c).transform("sum").to_numpy(); kj = pd.Series(fin.astype(float)).groupby(c).transform("sum").to_numpy()
    D["J1cty_t"] = np.where(kj - fin > 0, (sj - np.where(fin, j, 0.0)) / np.maximum(kj - fin, 1), np.nan)
    D["msin"] = np.sin(2 * np.pi * D[f"month_o_{d}"] / 12); D["mcos"] = np.cos(2 * np.pi * D[f"month_o_{d}"] / 12)
    own = [f"{v}_{d}" for v in ("logM", "r0", "r6", "r12", "hour_o")] + ["logcust", "msin", "mcos", "year"]
    G = [f"g{k}_o_{d}" for k in range(3)]; S = [f"{s}_t" for s in S6] + ["J1cty_t"]
    Fc = [f"{v}{k}_{d}" for k in range(2) for v in ("prog", "slope", "hmax")]
    y = np.clip(D[f"a24_o_{d}"].to_numpy(), 0, 2); g = D.storm.to_numpy()
    rng = np.random.default_rng(seed); perm = rng.permutation(len(D))
    Xb = D[own + G + S].to_numpy(float); Xf = D[Fc].to_numpy(float)
    pb, _ = oof_l1(Xb, y, g); pn, imp = oof_l1(np.c_[Xb, Xf], y, g); pp, _ = oof_l1(np.c_[Xb, Xf[perm]], y, g)
    eb, en, ep = np.abs(pb - y), np.abs(pn - y), np.abs(pp - y)
    res = {"rows": int(len(D)), "storms": int(len(np.unique(g))), "mean_target": float(y.mean()),
           "mae": {"BASE": float(eb.mean()), "NEW": float(en.mean()), "NULL": float(ep.mean())},
           "NEW_vs_NULL": boot_gain(en, ep, g, seed + 1), "NEW_vs_BASE": boot_gain(en, eb, g, seed + 2),
           "importance_F": {c_: float(v) for c_, v in zip(Fc, imp[len(own + G + S):])}}
    sub = {"still_half_out": D[f"r0_{d}"].to_numpy() >= 0.5, "large": D.logcust.to_numpy() >= np.log(1e4)}
    for k_, m in sub.items():
        res[f"NEW_vs_BASE_{k_}"] = boot_gain(en[m], eb[m], g[m], seed + 3) + [int(m.sum())]
    r = y - pb
    for c_ in Fc:
        x = D[c_].to_numpy(); ok = np.isfinite(x)
        res[f"spearman_{c_}_vs_base_residual"] = float(pd.Series(x[ok]).rank().corr(pd.Series(r[ok]).rank()))
    return res


def main(smoke=False):
    fips, la, lo, cust = county_table()
    Dm = haversine(la, lo, la, lo)
    Ks = [sparse.csr_matrix(((Dm > a) & (Dm <= b)).astype(np.float64)) for a, b in RINGS]; rc = [K @ cust for K in Ks]
    T = pd.read_parquet(DECT)
    T = T[T.tstar.notna()]
    years = [2018] if smoke else sorted(T.year.unique())
    parts = []
    for Y in years:
        R = T[T.year == Y]; out = year_feats(int(Y), R, fips, cust, Ks, rc)
        P = pd.concat([out[d].add_suffix(f"_{d}") for d in OFFS], axis=1); parts.append(P)
        print(Y, f"episodes {len(R)}, target rows o+12 {int(P.a24_o_12.notna().sum())}, o+24 {int(P.a24_o_24.notna().sum())}", flush=True)
    D = T.join(pd.concat(parts), how="inner")
    if smoke:
        cols = [c for c in D.columns if c.endswith("_12")]
        print("smoke:", D.shape); print(D[cols].describe().T[["count", "mean", "min", "max"]].round(3).to_string()); return
    D.to_parquet(OUTROWS)
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (FLD)"}
    for d in OFFS:
        out[f"o_plus_{d}"] = analyse(D, d, SEED + 160 + d)
        print(d, json.dumps(out[f"o_plus_{d}"], indent=1), flush=True)
    m = out["o_plus_12"]
    out["F1"] = bool(m["NEW_vs_NULL"][1] > 0); out["F2"] = bool(m["NEW_vs_BASE"][1] > 0)
    print("F1", out["F1"], "F2", out["F2"])
    (RES / "field_reading.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(smoke=_ARGS[:1] == ["smoke"])
