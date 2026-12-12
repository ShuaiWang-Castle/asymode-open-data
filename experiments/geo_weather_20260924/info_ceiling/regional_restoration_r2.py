"""R2R (notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md): independent replication of "the restoration speed is set
by the region" on EAGLE-I 2018-2025, sample I (CF-R episodes, peaks outside the panel-D windows). No model training
beyond the registered LightGBM; no weather.
  python regional_restoration_r2.py   -> results/v1/info_ceiling/regional_restoration_r2.json
  python regional_restoration_r2.py rows  -> the county-episode table with ids and locations (ROWS, not in git; for R2F)
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb          # before anything that may load another OpenMP runtime
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import maximum_filter1d

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                # congestion_replication parses sys.argv when imported
from congestion_replication import HOR, PEAK_W, county_table, haversine, load_span, panel_windows  # noqa: E402
from congestion_structure import STEPS, clusters  # noqa: E402
from probe import RES  # noqa: E402

RINGS = [(0.0, 50.0), (50.0, 150.0), (150.0, 300.0)]
PCLS = [.05, .10, .25, np.inf]                 # own peak classes 5-10, 10-25, >= 25 %
BCLS = [0.0, .005, .02, .05, np.inf]           # 0-150 km burden classes < 0.5, 0.5-2, 2-5, >= 5 %
PARAMS = dict(objective="regression", num_leaves=31, min_data_in_leaf=50, learning_rate=0.05, feature_fraction=0.9,
              bagging_seed=0, feature_fraction_seed=0, seed=0, deterministic=True, num_threads=2, verbose=-1)
ROUNDS, SEED, B = 400, 20261211, 2000
ROWS = STEPS.parent / "regional_restoration_rows.parquet"                 # not in git
T_REF = pd.Timestamp("2018-01-01")


def main(years: list, smoke: bool = False, save_rows: bool = False) -> None:
    fips, la, lo, cust = county_table(); C = len(fips); col = {f: j for j, f in enumerate(fips)}
    D = haversine(la, lo, la, lo)
    Ks = [sparse.csr_matrix(((D > a) & (D <= b)).astype(np.float64)) for a, b in RINGS]
    K150 = sparse.csr_matrix(((D > 0) & (D <= 150)).astype(np.float64))
    rc = [K @ cust for K in Ks]; rc150 = K150 @ cust
    big = cust >= 1000
    wins = panel_windows()
    first_ts = None
    rows = []
    cl_off = 0
    for Y in years:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        t0, t1 = y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8)
        df = load_span(t0, t1)
        if df.empty:
            continue
        lo_ts, hi_ts = df.ts.min(), df.ts.max()
        first_ts = lo_ts if first_ts is None else min(first_ts, lo_ts)
        t0 = lo_ts.floor("h"); NH = int((hi_ts.floor("h") - t0) / pd.Timedelta(hours=1)) + 1
        q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        ranq = np.bincount(q, minlength=4 * NH) >= 5
        keep = ranq[q]; df = df[keep]; q = q[keep]
        nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
        j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
        h = q // 4
        counts = np.zeros((C, NH), np.float64); np.add.at(counts, (jj, h), df.customers_out.to_numpy(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.clip(np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan), 0, 1)
        pos = df.customers_out.to_numpy() > 0; day0 = t0.floor("D")
        dd = ((df.ts[pos] - day0) / pd.Timedelta(days=1)).astype(int).to_numpy()
        ND = int((hi_ts.floor("D") - day0) / pd.Timedelta(days=1)) + 1
        posday = np.zeros((C, ND), bool); posday[jj[pos], dd] = True
        del df
        fv = np.where(np.isnan(f), -1.0, f)
        trail = maximum_filter1d(fv, PEAK_W, axis=1, origin=(PEAK_W - 1) // 2, mode="constant", cval=-1.0)
        lead = maximum_filter1d(fv, PEAK_W, axis=1, origin=-(PEAK_W // 2), mode="constant", cval=-1.0)
        left = np.full_like(fv, -1.0); left[:, 1:] = trail[:, :-1]
        right = np.full_like(fv, -1.0); right[:, :-1] = lead[:, 1:]
        del trail, lead
        hy0, hy1 = int((y0 - t0) / pd.Timedelta(hours=1)), int((y1 - t0) / pd.Timedelta(hours=1))
        cand = (fv >= .05) & (fv > left) & (fv >= right) & big[:, None]
        cand[:, :max(hy0, 0)] = False; cand[:, hy1:] = False
        del fv, left, right
        ca, pa = np.where(cand); del cand
        pt = t0 + pd.to_timedelta(pa, unit="h")
        inwin = np.zeros(len(ca), bool)
        for a_, b_ in wins:
            inwin |= (pt >= a_) & (pt <= b_)
        edge = (pt < first_ts + pd.Timedelta(days=30)) | (pa + HOR + 1 >= NH)
        svc = np.zeros(len(ca), bool)
        for e in range(len(ca)):
            d1 = int(((pt[e] - pd.Timedelta(hours=72)).floor("D") - day0) / pd.Timedelta(days=1))
            svc[e] = d1 > 0 and posday[ca[e], max(d1 - 30, 0):d1].any()
        iI = np.where(~edge & svc & ~inwin)[0]
        cl = clusters(ca[iI], pa[iI], D)
        # regional burden at the peak hour only (sparse products on the needed columns)
        hrs = np.unique(pa[iI])
        sub = counts[:, hrs] / np.maximum(nranh[hrs], 1)[None, :]
        rb = [np.clip((K @ sub) / np.maximum(r_, 1)[:, None], 0, 1) for K, r_ in zip(Ks, rc)]
        r150 = np.clip((K150 @ sub) / np.maximum(rc150, 1)[:, None], 0, 1)
        hix = {hh: i for i, hh in enumerate(hrs)}
        for n_, e in enumerate(iI):
            c, P = ca[e], pa[e]; fp = f[c, P]; seg = f[c, P + 1:P + 25] / fp
            nobs = int(np.isfinite(seg).sum())
            a24 = float(np.clip(np.nanmean(seg), 0, 2)) if nobs >= 12 else np.nan
            r24 = float(np.clip(seg[23], 0, 2)) if np.isfinite(seg[23]) else np.nan
            k = hix[P]; ts = pt[e]
            rows.append(dict(storm=cl_off + int(cl[n_]), year=Y, a24=a24, r24=r24, logpeak=float(np.log(fp)), logcust=float(np.log(cust[c])),
                             hour=int(ts.hour), msin=float(np.sin(2 * np.pi * ts.month / 12)), mcos=float(np.cos(2 * np.pi * ts.month / 12)),
                             peak=float(fp), b150=float(r150[c, k]), county=str(fips[c]), lat=float(np.degrees(la[c])),
                             lon=float(np.degrees(lo[c])), tpk=float((ts - T_REF) / pd.Timedelta(hours=1)),
                             **{f"g{i}": float(np.log1p(100 * rb[i][c, k])) for i in range(len(RINGS))}))
        cl_off += int(cl.max()) + 1 if len(iI) else 0
        print(Y, f"sample I episodes {len(iI)}, rows so far {len(rows)}", flush=True)
        del f, counts, posday, sub
    if save_rows:                                                        # input table for R2F; no model, no result
        Dd = pd.DataFrame(rows); Dd.to_parquet(ROWS); print("saved", Dd.shape, "->", ROWS.name)
        return
    if smoke:                                                            # build check only: no model, no result
        Dd = pd.DataFrame(rows)
        print("smoke:", Dd.shape, "| a24 non-missing", int(Dd.a24.notna().sum()), "| r24 non-missing", int(Dd.r24.notna().sum()),
              "| non-finite features", int((~np.isfinite(Dd[["logpeak", "logcust", "g0", "g1", "g2", "b150"]].to_numpy())).sum()))
        return
    analyse(pd.DataFrame(rows))


def oof(X, y, groups):
    from sklearn.model_selection import GroupKFold
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), ROUNDS); pred[te] = m.predict(X[te])
    return pred


def analyse(Dd: pd.DataFrame) -> None:
    P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]; G = ["g0", "g1", "g2"]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(Dd)); Gp = Dd[G].to_numpy()[perm]
    out = {"design": "notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md (R2R)", "episodes": int(len(Dd)),
           "storms": int(Dd.storm.nunique()), "targets": {}}
    for tgt in ("r24", "a24"):
        ok = Dd[tgt].notna().to_numpy(); S = Dd[ok].reset_index(drop=True); y = S[tgt].to_numpy(); g = S.storm.to_numpy()
        Xs = {"P": S[P].to_numpy(), "P+region": S[P + G].to_numpy(), "P+permuted": np.c_[S[P].to_numpy(), Gp[ok]],
              "region only": S[G].to_numpy()}
        pr = {k: oof(X, y, g) for k, X in Xs.items()}
        r2 = {k: float(1 - ((y - v) ** 2).sum() / ((y - y.mean()) ** 2).sum()) for k, v in pr.items()}
        _, gi = np.unique(g, return_inverse=True); NG = gi.max() + 1
        se = {k: np.bincount(gi, weights=(y - v) ** 2, minlength=NG) for k, v in pr.items()}
        cnt = np.bincount(gi, minlength=NG).astype(float)
        bs = np.random.default_rng(SEED + 1)
        def gain(a, b):                                                  # RMSE improvement of a over b, storm bootstrap
            pt_ = 1 - np.sqrt(se[a].sum() / cnt.sum()) / np.sqrt(se[b].sum() / cnt.sum()); d = []
            for _ in range(B):
                w = np.bincount(bs.integers(0, NG, NG), minlength=NG)
                d.append(1 - np.sqrt((w * se[a]).sum() / (w * cnt).sum()) / np.sqrt((w * se[b]).sum() / (w * cnt).sum()))
            return [float(pt_), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
        res = {"n": int(ok.sum()), "storms": int(NG), "oof_r2": r2,
               "region_vs_permuted": gain("P+region", "P+permuted"), "region_vs_P": gain("P+region", "P")}
        res["replicated"] = bool(res["region_vs_permuted"][1] > 0)
        out["targets"][tgt] = res
        print(tgt, res["n"], "units |", {k: round(v, 3) for k, v in r2.items()}, "| vs permuted", [round(100 * x, 1) for x in res["region_vs_permuted"]],
              "| vs P", [round(100 * x, 1) for x in res["region_vs_P"]], flush=True)
    S = Dd[Dd.a24.notna()]
    pc = np.digitize(S.peak.to_numpy(), PCLS[1:-1]); bc = np.digitize(S.b150.to_numpy(), BCLS[1:-1])
    tab = {}
    for i, pn in enumerate(("5-10%", "10-25%", ">=25%")):
        tab[pn] = {bn: [round(float(S.a24.to_numpy()[(pc == i) & (bc == k)].mean()), 3) if ((pc == i) & (bc == k)).any() else None,
                        int(((pc == i) & (bc == k)).sum())] for k, bn in enumerate(("<0.5%", "0.5-2%", "2-5%", ">=5%"))}
        print("A24", pn, tab[pn], flush=True)
    out["a24_table"] = tab
    (RES / "regional_restoration_r2.json").write_text(json.dumps(out, indent=1) + "\n")
    replicated = all(out["targets"][t]["replicated"] for t in ("r24", "a24"))
    out["verdict"] = "replicated" if replicated else "not replicated"
    (RES / "regional_restoration_r2.json").write_text(json.dumps(out, indent=1) + "\n")
    print("verdict:", out["verdict"])


if __name__ == "__main__":
    if _ARGS[:1] == ["rows"]:
        main([int(a) for a in _ARGS[1:]] or list(range(2018, 2026)), save_rows=True)
    elif _ARGS[:1] == ["smoke"]:
        main([int(a) for a in _ARGS[1:]], smoke=True)
    else:
        main([int(a) for a in _ARGS] or list(range(2018, 2026)))
