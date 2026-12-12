"""R2K (notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md): is the event's restoration field revealed by the event's own early
recovery? Context of a county-episode at origin T = other counties within 300 km (>= 1000 customers) whose maximum over the past
72 h is >= 5 % and was reached at least 3 h before T; features from their observed recovery up to T (past data only, no storm labels).
Origins: the county's own peak (primary; target A24 as in R2R) and 12 h after it (target = the next 24 h; the county's own first 12 h
of recovery in every arm).
  python regional_context.py smoke [years]   (row and pair counts only)
  python regional_context.py                 -> results/v1/info_ceiling/regional_context.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb  # noqa: F401   (load its OpenMP runtime first)
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, haversine, load_span  # noqa: E402
from regional_restoration_r2 import RINGS, ROWS, SEED, T_REF, oof  # noqa: E402
from regional_field import build as field_build, correlogram, summarise  # noqa: E402
from probe import RES  # noqa: E402

WIN, LAG, RAD, LSCALE = 72, 3, 300.0, 100.0
DELTAS = (0, 12)
B = 2000
CACHE = ROWS.parent / "regional_context_rows.parquet"           # not in git
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
KF = ["k_n", "k_w", "k_rem", "k_speed", "k_el", "k_near_rem", "k_near_el", "k_near_d"]
OWN = ["own_rem", "own_mean"]


def year_fraction(Y, fips, cust):
    """Hourly outage fraction for the span of year Y, exactly as in regional_restoration_r2.main."""
    col = {f: j for j, f in enumerate(fips)}; C = len(fips)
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
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.clip(np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan), 0, 1)
    return t0, f, counts, nranh


def context(f, ci, T, nb, Dkm):
    """Context features for targets (county ci, hour T) from past data only."""
    W = sliding_window_view(f, WIN + 1, axis=1)                         # W[c, s] = f[c, s : s + WIN + 1]
    ti = np.repeat(np.arange(len(ci)), [len(nb[c]) for c in ci]); cj = np.concatenate([nb[c] for c in ci]) if len(ci) else np.zeros(0, int)
    out = {k: np.full(len(ci), np.nan) for k in KF}; npairs = 0
    rows = []
    for s0 in range(0, len(ti), 200_000):
        a, c = ti[s0:s0 + 200_000], cj[s0:s0 + 200_000]
        w = W[c, T[a] - WIN]; wf = np.where(np.isnan(w), -1.0, w)
        M = wf.max(1); idx = wf.argmax(1); el = WIN - idx; fT = f[c, T[a]]
        k = (M >= .05) & (el >= LAG) & np.isfinite(fT)
        a, c, M, el, fT = a[k], c[k], M[k], el[k], fT[k]
        rem = np.clip(fT / M, 0, 2); d = Dkm[ci[a], c]
        rows.append(np.c_[a, rem, -np.log(np.maximum(rem, .01)) / el, el, d])
        npairs += len(a)
    R = np.concatenate(rows) if rows else np.zeros((0, 5))
    if len(R):
        a = R[:, 0].astype(int); wgt = np.exp(-R[:, 4] / LSCALE); n = np.bincount(a, minlength=len(ci)); sw = np.bincount(a, weights=wgt, minlength=len(ci))
        has = n > 0
        out["k_n"][has] = np.log1p(n[has]); out["k_w"][has] = np.log(sw[has])
        for k_, col in (("k_rem", 1), ("k_speed", 2), ("k_el", 3)):
            out[k_][has] = np.bincount(a, weights=wgt * R[:, col], minlength=len(ci))[has] / sw[has]
        o = np.lexsort((R[:, 4], a)); first = o[np.r_[True, a[o][1:] != a[o][:-1]]]
        out["k_near_rem"][a[first]] = R[first, 1]; out["k_near_el"][a[first]] = R[first, 3]; out["k_near_d"][a[first]] = R[first, 4]
    return out, npairs


def build_rows(years, smoke=False):
    fips, la, lo, cust = county_table(); C = len(fips); col = {f: j for j, f in enumerate(fips)}
    Dkm = haversine(la, lo, la, lo); big = cust >= 1000
    nb = [np.flatnonzero((Dkm[c] > 0) & (Dkm[c] <= RAD) & big) for c in range(C)]
    Ks = [sparse.csr_matrix(((Dkm > a) & (Dkm <= b)).astype(np.float64)) for a, b in RINGS]; rc = [K @ cust for K in Ks]
    rows = pd.read_parquet(ROWS); parts = []
    for Y in years:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        h0, h1 = (y0 - T_REF) / pd.Timedelta(hours=1), (y1 - T_REF) / pd.Timedelta(hours=1)
        R = rows[(rows.tpk >= h0) & (rows.tpk < h1)].copy()
        if R.empty:
            continue
        t0, f, counts, nranh = year_fraction(Y, fips, cust)
        ci = R.county.map(col).to_numpy(int); Pi = (R.tpk.to_numpy() - (t0 - T_REF) / pd.Timedelta(hours=1)).astype(int)
        pk = R.peak.to_numpy()
        for dlt in DELTAS:
            T = Pi + dlt
            Tu, inv = np.unique(T, return_inverse=True)
            sub = counts[:, Tu] / np.maximum(nranh[Tu], 1)[None, :]
            for r, (K, rc_) in enumerate(zip(Ks, rc)):
                R[f"g{r}_d{dlt}"] = np.log1p(100 * np.clip((K @ sub) / np.maximum(rc_, 1)[:, None], 0, 1)[ci, inv])
            ctx, npairs = context(f, ci, T, nb, Dkm)
            for k, v in ctx.items():
                R[f"{k}_d{dlt}"] = v
            if dlt:
                seg = f[ci[:, None], T[:, None] + np.arange(1, 25)[None, :]] / pk[:, None]
                R[f"a24_d{dlt}"] = np.where(np.isfinite(seg).sum(1) >= 12, np.clip(np.nanmean(np.where(np.isfinite(seg), seg, np.nan), 1), 0, 2), np.nan)
                own = f[ci[:, None], Pi[:, None] + np.arange(1, dlt + 1)[None, :]] / pk[:, None]
                R[f"own_rem_d{dlt}"] = np.clip(f[ci, T] / pk, 0, 2)
                R[f"own_mean_d{dlt}"] = np.where(np.isfinite(own).sum(1) >= dlt // 2, np.clip(np.nanmean(np.where(np.isfinite(own), own, np.nan), 1), 0, 2), np.nan)
            print(Y, f"delta {dlt}: rows {len(R)}, context pairs kept {npairs}", flush=True)
        parts.append(R)
        del f, counts
    out = pd.concat(parts)
    if not smoke:
        out.to_parquet(CACHE)
    return out


def gain(y, pa, pb, g, mask, seed):
    """RMSE improvement of prediction a over b on mask; storm bootstrap."""
    y, pa, pb, g = y[mask], pa[mask], pb[mask], g[mask]
    _, gi = np.unique(g, return_inverse=True); NG = gi.max() + 1
    sa, sb = np.bincount(gi, weights=(y - pa) ** 2, minlength=NG), np.bincount(gi, weights=(y - pb) ** 2, minlength=NG)
    pt = 1 - np.sqrt(sa.sum() / sb.sum()); rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, NG, NG), minlength=NG); d.append(1 - np.sqrt((w * sa).sum() / (w * sb).sum()))
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def analyse(Dall: pd.DataFrame) -> None:
    out = {"design": "notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md (R2K)", "origins": {}}
    rng = np.random.default_rng(SEED)
    for dlt in DELTAS:
        tgt = "a24" if dlt == 0 else f"a24_d{dlt}"
        D = Dall[Dall[tgt].notna()].reset_index(drop=True)
        y, g = D[tgt].to_numpy(), D.storm.to_numpy()
        base = P + [f"g{r}_d{dlt}" for r in range(3)] + ([f"{o}_d{dlt}" for o in OWN] if dlt else [])
        kc = [f"{k}_d{dlt}" for k in KF]
        has = D[f"k_n_d{dlt}"].notna().to_numpy()
        Kp = D[kc].to_numpy().copy(); idx = np.flatnonzero(has); Kp[idx] = Kp[rng.permutation(idx)]
        Xb = D[base].to_numpy(); pred = {"base": oof(Xb, y, g), "+context": oof(np.c_[Xb, D[kc].to_numpy()], y, g),
                                         "+permuted context": oof(np.c_[Xb, Kp], y, g)}
        r2 = {k: float(1 - ((y[has] - v[has]) ** 2).sum() / ((y[has] - y[has].mean()) ** 2).sum()) for k, v in pred.items()}
        res = {"rows": int(len(D)), "rows_with_context": int(has.sum()), "coverage": float(has.mean()), "oof_r2_on_context_rows": r2,
               "context_vs_permuted": gain(y, pred["+context"], pred["+permuted context"], g, has, SEED + 10 + dlt),
               "context_vs_base": gain(y, pred["+context"], pred["base"], g, has, SEED + 20 + dlt),
               "context_vs_permuted_all_rows": gain(y, pred["+context"], pred["+permuted context"], g, np.ones(len(y), bool), SEED + 30 + dlt)}
        res["revealed"] = bool(res["context_vs_permuted"][1] > 0)
        out["origins"][f"delta_{dlt}h"] = res
        print(f"delta {dlt} h | rows {len(D)} with context {has.sum()} ({100 * has.mean():.1f}%) | R2 on context rows",
              {k: round(v, 3) for k, v in r2.items()}, "| vs permuted", [round(100 * x, 1) for x in res["context_vs_permuted"]],
              "| vs base", [round(100 * x, 1) for x in res["context_vs_base"]], "| all rows vs permuted", [round(100 * x, 1) for x in res["context_vs_permuted_all_rows"]], flush=True)
        if dlt == 0:                                                      # K4: does the context absorb the field left after the burden?
            e = y - pred["+context"]; z = (e - e.mean()) / e.std()
            X = field_build(D); s = summarise(correlogram(z, D, X), SEED + 40)["all"]
            prev = json.loads((RES / "regional_field.json").read_text())["residuals"]["e_PR"]["all"]
            out["K4"] = {b: dict(field_with_context=s[b]["field"], ci=s[b]["ci"], field_after_burden=prev[b]["field"],
                                 absorbed_share=1 - s[b]["field"] / prev[b]["field"]) for b in ("0-50", "50-150")}
            print("K4", {b: (round(v["field_with_context"], 3), round(v["absorbed_share"], 2)) for b, v in out["K4"].items()}, flush=True)
    out["K1_revealed_at_peak"] = out["origins"]["delta_0h"]["revealed"]
    out["K2_beyond_own_first_12h"] = out["origins"]["delta_12h"]["revealed"]
    print("K1:", out["K1_revealed_at_peak"], "| K2:", out["K2_beyond_own_first_12h"])
    (RES / "regional_context.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[:1] == ["smoke"]:
        D = build_rows([int(a) for a in _ARGS[1:]] or [2018], smoke=True)
        print("smoke:", D.shape, "| a24 non-missing", int(D.a24.notna().sum()), "| a24_d12 non-missing", int(D.a24_d12.notna().sum()),
              "| burden at the peak equals R2R:", bool(np.allclose(D[["g0_d0", "g1_d0", "g2_d0"]].to_numpy(), D[["g0", "g1", "g2"]].to_numpy())))
    else:
        analyse(build_rows(list(range(2018, 2026))))
