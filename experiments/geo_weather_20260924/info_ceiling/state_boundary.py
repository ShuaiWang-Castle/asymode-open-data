"""BND (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, BND section): is the regional slowdown cut by state lines?
For each sample-I episode the 0-150 km regional burden at the peak hour is split into the part in the county's own state
(same) and the part in other states (other). Weather and roads do not stop at state lines; utilities, their crews and
state emergency management mostly do. Border episodes: the other-state share of the ring's customers is in [0.1, 0.9].
Within-storm OLS (storm fixed effects) of the first-day remaining share A24 on log peak share, log customers, hour (sin,
cos), x_same = log1p(100 b_same), x_other = log1p(100 b_other) and the customer-weighted mean distance of each side.
Placebo boundaries: K-means partitions of county centroids into 49 compact "states" (5 seeds), same rule and model; they
calibrate what a boundary of the same geometry does without any organisational meaning (closer neighbours on one's own
side). Storm-cluster bootstrap (2,000), paired across partitions.
  python state_boundary.py smoke   one year, shapes only
  python state_boundary.py         -> results/v1/info_ceiling/state_boundary.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, haversine, load_span  # noqa: E402
from regional_restoration_r2 import SEED  # noqa: E402
from probe import RES, ROOT  # noqa: E402

CACHE_DIR = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
GEOM = CACHE_DIR / "regional_geometry_rows.parquet"
DIPS = CACHE_DIR / "regional_dip_flags.parquet"
OUTROWS = CACHE_DIR / "state_boundary_rows.parquet"                     # not in git
T_REF = pd.Timestamp("2018-01-01")
N_FAKE, K_FAKE, B, R = 5, 49, 2000, 150.0
BANDS = [(0.0, 50.0), (50.0, 150.0)]


def partitions(fips, la, lo):
    from sklearn.cluster import KMeans
    parts = {"state": np.array([f[:2] for f in fips])}
    xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    for s in range(N_FAKE):
        parts[f"fake{s}"] = KMeans(n_clusters=K_FAKE, n_init=4, random_state=SEED + s).fit_predict(xyz).astype(str)
    return parts


def kernels(D, cust, lab):
    same = lab[:, None] == lab[None, :]
    out = {}
    for side, m in (("same", same), ("other", ~same)):
        K = sparse.csr_matrix(((D > 0) & (D <= R) & m).astype(np.float64)); mass = K @ cust
        Kd = sparse.csr_matrix(np.where((D > 0) & (D <= R) & m, D, 0.0))
        out[side] = (K, mass, (Kd @ cust) / np.maximum(mass, 1))
        for i, (a, b) in enumerate(BANDS):
            Kb = sparse.csr_matrix(((D > a) & (D <= b) & m).astype(np.float64)); out[f"{side}{i}"] = (Kb, Kb @ cust, None)
    return out


def year_rows(Y, R_, fips, cust, KS):
    col = {f: j for j, f in enumerate(fips)}
    y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
    df = load_span(y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8))
    t0 = df.ts.min().floor("h"); NH = int((df.ts.max().floor("h") - t0) / pd.Timedelta(hours=1)) + 1
    q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
    ranq = np.bincount(q, minlength=4 * NH) >= 5
    keep = ranq[q]; df = df[keep]; q = q[keep]
    nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
    j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
    off = int((t0 - T_REF) / pd.Timedelta(hours=1))
    P = np.round(R_.tpk.to_numpy()).astype(int) - off; ci = R_.county.map(col).to_numpy().astype(int)
    hrs, inv = np.unique(P, return_inverse=True)
    hh = q // 4; sel = np.isin(hh, hrs)
    counts = np.zeros((len(fips), len(hrs)), np.float64)
    np.add.at(counts, (jj[sel], np.searchsorted(hrs, hh[sel])), df.customers_out.to_numpy(float)[sel]); del df
    sub = counts / np.maximum(nranh[hrs], 1)[None, :]
    out = {}
    for pn, ks in KS.items():
        for side in ("same", "other", "same0", "other0", "same1", "other1"):
            K, mass, _ = ks[side]
            b = (K @ sub) / np.maximum(mass, 1)[:, None]
            v = np.clip(b[ci, inv], 0, 1); v = np.where(mass[ci] > 0, v, np.nan)
            out[f"x_{side}_{pn}"] = np.log1p(100 * v)
            out[f"m_{side}_{pn}"] = mass[ci]
        out[f"d_same_{pn}"] = ks["same"][2][ci]; out[f"d_other_{pn}"] = ks["other"][2][ci]
    return pd.DataFrame(out, index=R_.index)


def grams(D, pn, y, extra=()):
    share = D[f"m_other_{pn}"] / (D[f"m_same_{pn}"] + D[f"m_other_{pn}"])
    m = (share >= .1) & (share <= .9) & D[y].notna() & D[f"x_same_{pn}"].notna() & D[f"x_other_{pn}"].notna()
    for e in extra:
        m &= e
    S = D[m].copy()
    S["hsin"] = np.sin(2 * np.pi * S.hour / 24); S["hcos"] = np.cos(2 * np.pi * S.hour / 24)
    cols = ["logpeak", "logcust", "hsin", "hcos", f"d_same_{pn}", f"d_other_{pn}", f"x_same_{pn}", f"x_other_{pn}"]
    S = S[S.groupby("storm")[y].transform("size") >= 2]
    X = S[cols].to_numpy(float); yy = S[y].to_numpy(float); g = S.storm.to_numpy()
    _, gi = np.unique(g, return_inverse=True); ns = gi.max() + 1
    cnt = np.bincount(gi)
    X = X - (np.stack([np.bincount(gi, X[:, k]) for k in range(X.shape[1])], 1) / cnt[:, None])[gi]
    yy = yy - (np.bincount(gi, yy) / cnt)[gi]
    XtX = np.zeros((ns, X.shape[1], X.shape[1])); Xty = np.zeros((ns, X.shape[1]))
    np.add.at(XtX, gi, X[:, :, None] * X[:, None, :]); np.add.at(Xty, gi, X * yy[:, None])
    return dict(XtX=XtX, Xty=Xty, storms=np.unique(g), rows=int(len(S)), cols=cols)


def beta(G, w=None):
    A = G["XtX"].sum(0) if w is None else np.einsum("s,sij->ij", w, G["XtX"])
    b = G["Xty"].sum(0) if w is None else np.einsum("s,si->i", w, G["Xty"])
    return np.linalg.solve(A, b)


def estimate(D, y, extra=(), pnames=None):
    pnames = pnames or (["state"] + [f"fake{s}" for s in range(N_FAKE)])
    Gs = {pn: grams(D, pn, y, extra) for pn in pnames}
    allst = np.unique(np.concatenate([G["storms"] for G in Gs.values()]))
    idx = {pn: np.searchsorted(allst, G["storms"]) for pn, G in Gs.items()}
    pt = {pn: beta(G) for pn, G in Gs.items()}
    rng = np.random.default_rng(SEED + 170); draws = {pn: [] for pn in pnames}
    for _ in range(B):
        w_all = np.bincount(rng.integers(0, len(allst), len(allst)), minlength=len(allst)).astype(float)
        for pn, G in Gs.items():
            draws[pn].append(beta(G, w_all[idx[pn]]))
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]  # noqa: E731
    res = {}
    for pn in pnames:
        bt = np.array(draws[pn]); b = pt[pn]
        res[pn] = {"rows": Gs[pn]["rows"], "storms": int(len(Gs[pn]["storms"])), "beta_same": [float(b[-2]), *q(bt[:, -2])],
                   "beta_other": [float(b[-1]), *q(bt[:, -1])], "delta": [float(b[-2] - b[-1]), *q(bt[:, -2] - bt[:, -1])],
                   "beta_dist_same": float(b[4]), "beta_dist_other": float(b[5])}
    if "state" in pnames and len(pnames) > 1:
        dr = np.array(draws["state"]); dr = dr[:, -2] - dr[:, -1]
        fk = np.mean([np.array(draws[p])[:, -2] - np.array(draws[p])[:, -1] for p in pnames if p != "state"], 0)
        res["delta_state_minus_placebo"] = [float(res["state"]["delta"][0] - np.mean([res[p]["delta"][0] for p in pnames if p != "state"])), *q(dr - fk)]
    return res


def main(smoke=False):
    fips, la, lo, cust = county_table()
    D_ = haversine(la, lo, la, lo)
    parts = partitions(fips, la, lo)
    KS = {pn: kernels(D_, cust, lab) for pn, lab in parts.items()}
    G = pd.read_parquet(GEOM)[["county", "tpk", "year", "storm", "a24", "logT50", "logpeak", "logcust", "hour", "upd24"]]
    years = [2018] if smoke else sorted(G.year.unique())
    rows = []
    for Y in years:
        R_ = G[G.year == Y]; Fy = year_rows(int(Y), R_, fips, cust, KS); rows.append(Fy)
        sh = Fy.m_other_state / (Fy.m_same_state + Fy.m_other_state)
        print(Y, f"episodes {len(R_)}, border (state) {int(((sh >= .1) & (sh <= .9)).sum())}", flush=True)
    D = G.join(pd.concat(rows), how="inner")
    if smoke:
        print("smoke:", D.shape)
        print(D[[c for c in D.columns if c.endswith("_state") or c.endswith("_fake0")]].describe().T[["count", "mean", "min", "max"]].round(3).to_string())
        return
    D.to_parquet(OUTROWS)
    dips = pd.read_parquet(DIPS)
    flag = (dips.dip0.fillna(0) > 0) | (dips.dipx.fillna(0) > 0)
    nodip = ~D.index.isin(dips.index[flag.to_numpy()])
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (BND)", "main_a24": estimate(D, "a24")}
    m = out["main_a24"]
    out["B1"] = bool(m["state"]["delta"][1] > 0 and m["delta_state_minus_placebo"][1] > 0)
    out["B2"] = bool(m["state"]["beta_other"][1] > 0)
    print("main", json.dumps(m, indent=1), "\nB1", out["B1"], "B2", out["B2"], flush=True)
    out["logT50"] = estimate(D, "logT50")
    out["frequent_update"] = estimate(D, "a24", extra=(D.upd24 >= .5,), pnames=["state"])
    out["no_dip"] = estimate(D, "a24", extra=(pd.Series(nodip, index=D.index),), pnames=["state"])
    for k in ("logT50", "frequent_update", "no_dip"):
        print(k, json.dumps(out[k].get("state"), indent=None), flush=True)
    (RES / "state_boundary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(smoke=_ARGS[:1] == ["smoke"])
