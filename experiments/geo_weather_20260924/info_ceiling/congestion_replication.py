"""CF-R (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md): independent replication of the within-episode coupling of the
restoration pace to the regional outage burden, on public EAGLE-I county outages 2018-2025 (local files only), with
every episode whose peak falls inside a panel-D storm window removed.
  python congestion_replication.py   -> results/v1/info_ceiling/congestion_replication.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from congestion_fe import demean, wls_cr1
from probe import EXP, FEAT, RES, ROOT

sys.path.insert(0, str(EXP))
EPS, STEP, HOR, PEAK_W = 0.002, 3, 144, 144
SINCE = [6, 12, 24, 48]
NONCONUS = {"02", "15", "60", "66", "69", "72", "78"}
YEARS = [int(a) for a in sys.argv[1:]] or list(range(2018, 2026))
T_ABS0 = pd.Timestamp("2018-01-01")


def county_table():
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]; gz["GEOID"] = gz.GEOID.str.zfill(5)
    cust = pd.read_parquet(ROOT / "data" / "interim" / "eaglei_county_customers_2024.parquet")["customers"]
    cust.index = cust.index.astype(str).str.zfill(5)
    gz = gz[gz.GEOID.isin(cust.index) & ~gz.GEOID.str[:2].isin(NONCONUS)].reset_index(drop=True)
    la, lo = np.radians(gz.INTPTLAT.to_numpy(float)), np.radians(gz.INTPTLONG.to_numpy(float))
    return gz.GEOID.to_numpy(), la, lo, cust.reindex(gz.GEOID).to_numpy(float)


def haversine(la1, lo1, la2, lo2):
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la1[:, None] - la2[None, :]) / 2) ** 2
                                          + np.cos(la1[:, None]) * np.cos(la2[None, :]) * np.sin((lo1[:, None] - lo2[None, :]) / 2) ** 2))


def panel_windows():
    z = np.load(FEAT, allow_pickle=False)
    o = pd.to_datetime(pd.Series(z["origin"].astype(str)).unique())
    return [(t - pd.Timedelta(hours=72), t + pd.Timedelta(hours=144)) for t in o]


def load_span(t0, t1):
    parts = []
    for yy in range(t0.year, (t1 - pd.Timedelta(minutes=1)).year + 1):
        f = ROOT / "data" / "interim" / f"eaglei_outages_{yy}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f, columns=["fips", "ts", "customers_out"], filters=[("ts", ">=", t0), ("ts", "<", t1)]))
    df = pd.concat(parts, ignore_index=True)
    df["fips"] = df.fips.astype(str).str.zfill(5)
    return df.dropna(subset=["customers_out"])


def main() -> None:
    from build_train_mask import flags
    fips, la, lo, cust = county_table(); C = len(fips); col = {f: j for j, f in enumerate(fips)}
    D = haversine(la, lo, la, lo)
    K = sparse.csr_matrix(((D > 50) & (D <= 150)).astype(np.float64)); ring_cust = K @ cust
    big = cust >= 1000
    wins = panel_windows()
    first_ts, last_ts = None, None
    rec, plc, stats = [], [], {"episodes_found": 0, "excluded_panel_window": 0, "excluded_edges": 0, "excluded_service": 0, "episodes_used": 0}
    rng = np.random.default_rng(20261210); cl_offset = 0; ep_offset = 0
    for Y in YEARS:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        t0, t1 = y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8)
        df = load_span(t0, t1)
        if df.empty:
            continue
        lo_ts, hi_ts = df.ts.min(), df.ts.max()
        first_ts = lo_ts if first_ts is None else min(first_ts, lo_ts); last_ts = hi_ts if last_ts is None else max(last_ts, hi_ts)
        t0 = lo_ts.floor("h"); NH = int((hi_ts.floor("h") - t0) / pd.Timedelta(hours=1)) + 1
        q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        ranq = np.bincount(q, minlength=4 * NH) >= 5                                   # collection ran (>= 5 counties)
        keep = ranq[q]; df = df[keep]; q = q[keep]
        nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
        j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
        h = q // 4
        counts = np.zeros((C, NH), np.float64); np.add.at(counts, (jj, h), df.customers_out.to_numpy(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan)
            ring = np.where(nranh[None, :] > 0, (K @ counts) / np.maximum(nranh, 1)[None, :] / np.maximum(ring_cust, 1)[:, None], np.nan)
        f = np.clip(f, 0, 1); ring = np.clip(ring, 0, 1)
        pos = df.customers_out.to_numpy() > 0; day0 = t0.floor("D")
        dd = ((df.ts[pos] - day0) / pd.Timedelta(days=1)).astype(int).to_numpy()
        ND = int((hi_ts.floor("D") - day0) / pd.Timedelta(days=1)) + 1
        posday = np.zeros((C, ND), bool); posday[jj[pos], dd] = True
        del counts, df
        # peaks: f >= 5%, observed, the maximum within +-144 h (strict on the left), peak hour inside year Y
        fv = np.where(np.isnan(f), -1.0, f)
        trail = maximum_filter1d(fv, PEAK_W, axis=1, origin=(PEAK_W - 1) // 2, mode="constant", cval=-1.0)   # max fv[k-143..k]
        lead = maximum_filter1d(fv, PEAK_W, axis=1, origin=-(PEAK_W // 2), mode="constant", cval=-1.0)      # max fv[k..k+143]
        left = np.full_like(fv, -1.0); left[:, 1:] = trail[:, :-1]                                          # max fv[h-144..h-1]
        right = np.full_like(fv, -1.0); right[:, :-1] = lead[:, 1:]                                         # max fv[h+1..h+144]
        del trail, lead
        hy0, hy1 = int((y0 - t0) / pd.Timedelta(hours=1)), int((y1 - t0) / pd.Timedelta(hours=1))
        cand = (fv >= .05) & (fv > left) & (fv >= right) & big[:, None]
        cand[:, :max(hy0, 0)] = False; cand[:, hy1:] = False
        cc, pp = np.where(cand)
        stats["episodes_found"] += len(cc)
        pt = t0 + pd.to_timedelta(pp, unit="h")
        inwin = np.zeros(len(cc), bool)
        for a_, b_ in wins:
            inwin |= (pt >= a_) & (pt <= b_)
        edge = (pt < first_ts + pd.Timedelta(days=30)) | (pp + HOR + 1 >= NH)
        svc = np.zeros(len(cc), bool)
        for e in range(len(cc)):
            d1 = int(((pt[e] - pd.Timedelta(hours=72)).floor("D") - day0) / pd.Timedelta(days=1))
            svc[e] = d1 > 0 and posday[cc[e], max(d1 - 30, 0):d1].any()
        stats["excluded_panel_window"] += int(inwin.sum()); stats["excluded_edges"] += int((~inwin & edge).sum())
        stats["excluded_service"] += int((~inwin & ~edge & ~svc).sum())
        use = ~inwin & ~edge & svc; cc, pp = cc[use], pp[use]; pt = pt[use]
        ne = len(cc); stats["episodes_used"] += ne
        print(Y, f"hours {NH}, observed-hour share {float((nranh > 0).mean()):.3f}, f>=5% cells {int((fv >= .05).sum())}, peaks {len(inwin)}, "
              f"in panel windows {int(inwin.sum())}, edge {int(edge.sum())}, no service {int((~svc).sum())}, used {ne}", flush=True)
        if ne == 0:
            continue
        # storms: episodes <= 24 h and <= 300 km apart, connected components
        parent = np.arange(ne)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        order = np.argsort(pp, kind="stable")
        for ia in range(ne):
            a = order[ia]; ib = ia + 1
            while ib < ne and pp[order[ib]] - pp[a] <= 24:
                b = order[ib]
                if D[cc[a], cc[b]] <= 300:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
                ib += 1
        roots = np.array([find(a) for a in range(ne)]); _, clus = np.unique(roots, return_inverse=True)
        perms = []
        for r in range(20):
            pm = np.arange(ne)
            for g in np.unique(clus):
                ix = np.where(clus == g)[0]; pm[ix] = rng.permutation(ix)
            perms.append(pm)
        perms = np.array(perms)
        habs0 = int((t0 - T_ABS0) / pd.Timedelta(hours=1))
        for e in range(ne):
            c, P = cc[e], pp[e]; thr = max(.005, .1 * f[c, P])
            seg = f[c, P - 1:P + HOR + 2]; ob = np.isfinite(seg)
            bad = np.zeros(len(seg), bool)
            for v in flags(np.nan_to_num(seg)[None, :], ob[None, :]).values():
                bad |= v[0]
            t = P
            while t + STEP <= P + HOR:
                a_, b_ = f[c, t], f[c, t + STEP]
                if np.isfinite(a_) and np.isfinite(b_):
                    if a_ < thr:
                        break
                    if not bad[t - P + 1:t - P + 1 + STEP + 1].any() and np.isfinite(ring[c, t]):
                        rec.append((ep_offset + e, cl_offset + clus[e], habs0 + t, np.log(b_ + EPS) - np.log(a_ + EPS), np.log(a_ + EPS), t - P,
                                    np.log1p(100 * ring[c, t])))
                        plc.append(np.log1p(100 * np.nan_to_num(ring[cc[perms[:, e]], t])))
                t += STEP
        cl_offset += int(clus.max()) + 1; ep_offset += ne
        print(Y, f"episodes {ne}, storms {int(clus.max()) + 1}, steps so far {len(rec)}", flush=True)
        del f, ring, fv, left, right, posday
    R = np.array(rec, float); PL = np.array(plc, float)
    ep, cl, tabs = R[:, 0].astype(int), R[:, 1].astype(int), R[:, 2].astype(int)
    dy, ls, since, x = R[:, 3], R[:, 4], R[:, 5], R[:, 6:7]
    _, ep_id = np.unique(ep, return_inverse=True); _, cl_id = np.unique(cl, return_inverse=True)
    _, sb_id = np.unique(cl.astype(np.int64) * 100000 + tabs // 6, return_inverse=True)
    ctrl = np.c_[ls, np.stack([(since >= a_) for a_ in SINCE], 1).astype(float)]
    wt = np.ones(len(dy))
    out = {"design": "notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md (CF-R)", **stats, "steps": int(len(dy)),
           "episodes_with_steps": int(len(np.unique(ep))), "storms_with_steps": int(len(np.unique(cl))), "x_mean": float(x.mean()), "specs": {}}
    for fe in ("A", "B"):
        groups = [ep_id] if fe == "A" else [ep_id, sb_id]
        Z = demean(np.c_[dy, x, ctrl], groups, wt); b, se, qq = wls_cr1(Z[:, 0], Z[:, 1:], wt, cl_id)
        out["specs"][fe] = {"x": [float(b[0]), float(b[0] - qq * se[0]), float(b[0] + qq * se[0])],
                            "own_log_stock": [float(b[1]), float(b[1] - qq * se[1]), float(b[1] + qq * se[1])]}
        pv = []
        for r in range(PL.shape[1]):
            Zp = demean(np.c_[dy, PL[:, r:r + 1], ctrl], groups, wt); bp, _, _ = wls_cr1(Zp[:, 0], Zp[:, 1:], wt, cl_id); pv.append(float(bp[0]))
        out["specs"][fe]["placebo"] = {"mean": float(np.mean(pv)), "sd": float(np.std(pv)), "min": float(np.min(pv)), "max": float(np.max(pv))}
        print(fe, out["specs"][fe], flush=True)
    a_, b_ = out["specs"]["A"]["x"], out["specs"]["B"]["x"]
    out["verdict"] = "replicated" if a_[1] > 0 and b_[1] > 0 else "not replicated"
    print({k: v for k, v in out.items() if k not in ("specs",)})
    (RES / "congestion_replication.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
