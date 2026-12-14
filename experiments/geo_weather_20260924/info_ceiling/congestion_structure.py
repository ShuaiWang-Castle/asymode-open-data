"""Regional congestion, data evidence against common local shocks (notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md).
EAGLE-I county outages 2018-2025 (local files), the CF-R episodes and steps (congestion_replication.py), no model.
  D1  coupling of the restoration pace to the 50-150 km ring after the storm's damage phase, and the damage side
  D2  distance profile: rings 0-50, 50-150, 150-300, 300-600 km together
  D3  competing distant storms: backlog of another storm >= 800 km away (first peaks > 48 h apart)
  D4  dose-response of the pace to the 50-150 km ring burden (bins)
  python congestion_structure.py   -> results/v1/info_ceiling/congestion_structure.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.ndimage import maximum_filter1d

from congestion_fe import demean

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                # congestion_replication parses sys.argv when imported
from congestion_replication import EPS, HOR, PEAK_W, SINCE, STEP, T_ABS0, county_table, haversine, load_span, panel_windows
from probe import EXP, RES, ROOT

sys.path.insert(0, str(EXP))
RINGS = [(0.0, 50.0), (50.0, 150.0), (150.0, 300.0), (300.0, 600.0)]
FARS = (800.0, 500.0, 1200.0)          # D3 primary distance, then the robustness distances
GAP_H = 48                             # D3: first peaks of the two storms more than 48 h apart
WIN_PRE, WIN_POST = 24, 144            # D3: an episode's window in the competing backlog
QUIET_H = 24                           # D1: t >= the storm's last peak + 24 h
SHIFT = 168                            # D3 placebo: z at t +- 168 h
BINS = [0.0, .001, .005, .01, .02, .05, .10, np.inf]
# AO_EVIDENCE_CACHE redirects every cache built from this path (J11 third-period build); unset = the sample-I cache
EVIDENCE_CACHE = (ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
                  if not os.environ.get("AO_EVIDENCE_CACHE") else type(ROOT)(os.environ["AO_EVIDENCE_CACHE"]))
STEPS = EVIDENCE_CACHE / "congestion_structure_steps.parquet"   # not in git


def cr1(y, X, cl):
    """OLS with cluster-robust CR1 errors (as congestion_fe.wls_cr1 with unit weights, scores summed by cluster)."""
    A = X.T @ X; b = np.linalg.solve(A, X.T @ y); e = y - X @ b
    _, g = np.unique(cl, return_inverse=True); G = g.max() + 1
    U = np.zeros((G, X.shape[1])); np.add.at(U, g, X * e[:, None]); S = U.T @ U
    N, K = len(y), X.shape[1]
    Ai = np.linalg.inv(A); V = Ai @ S @ Ai * (G / (G - 1)) * ((N - 1) / (N - K))
    se = np.sqrt(np.diag(V)); q = stats.t.ppf(.975, G - 1)
    return b, se, q


def clusters(cc, pp, D):
    """Connected components of episodes <= 24 h and <= 300 km apart (the CF-R storm rule)."""
    ne = len(cc); parent = np.arange(ne)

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
    roots = np.array([find(a) for a in range(ne)], dtype=np.int64)
    return np.unique(roots, return_inverse=True)[1] if ne else roots


def main(years: list, smoke: bool = False) -> None:
    from build_train_mask import flags
    fips, la, lo, cust = county_table(); C = len(fips); col = {f: j for j, f in enumerate(fips)}
    D = haversine(la, lo, la, lo)
    Ks = [sparse.csr_matrix(((D > a) & (D <= b)).astype(np.float64)) for a, b in RINGS]
    rcust = [K @ cust for K in Ks]
    big = cust >= 1000
    wins = panel_windows()
    first_ts = None
    R = []                          # one row per step, see `cols`
    cols = ["ep", "clI", "clA", "inpanel", "tabs", "dy", "ls", "since", "x", "r0", "r1", "r2", "r3", "e0", "e2", "e3",
            "b", "quiet", "z800", "z800nogap", "z500", "z1200", "zp", "zm", "quietL"]
    stats_ = {"episodes_F": 0, "episodes_I": 0}
    ep_off = clI_off = clA_off = 0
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
            f = np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan)
            ring = np.where(nranh[None, :] > 0, (Ks[1] @ counts) / np.maximum(nranh, 1)[None, :] / np.maximum(rcust[1], 1)[:, None], np.nan)
        f = np.clip(f, 0, 1); ring = np.clip(ring, 0, 1)
        others = {}
        for r in (0, 2, 3):
            with np.errstate(invalid="ignore", divide="ignore"):
                v = (Ks[r] @ counts) / np.maximum(nranh, 1)[None, :] / np.maximum(rcust[r], 1)[:, None]
            others[r] = np.clip(np.where(nranh[None, :] > 0, v, np.nan), 0, 1).astype(np.float32)
        out_h = counts / np.maximum(nranh, 1)[None, :]                     # customers out per hour (mean over the slots)
        del counts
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
        # all candidate episodes: storms for D3 and for the after-damage rule (D1)
        clA = clusters(ca, pa, D); nA = int(clA.max()) + 1 if len(ca) else 0
        firstA = np.full(nA, np.iinfo(np.int64).max); np.minimum.at(firstA, clA, pa)
        lastA = np.full(nA, -1); np.maximum.at(lastA, clA, pa)
        lab = np.full((C, NH), -1, np.int32)
        for e in np.argsort(pa, kind="stable"):                           # later episodes overwrite earlier ones
            lab[ca[e], max(pa[e] - WIN_PRE, 0):min(pa[e] + WIN_POST + 1, NH)] = clA[e]
        # sample F = all usable episodes; sample I = CF-R (peaks outside the panel-D windows)
        pt = t0 + pd.to_timedelta(pa, unit="h")
        inwin = np.zeros(len(ca), bool)
        for a_, b_ in wins:
            inwin |= (pt >= a_) & (pt <= b_)
        edge = (pt < first_ts + pd.Timedelta(days=30)) | (pa + HOR + 1 >= NH)
        svc = np.zeros(len(ca), bool)
        for e in range(len(ca)):
            d1 = int(((pt[e] - pd.Timedelta(hours=72)).floor("D") - day0) / pd.Timedelta(days=1))
            svc[e] = d1 > 0 and svc_any(posday, ca[e], d1)
        useF = ~edge & svc; useI = useF & ~inwin
        iF = np.where(useF)[0]; iI = np.where(useI)[0]
        clI = np.full(len(ca), -1); clI[iI] = clusters(ca[iI], pa[iI], D)       # identical to CF-R's storms
        stats_["episodes_F"] += len(iF); stats_["episodes_I"] += len(iI)
        habs0 = int((t0 - T_ABS0) / pd.Timedelta(hours=1))
        act = {}                                                             # per hour: active competing counties
        po = np.argsort(pa, kind="stable"); ps, cs = pa[po], ca[po]

        def quiet_local(c, t):
            """D1 primary: no new >= 5% county peak within 300 km in the previous 24 h (t - 24 < peak <= t)."""
            i0, i1 = np.searchsorted(ps, t - QUIET_H, side="right"), np.searchsorted(ps, t, side="right")
            return float(not (D[c, cs[i0:i1]] <= 300).any())

        def zs(c, k, t):
            if t < 0 or t >= NH:
                return [np.nan] * 4
            if t not in act:
                J = np.where(lab[:, t] >= 0)[0]; act[t] = (J, lab[J, t], out_h[J, t])
            J, L, O = act[t]
            if len(J) == 0:
                return [0.0] * 4
            other = L != k; gap = np.abs(firstA[L] - firstA[k]) > GAP_H; d = D[c, J]
            v = [O[other & gap & (d >= FARS[0])].sum(), O[other & (d >= FARS[0])].sum(),
                 O[other & gap & (d >= FARS[1])].sum(), O[other & gap & (d >= FARS[2])].sum()]
            return [float(np.log1p(x / 1000.0)) for x in v]
        for e in iF:
            c, P = ca[e], pa[e]; thr = max(.005, .1 * f[c, P])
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
                        rv = [others[0][c, t], ring[c, t], others[2][c, t], others[3][c, t]]
                        emp = [float(rcust[r][c] <= 0) for r in (0, 2, 3)]
                        rv = [0.0 if not np.isfinite(x) else float(np.log1p(100 * x)) for x in rv]
                        k = clA[e]
                        z = zs(c, k, t)
                        R.append([ep_off + e, (clI_off + clI[e]) if useI[e] else -1, clA_off + k, float(inwin[e]), habs0 + t,
                                  np.log(b_ + EPS) - np.log(a_ + EPS), np.log(a_ + EPS), t - P, float(np.log1p(100 * ring[c, t])),
                                  *rv, *emp, float(ring[c, t]), float(t >= lastA[k] + QUIET_H), *z,
                                  zs(c, k, t + SHIFT)[0], zs(c, k, t - SHIFT)[0], quiet_local(c, t)])
                t += STEP
        ep_off += len(ca); clI_off += int(clI.max()) + 1 if len(iI) else 0; clA_off += nA
        print(Y, f"candidates {len(ca)}, storms {nA}, sample F {len(iF)}, sample I {len(iI)}, steps so far {len(R)}", flush=True)
        del f, ring, others, out_h, lab, posday, act
    A = pd.DataFrame(np.array(R, float), columns=cols)
    if smoke:                                                            # build check only: shapes, no regression
        print("smoke:", A.shape, "| non-finite cells", int((~np.isfinite(A.to_numpy())).sum()), "| sample I steps", int((A.clI >= 0).sum()),
              "| after-damage share: storm rule", round(float(A.quiet.mean()), 3), "local rule", round(float(A.quietL.mean()), 3),
              "| z800 > 0 share", round(float((A.z800 > 0).mean()), 3))
        return
    A.to_parquet(STEPS)
    analyse(A)


def svc_any(posday, c, d1):
    return posday[c, max(d1 - 30, 0):d1].any()


def fe_fit(A, ycol, xcols, fe, cl_col, extra_groups=()):
    """dy (or ycol) on xcols + own log stock + since-peak bins, with the fixed effects; returns coefficients on xcols."""
    ep = np.unique(A["ep"].to_numpy(), return_inverse=True)[1]
    since = A["since"].to_numpy()
    ctrl = np.c_[A["ls"].to_numpy(), np.stack([(since >= s_) for s_ in SINCE], 1).astype(float)]
    groups = [ep]
    if fe == "B":
        cl = A[cl_col].to_numpy().astype(np.int64)
        groups.append(np.unique(cl * 100000 + A["tabs"].to_numpy().astype(np.int64) // 6, return_inverse=True)[1])
    for gname in extra_groups:
        groups.append(np.unique(A[gname].to_numpy(), return_inverse=True)[1])
    X = np.c_[A[list(xcols)].to_numpy(float), ctrl]
    Z = demean(np.c_[A[ycol].to_numpy(float), X], groups, np.ones(len(A)))
    n0 = np.linalg.norm(X - X.mean(0), axis=0); n1 = np.linalg.norm(Z[:, 1:], axis=0)
    keepc = n1 > 1e-6 * np.maximum(n0, 1e-300)                              # drop columns absorbed by the fixed effects
    b, se, q = cr1(Z[:, 0], Z[:, 1:][:, keepc], A[cl_col].to_numpy())
    pos = np.cumsum(keepc) - 1
    res = {}
    for i, c_ in enumerate(xcols):
        res[c_] = [float(b[pos[i]]), float(b[pos[i]] - q * se[pos[i]]), float(b[pos[i]] + q * se[pos[i]])] if keepc[i] else None
    res["n_steps"] = int(len(A)); res["n_episodes"] = int(len(np.unique(ep))); res["n_storms"] = int(len(np.unique(A[cl_col])))
    return res


def analyse(A: pd.DataFrame) -> None:
    A = A.copy()
    A["inc20"] = (A["dy"] > np.log(1.2)).astype(float)
    A["sstep"] = (A["since"] // STEP).astype(int); A["hod"] = ((A["tabs"] % 24) // 3).astype(int); A["dow"] = ((A["tabs"] // 24) % 7).astype(int)
    SI = A[A["clI"] >= 0].reset_index(drop=True); SF = A
    samples = {"I": (SI, "clI"), "F": (SF, "clA")}
    out = {"design": "notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md", "steps_F": int(len(SF)), "steps_I": int(len(SI))}
    f_ = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    # check: CF-R on sample I
    out["check_cfr"] = {fe: fe_fit(SI, "dy", ["x"], fe, "clI")["x"] for fe in ("A", "B")}
    print("CF-R check (published A +0.038 [+0.007, +0.070], B +0.083 [+0.048, +0.117]):", {k: f_(v) for k, v in out["check_cfr"].items()}, flush=True)
    # D1
    d1 = {}
    for sn, (S, clc) in samples.items():
        Q = S[S["quietL"] > 0].reset_index(drop=True); Qs = S[S["quiet"] > 0].reset_index(drop=True)
        d1[sn] = {"all": {fe: fe_fit(S, "dy", ["x"], fe, clc) for fe in ("A", "B")},
                  "after_damage": {fe: fe_fit(Q, "dy", ["x"], fe, clc) for fe in ("A", "B")},
                  "after_damage_storm_rule": {fe: fe_fit(Qs, "dy", ["x"], fe, clc) for fe in ("A", "B")},
                  "damage_side_all": {fe: fe_fit(S, "inc20", ["x"], fe, clc) for fe in ("A", "B")},
                  "damage_side_after": {fe: fe_fit(Q, "inc20", ["x"], fe, clc) for fe in ("A", "B")}}
        for part in ("all", "after_damage", "after_damage_storm_rule", "damage_side_all", "damage_side_after"):
            r_ = d1[sn][part]
            print(f"D1 {sn} {part:23s} A {f_(r_['A']['x'])} | B {f_(r_['B']['x'])} | steps {r_['B']['n_steps']}, storms {r_['B']['n_storms']}", flush=True)
        bA, bQ = d1[sn]["all"]["B"]["x"][0], d1[sn]["after_damage"]["B"]["x"][0]
        lo_ = d1[sn]["after_damage"]["B"]["x"][1]
        d1[sn]["ratio_after_to_all_B"] = float(bQ / bA) if bA != 0 else None
        d1[sn]["reading"] = ("coupling persists after the damage phase" if lo_ > 0 else
                             ("coupling mainly while the storm is active" if bQ < .5 * bA else "underpowered"))
    out["D1"] = d1
    # D2
    d2 = {}
    rc = ["r0", "r1", "r2", "r3", "e0", "e2", "e3"]
    for sn, (S, clc) in samples.items():
        Q = S[S["quietL"] > 0].reset_index(drop=True)
        d2[sn] = {}
        for part, T in (("all", S), ("after_damage", Q)):
            cols_ = [c_ for c_ in rc if T[c_].std() > 0]
            d2[sn][part] = {fe: fe_fit(T, "dy", cols_, fe, clc) for fe in ("A", "B")}
            print(f"D2 {sn} {part:12s} " + " | ".join(f"{fe}: " + ", ".join(f"{c_} {f_(d2[sn][part][fe][c_])}" for c_ in ("r0", "r1", "r2", "r3")
                                                                            if d2[sn][part][fe].get(c_))
                                                     for fe in ("A", "B")), flush=True)
    out["D2"] = d2
    # D3
    d3 = {}
    for sn, (S, clc) in (("F", samples["F"]), ("I", samples["I"])):
        d3[sn] = {}
        for zc in ("z800", "z800nogap", "z500", "z1200", "zp", "zm"):
            T = S[np.isfinite(S[zc])].reset_index(drop=True)
            d3[sn][zc] = fe_fit(T, "dy", [zc, "x"], "A", clc, extra_groups=("sstep", "hod", "dow"))
            print(f"D3 {sn} {zc:10s} {f_(d3[sn][zc][zc])} | x {f_(d3[sn][zc]['x'])} | steps {d3[sn][zc]['n_steps']}", flush=True)
        p_, pp_, pm_ = d3[sn]["z800"]["z800"], d3[sn]["zp"]["zp"], d3[sn]["zm"]["zm"]
        d3[sn]["reading"] = ("competing distant storms slow local restoration" if p_[1] > 0 and pp_[1] <= 0 <= pp_[2] and pm_[1] <= 0 <= pm_[2] else
                             ("no cross-storm effect" if p_[1] <= 0 <= p_[2] else "report without a mechanism reading"))
        d3[sn]["z800_share_positive"] = float((S["z800"] > 0).mean()); d3[sn]["z800_mean"] = float(S["z800"].mean())
    out["D3"] = d3
    # D4
    bins = np.digitize(SI["b"].to_numpy(), BINS[1:-1])
    for k in range(1, len(BINS) - 1):
        SI[f"bin{k}"] = (bins == k).astype(float)
    bc = [f"bin{k}" for k in range(1, len(BINS) - 1)]
    r4 = fe_fit(SI, "dy", bc, "B", "clI")
    ref = SI.loc[bins == 0, "dy"].mean()
    med = [float(SI.loc[bins == k, "b"].median()) for k in range(len(BINS) - 1)]
    mult = [1.0] + [float((ref + r4[c_][0]) / ref) for c_ in bc]
    from scipy.optimize import minimize_scalar
    bb = np.array(med); mm = np.array(mult)
    fit = minimize_scalar(lambda kap: (((1 + kap * bb[0]) / (1 + kap * bb) - mm) ** 2).sum(), bounds=(0, 1e4), method="bounded")
    out["D4"] = {"bins": BINS[1:-1], "coef": {c_: r4[c_] for c_ in bc}, "ref_dy": float(ref), "bin_median_b": med, "pace_multiplier": mult,
                 "kappa_ls": float(fit.x), "fitted_multiplier": [float((1 + fit.x * bb[0]) / (1 + fit.x * x_)) for x_ in bb],
                 "steps_per_bin": [int((bins == k).sum()) for k in range(len(BINS) - 1)]}
    print("D4 pace multiplier by bin:", [round(x_, 3) for x_ in mult], "| kappa", round(float(fit.x), 2), flush=True)
    (RES / "congestion_structure.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[:1] == ["analyse"]:
        analyse(pd.read_parquet(STEPS))
    elif _ARGS[:1] == ["smoke"]:
        main([int(a) for a in _ARGS[1:]], smoke=True)
    else:
        main([int(a) for a in _ARGS] or list(range(2018, 2026)))
