"""R2M (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): multi-dimensional geometry of restoration on EAGLE-I sample I.
Per county-episode, from 15-min customers-out counts (C0 = the 15-min maximum within the peak hour +- 1 h, time 0 = that slot):
  curve   remaining fraction u at 12 lags (1..72 h); T10 / T50 / T90 (censored at 72 h); tail u48
  repairs downward steps from time 0 to T50: N50 (all steps), N50_1pct (steps >= 1 % of C0), rate lam50 = N50 / T50,
          median step share gran50, upward share up50; update rate in the first 24 h (reporting cadence)
  onset   J1 = largest 15-min rise / C in the 24 h before the end of the peak hour (as in R2G)
  edge    distance to the nearest quiet county (>= 1000 customers, < 0.5 % out) at the peak hour
M1 curve manifold (PCA); M2 where in time the region acts: log T90 = log T10 + log(T50/T10) + log(T90/T50) (delay, bulk, tail),
for the regional burden and, as contrast, the own peak; M2b repair-step split log T50 = log N50 - log lam50 within county
(cadence-limited, secondary); M3 variance geometry; M4 edge distance beyond the burden within large events; M5 onset vs
restoration step structure within county.
  python regional_geometry.py smoke [years]   (descriptor build only, no analysis)
  python regional_geometry.py                 -> results/v1/info_ceiling/regional_geometry.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import county_table, haversine, load_span  # noqa: E402
from regional_context import CACHE as CTX  # noqa: E402
from regional_field import NAMES, SAME_COUNTY, build as field_build, correlogram, summarise  # noqa: E402
from regional_restoration_r2 import SEED, T_REF  # noqa: E402
from probe import RES  # noqa: E402

LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72]
HOR = 72 * 4                                                          # restoration window in 15-min slots
GEOM = CTX.parent / "regional_geometry_rows.parquet"     # not in git
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
B = 2000
DESC = ["logT10", "bulk", "tail", "logT50", "u48", "J1"]


def series_access(df, t0, keep_fips):
    q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
    ranq = np.bincount(q, minlength=q.max() + 1) >= 5
    keep = ranq[q] & df.fips.isin(keep_fips).to_numpy()
    d = pd.DataFrame({"fips": df.fips.to_numpy()[keep], "q": q[keep], "v": df.customers_out.to_numpy(float)[keep]})
    d = d.groupby(["fips", "q"], as_index=False).v.sum().sort_values(["fips", "q"])
    uf, first = np.unique(d.fips.to_numpy(), return_index=True)
    return ranq, dict(zip(uf, zip(first, np.r_[first[1:], len(d)]))), d.q.to_numpy(), d.v.to_numpy(), q


def series(f, a, b, ranq, idx, dq, dv):
    vs = a + np.flatnonzero(ranq[a:b]); ser = np.zeros(len(vs))
    if f in idx and len(vs):
        lo_, hi_ = idx[f]; rq, rv = dq[lo_:hi_], dv[lo_:hi_]
        m = (rq >= a) & (rq < b); pos = np.searchsorted(vs, rq[m]); ok = (pos < len(vs)) & (vs[np.minimum(pos, len(vs) - 1)] == rq[m])
        ser[pos[ok]] = rv[m][ok]
    return vs, ser


def descriptors(vs, ser, a):
    """Restoration descriptors from the valid slots vs (15-min indices) and counts ser, peak hour starting at slot a."""
    out = dict.fromkeys(["C0", "T10", "T50", "T90", "cens50", "u48", "N50", "N50_1pct", "gran50", "big50", "up50", "upd24"]
                        + [f"u{L}" for L in LAGS], np.nan)
    pk = (vs >= a - 4) & (vs < a + 8)
    if not pk.any():
        return out
    ip = np.flatnonzero(pk)[np.argmax(ser[pk])]; C0 = ser[ip]
    if C0 <= 0:
        return out
    t = (vs[ip:] - vs[ip]) * .25; s = ser[ip:]; keep = t <= 72
    t, s = t[keep], s[keep]; u = s / C0
    out["C0"] = C0
    for L in LAGS:
        m = (t > L - 1) & (t <= L)
        out[f"u{L}"] = float(np.clip(u[m].mean(), 0, 1.5)) if m.any() else np.nan
    out["u48"] = out["u48"]
    for x, nm in ((.9, "T10"), (.5, "T50"), (.1, "T90")):
        hit = np.flatnonzero(u <= x)
        out[nm] = float(t[hit[0]]) if len(hit) else np.nan
    out["cens50"] = float(np.isnan(out["T50"]))
    inc = np.diff(s); tt = t[1:]
    m24 = tt <= 24
    out["upd24"] = float((inc[m24] != 0).mean()) if m24.any() else np.nan
    if np.isfinite(out["T50"]) and out["T50"] > 0:
        w = tt <= out["T50"]; down = -inc[w & (inc < 0)]
        out["N50"] = float(len(down)); out["N50_1pct"] = float((down >= .01 * C0).sum())
        out["gran50"] = float(np.median(down) / C0) if len(down) else np.nan
        out["big50"] = float(down.max() / C0) if len(down) else np.nan
        out["up50"] = float(inc[w & (inc > 0)].sum() / C0)
    return out


def onset_J1(vs, ser):
    if len(vs) < 60:
        return np.nan
    cpk = ser.max()
    if cpk <= 0:
        return np.nan
    inc = np.diff(ser)
    return float(inc.max() / cpk) if (inc > 0).any() else 0.0


def build(years, smoke=False):
    fips, la, lo, cust = county_table(); col = {f: j for j, f in enumerate(fips)}
    Dkm = haversine(la, lo, la, lo); big = cust >= 1000
    rows = pd.read_parquet(CTX); parts = []
    for Y in years:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        h0, h1 = (y0 - T_REF) / pd.Timedelta(hours=1), (y1 - T_REF) / pd.Timedelta(hours=1)
        R = rows[(rows.tpk >= h0) & (rows.tpk < h1)]
        if R.empty:
            continue
        df = load_span(y0 - pd.Timedelta(days=2), y1 + pd.Timedelta(days=5))
        t0 = df.ts.min().floor("h")
        ranq, idx, dq, dv, qall = series_access(df, t0, set(R.county))
        # hourly fractions of all counties at the peak hours (quiet edge), same rule as the hourly build
        jj = df.fips.map(col); okc = jj.notna().to_numpy() & ranq[qall]
        a_all = ((T_REF + pd.to_timedelta(R.tpk.to_numpy(), unit="h")) - t0) / pd.Timedelta(minutes=15)
        a_all = np.asarray(a_all, dtype=np.int64)
        hrs = np.unique(a_all // 4)
        hpos = {h: i for i, h in enumerate(hrs)}
        hq = qall[okc] // 4; sel = np.isin(hq, hrs)
        cnt = np.zeros((len(fips), len(hrs))); np.add.at(cnt, (jj.to_numpy()[okc][sel].astype(int), np.searchsorted(hrs, hq[sel])), df.customers_out.to_numpy(float)[okc][sel])
        nr = np.array([ranq[4 * h:4 * h + 4].sum() for h in hrs])
        fr = cnt / np.maximum(nr, 1)[None, :] / np.maximum(cust, 1)[:, None]
        del df
        recs = []
        for n, (f, a) in enumerate(zip(R.county.to_numpy(), a_all)):
            if a - 96 < 0 or a + 8 + HOR > len(ranq):
                recs.append({}); continue
            vs, ser = series(f, a - 4, a + 8 + HOR, ranq, idx, dq, dv)
            dsc = descriptors(vs, ser, a)
            vo, so = series(f, a - 96, a + 4, ranq, idx, dq, dv)
            dsc["J1"] = onset_J1(vo, so)
            h = hpos[a // 4]; quiet = (fr[:, h] < .005) & big; c = col[f]; quiet[c] = False
            dsc["d_edge"] = float(Dkm[c, quiet].min()) if quiet.any() else np.nan
            recs.append(dsc)
        F = pd.DataFrame(recs, index=R.index)
        parts.append(R.join(F))
        print(Y, f"rows {len(R)}, T50 observed {int(F.T50.notna().sum())}, curves complete {int(F[[f'u{L}' for L in LAGS]].notna().all(1).sum())}", flush=True)
    D = pd.concat(parts)
    D["logT50"] = np.log(D.T50.clip(lower=.25)); D["logN50"] = np.log(D.N50.clip(lower=1))
    D["loglam50"] = D.logN50 - D.logT50; D["loggran50"] = np.log(D.gran50); D["logT10"] = np.log(D.T10.clip(lower=.25))
    D["logT90"] = np.log(D.T90.clip(lower=.25)); D["bulk"] = D.logT50 - D.logT10; D["tail"] = D.logT90 - D.logT50
    D["burden"] = np.log1p(100 * D.b150)
    if not smoke:
        D.to_parquet(GEOM)
    return D


def ols(X, Y):
    X1 = np.c_[np.ones(len(X)), X]
    return np.linalg.lstsq(X1, Y, rcond=None)[0]


def blocks_of(g):
    _, gi = np.unique(g, return_inverse=True); order = np.argsort(gi, kind="stable"); gs = gi[order]
    cut = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    return [order[cut[k]:cut[k + 1]] for k in range(len(cut) - 1)]


def decompose(D, total, parts, regs, ok, county_fe=False, seed=0):
    """Additive identity total = sum(parts); OLS of every column on P + burden (optionally demeaned within county); for each
    regressor in regs, the share of its total coefficient carried by each part; storm bootstrap."""
    cols = list(dict.fromkeys(P + ["burden"]))
    S = D[ok & np.isfinite(D[cols + [total] + parts]).all(1)]
    X = S[cols].astype(float); Y = S[[total] + parts].astype(float)
    if county_fe:
        X = X - X.groupby(S.county).transform("mean"); Y = Y - Y.groupby(S.county).transform("mean")
    X, Y = X.to_numpy(), Y.to_numpy(); ri = [cols.index(r) + 1 for r in regs]
    fit = lambda ii: np.linalg.lstsq(np.c_[np.ones(len(ii)), X[ii]], Y[ii], rcond=None)[0]
    b = fit(np.arange(len(S))); bl = blocks_of(S.storm.to_numpy()); rng = np.random.default_rng(SEED + seed); bs = []
    for _ in range(B):
        bs.append(fit(np.concatenate([bl[k] for k in rng.integers(0, len(bl), len(bl))])))
    bs = np.array(bs); out = {"rows": int(len(S)), "storms": int(len(bl)), "county_fe": county_fe}
    for r, i in zip(regs, ri):
        tot = b[i, 0]; sh = bs[:, i, 1:] / bs[:, i, :1]
        out[r] = {"total_coef": float(tot), "total_ci": [float(np.quantile(bs[:, i, 0], .025)), float(np.quantile(bs[:, i, 0], .975))],
                  "parts": {p_: {"coef": float(b[i, k + 1]), "share": float(b[i, k + 1] / tot),
                                 "share_ci": [float(np.quantile(sh[:, k], .025)), float(np.quantile(sh[:, k], .975))]} for k, p_ in enumerate(parts)}}
    return out


def residual_z(D, col):
    ok = np.isfinite(D[col]) & np.isfinite(D[P]).all(1); S = D[ok].reset_index(drop=True)
    X = S[P].to_numpy(); y = S[col].to_numpy(); e = y - np.c_[np.ones(len(X)), X] @ ols(X, y)
    return S, (e - e.mean()) / e.std()


def analyse(D: pd.DataFrame) -> None:
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (R2M)", "rows": int(len(D)),
           "T50_observed": int(D.T50.notna().sum()), "T50_censored_share": float(D.T50.isna().mean())}
    # M1 curve manifold
    U = D[[f"u{L}" for L in LAGS]].dropna().to_numpy()
    Uc = U - U.mean(0); sv = np.linalg.svd(Uc, full_matrices=False)[1] ** 2; ev = sv / sv.sum()
    out["M1"] = {"curves": int(len(U)), "explained": [float(x) for x in ev[:4]], "low_dimensional": bool(ev[:2].sum() >= .9)}
    # M2 where in time the region acts (primary): log T90 = log T10 + bulk + tail; own peak as contrast
    obs90 = D.T10.notna() & D.T50.notna() & D.T90.notna()
    out["M2"] = decompose(D, "logT90", ["logT10", "bulk", "tail"], ["burden", "logpeak"], obs90, seed=60)
    out["M2"]["T90_observed_share"] = float(obs90.mean())
    out["M2_T50_only"] = decompose(D, "logT50", ["logT10", "bulk"], ["burden", "logpeak"], D.T10.notna() & D.T50.notna(), seed=61)
    sh = out["M2"]["burden"]["parts"]
    main = [k for k, v in sh.items() if v["share_ci"][0] > .5]
    out["M2_verdict_burden"] = main[0] if main else "no single component"
    sh2 = out["M2"]["logpeak"]["parts"]; main2 = [k for k, v in sh2.items() if v["share_ci"][0] > .5]
    out["M2_verdict_own_peak"] = main2[0] if main2 else "no single component"
    # M2b repair steps within county (cadence-limited, secondary)
    hi = (D.upd24 >= .5) & D.T50.notna() & (D.N50 >= 1)
    alt = D.copy(); alt["logN50"] = np.log(alt.N50_1pct.clip(lower=1)); alt["loglam50"] = alt.logN50 - alt.logT50
    D2 = D.assign(neglam=-D.loglam50); alt = alt.assign(neglam=-alt.loglam50)
    out["M2b"] = {"all_steps": decompose(D2, "logT50", ["logN50", "neglam"], ["burden"], hi, county_fe=True, seed=62),
                  "steps_ge_1pct": decompose(alt, "logT50", ["logN50", "neglam"], ["burden"], hi & (alt.N50_1pct >= 1), county_fe=True, seed=63)}
    # M3 variance geometry
    m3 = {}
    for col in DESC:
        S, z = residual_z(D, col)
        X = field_build(S); cg = correlogram(z, S, X)["all"]; sm = summarise({"all": cg}, SEED + 70)["all"]
        k = cg["Scnt"].sum(0); same = cg["Ssum"].sum(0) / np.maximum(k, 1)
        m3[col] = {"rows": int(len(S)), "same_minus_different": {b: sm[b]["field"] for b in NAMES},
                   "same_storm_mean_product": {b: float(same[i]) for i, b in enumerate(NAMES)},
                   "same_county_across_storms": float(cg["diff"][SAME_COUNTY])}
        m3[col]["event_spatial"] = bool(m3[col]["same_minus_different"]["0-50"] >= .1 and m3[col]["same_county_across_storms"] < m3[col]["same_minus_different"]["0-50"] / 2)
    out["M3"] = m3
    # M4 edge distance within large events, beyond the burden
    ok = D.T50.notna() & D.d_edge.notna()
    cnt = D[ok].groupby("storm").storm.transform("size"); S = D[ok][cnt >= 20].copy()
    S["edge"] = np.log1p(S.d_edge / 50)
    cols = P + ["burden", "edge"]; Xd = S[cols] - S.groupby("storm")[cols].transform("mean"); yd = S.logT50 - S.groupby("storm").logT50.transform("mean")
    bfull = np.linalg.lstsq(Xd.to_numpy(), yd.to_numpy(), rcond=None)[0]
    g = S.storm.to_numpy(); u, gi = np.unique(g, return_inverse=True); rng = np.random.default_rng(SEED + 80)
    order = np.argsort(gi); gs = gi[order]; cut = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True]); blocks = [order[cut[k]:cut[k + 1]] for k in range(len(cut) - 1)]
    XX, yy = Xd.to_numpy(), yd.to_numpy(); bs = []
    for _ in range(B):
        ii = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]); bs.append(np.linalg.lstsq(XX[ii], yy[ii], rcond=None)[0][-1])
    r2 = lambda c: 1 - ((yy - XX[:, c] @ np.linalg.lstsq(XX[:, c], yy, rcond=None)[0]) ** 2).sum() / (yy ** 2).sum()
    idx_nb = list(range(len(P) + 1)); idx_all = list(range(len(cols)))
    lin = S.T50 - S.groupby("storm").T50.transform("mean"); dl = S.d_edge - S.groupby("storm").d_edge.transform("mean")
    slope = float((lin * dl).sum() / (dl * dl).sum())
    out["M4"] = {"storms": int(len(blocks)), "rows": int(len(S)), "edge_coef": float(bfull[-1]), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                 "within_r2_burden": float(r2(idx_nb)), "within_r2_burden_edge": float(r2(idx_all)), "T50_hours_per_km": slope,
                 "front_like": bool(np.quantile(bs, .025) > 0)}
    # M5 onset jump share vs restoration step structure, within county (ranks residualised on log peak, log customers, county)
    ok = D.J1.notna() & D.big50.notna() & D["tail"].notna()
    S = D[ok]; Z = S[["logpeak", "logcust"]].to_numpy(); cty = S.county.to_numpy()
    def res(v):
        r = pd.Series(pd.Series(v).rank().to_numpy()); r = (r - r.groupby(cty).transform("mean")).to_numpy()
        Zc = pd.DataFrame(Z).groupby(cty).transform(lambda x: x - x.mean()).to_numpy()
        return r - Zc @ np.linalg.lstsq(Zc, r, rcond=None)[0]
    rj = res(S.J1.to_numpy())
    out["M5"] = {"rows": int(len(S)), "J1_vs_big50": float(np.corrcoef(rj, res(S.big50.to_numpy()))[0, 1]),
                 "J1_vs_tail": float(np.corrcoef(rj, res(S["tail"].to_numpy()))[0, 1]),
                 "J1_vs_logT50": float(np.corrcoef(rj, res(S.logT50.to_numpy()))[0, 1])}
    (RES / "regional_geometry.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "M3"}, indent=1))
    for c, v in m3.items():
        print("M3", c, {b: round(x, 3) for b, x in v["same_minus_different"].items()}, "| same county", round(v["same_county_across_storms"], 3), "| event-spatial", v["event_spatial"])


if __name__ == "__main__":
    if _ARGS[:1] == ["smoke"]:
        D = build([int(a) for a in _ARGS[1:]] or [2018], smoke=True)
        print("smoke:", D.shape, "| C0>0", int(D.C0.notna().sum()), "| N50 observed", int(D.N50.notna().sum()), "| J1", int(D.J1.notna().sum()),
              "| d_edge", int(D.d_edge.notna().sum()), "| upd24 >= 0.5:", int((D.upd24 >= .5).sum()))
    elif _ARGS[:1] == ["analyse"]:                                      # re-run the analysis on the saved descriptor table
        analyse(pd.read_parquet(GEOM))
    else:
        analyse(build(list(range(2018, 2026))))
