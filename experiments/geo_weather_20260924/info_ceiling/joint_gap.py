"""J1 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): how badly do county-independent scenarios cover regional totals?

No training. Existing storm-grouped out-of-fold LightGBM predictions of sample I: R2X at the county peak (origin 0), HZK66 at
+12 h (origin 12). Per county, a cross-fitted residual bootstrap draws 200 whole residual curves (observed - out-of-fold
prediction) from the other folds, within burden class x tercile of the 12-h prediction, independently across counties.
Regions = storm x 2-degree cell with >= 5 county-episodes; paired null = pseudo-regions of the same size from other storms in
the same cell. Coverage of central 50/90% intervals, spread-skill, CRPS of totals; storm-cluster bootstrap of the gaps.
  python joint_gap.py smoke   first 300 storms: shapes and checks only, no readings
  python joint_gap.py         -> results/v1/info_ceiling/joint_gap.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from cohort_kernel import O12, OUT, PRE, SERIES, data  # noqa: E402
from restoration_curves import GEOM, OUT_GBM, RES, U, folds  # noqa: E402

SEED, B, MDRAW, CELL, NMIN = 20261213, 2000, 200, 2.0, 5
EVAL, MAIN_L, GAP_MIN = (6, 12, 24, 48), 24, 0.05
BURDEN_EDGES = (0.005, 0.05)
OUTJ = RES / "joint_gap.json"


def rows(origin, smoke):
    """Rows of one origin with out-of-fold predictions, fold labels, stock at the origin (customers) and region keys."""
    D, g, Y, M, X, lags, age, wa, kept, ix = data(origin, False)
    if origin == 0:
        pred = np.load(OUT_GBM(False))[ix]; stock = D.peak.to_numpy(float)
    else:
        pred = np.load(OUT(O12, "GBM"))["pred"]
        keep = pd.read_parquet(GEOM, columns=U)[U].notna().any(axis=1).to_numpy()
        stock = np.load(SERIES)["series"][keep][ix][:, PRE + O12].astype(float)
    assert pred.shape == Y.shape and np.isfinite(pred).all(), (pred.shape, Y.shape)
    fl = np.full(len(g), -1)
    for f, (_, te) in enumerate(folds(g)):
        fl[te] = f
    assert (fl >= 0).all()
    out = dict(g=g, Y=Y, pred=pred, lags=list(lags), fold=fl, stock=stock * np.exp(D.logcust.to_numpy(float)),
               bcls=np.digitize(D.b150.to_numpy(float), BURDEN_EDGES),
               cx=np.floor(D.lon.to_numpy(float) / CELL).astype(int), cy=np.floor(D.lat.to_numpy(float) / CELL).astype(int))
    if smoke:
        sel = np.isin(g, np.unique(g)[:300]); out = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in out.items()}
    return out


def draws(R, rng):
    """[rows, MDRAW] indices of the residual curves drawn for each row (cross-fitted, stratified, independent across rows)."""
    Y, pred, fl, lags = R["Y"], R["pred"], R["fold"], R["lags"]
    jev = [lags.index(L) for L in EVAL]; j12 = lags.index(12)
    elig = np.isfinite(Y[:, jev]).all(1)
    DR = np.full((len(Y), MDRAW), -1, np.int64)
    for f in np.unique(fl):
        tr, te = fl != f, fl == f
        q = np.quantile(pred[tr, j12], [1 / 3, 2 / 3]); st = R["bcls"] * 3 + np.digitize(pred[:, j12], q)
        for s in np.unique(st[te]):
            tgt = np.flatnonzero(te & (st == s)); pool = np.flatnonzero(tr & elig & (st == s))
            if len(pool) == 0:
                pool = np.flatnonzero(tr & elig & (R["bcls"] == s // 3))
            DR[tgt] = pool[rng.integers(0, len(pool), (len(tgt), MDRAW))]
    assert (DR >= 0).all() and (fl[DR] != fl[:, None]).all()
    return DR


def crps(S, y):
    """Ensemble CRPS per row: mean|X - y| - 0.5 mean|X - X'|."""
    xs = np.sort(S, 1); m = xs.shape[1]; w = (2 * np.arange(1, m + 1) - m - 1) / m ** 2
    return np.abs(S - y[:, None]).mean(1) - (xs * w).sum(1)


def cover(S, y):
    q = np.quantile(S, [.05, .25, .75, .95], axis=1)
    return (y >= q[0]) & (y <= q[3]), (y >= q[1]) & (y <= q[2])


def spread_skill(S, y):
    return float(np.mean((S.mean(1) - y) ** 2) / np.mean(S.var(1)))


def boot_diff(sa, na, sb, nb, rng):
    """(sum sa / sum na) - (sum sb / sum nb) with storm-cluster bootstrap; inputs are per-storm sums."""
    pt = sa.sum() / na.sum() - sb.sum() / nb.sum(); d = np.empty(B); k = len(sa)
    for b in range(B):
        i = rng.integers(0, k, k); d[b] = sa[i].sum() / na[i].sum() - sb[i].sum() / nb[i].sum()
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def one_lag(R, DR, L, rng):
    j = R["lags"].index(L); g = R["g"]
    obs = R["Y"][:, j] * R["stock"]; v = np.flatnonzero(np.isfinite(obs))
    S = (np.clip(R["pred"][v, j][:, None] + (R["Y"] - R["pred"])[DR[v], j], 0, 1.5) * R["stock"][v][:, None]).astype(np.float64)
    y = obs[v]; gv = g[v]
    c90, c50 = cover(S, y)
    key = pd.MultiIndex.from_arrays([gv, R["cx"][v], R["cy"][v]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept_r = np.flatnonzero(size >= NMIN)
    member = np.isin(rid, kept_r)
    order = np.argsort(rid, kind="stable"); starts = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1]
    seg_id = rid[order][starts]
    TS = np.add.reduceat(S[order], starts, axis=0); TY = np.add.reduceat(y[order], starts)
    pos = {r: k for k, r in enumerate(seg_id)}; kr = np.array([pos[r] for r in kept_r], int)
    TS, TY = TS[kr], TY[kr]
    r_storm = np.array([uniq[r][0] for r in kept_r]); r_cell = [(uniq[r][1], uniq[r][2]) for r in kept_r]
    r90, r50 = cover(TS, TY)
    # paired null: same cell, other storms, same size, one row per storm where possible
    cell_rows = {}
    for i, (a, b) in enumerate(zip(R["cx"][v], R["cy"][v])):
        cell_rows.setdefault((a, b), []).append(i)
    PS, PY, p_ok = [], [], np.zeros(len(kept_r), bool)
    for k, r in enumerate(kept_r):
        cand = np.array([i for i in cell_rows[r_cell[k]] if gv[i] != r_storm[k]], int); n = size[r]
        if len(cand) < n:
            continue
        cand = cand[rng.permutation(len(cand))]; _, first = np.unique(gv[cand], return_index=True)
        first = first[rng.permutation(len(first))]; pick = list(cand[first[:n]])
        if len(pick) < n:
            rest = np.setdiff1d(cand, pick); pick += list(rest[:n - len(pick)])
        pick = np.array(pick, int); PS.append(S[pick].sum(0)); PY.append(y[pick].sum()); p_ok[k] = True
    PS, PY = np.array(PS), np.array(PY); p90, p50 = cover(PS, PY)
    # storm totals
    su, sid = np.unique(gv, return_inverse=True); ssz = np.bincount(sid); ks = np.flatnonzero(ssz >= NMIN)
    o2 = np.argsort(sid, kind="stable"); st2 = np.r_[0, np.flatnonzero(np.diff(sid[o2])) + 1]
    STS = np.add.reduceat(S[o2], st2, axis=0)[ks]; STY = np.add.reduceat(y[o2], st2)[ks]; s90, s50 = cover(STS, STY)
    # per-storm sums for the bootstrap (storms that own at least one kept region)
    bs = np.unique(r_storm); bi = {s: k for k, s in enumerate(bs)}
    def per_storm(flags, storms):
        a = np.zeros(len(bs)); n = np.zeros(len(bs))
        for f_, s_ in zip(flags, storms):
            a[bi[s_]] += f_; n[bi[s_]] += 1
        return a, n
    ca, cn = per_storm(c90[member], gv[member]); ra, rn = per_storm(r90, r_storm)
    ra_p, rn_p = per_storm(r90[p_ok], r_storm[p_ok]); pa, pn = per_storm(p90, r_storm[p_ok])
    keep_c, keep_p = cn > 0, rn_p > 0
    res = dict(
        L=L, county_rows=int(len(v)), regions=int(len(kept_r)), region_members_median=float(np.median(size[kept_r])),
        member_share=float(member.mean()), pseudo_regions=int(p_ok.sum()), storm_totals=int(len(ks)),
        coverage90=dict(county_all=float(c90.mean()), county_members=float(c90[member].mean()), region=float(r90.mean()),
                        region_paired=float(r90[p_ok].mean()), pseudo=float(p90.mean()), storm=float(s90.mean())),
        coverage50=dict(county_all=float(c50.mean()), county_members=float(c50[member].mean()), region=float(r50.mean()),
                        pseudo=float(p50.mean()), storm=float(s50.mean())),
        gap90_vs_county=boot_diff(ca[keep_c], cn[keep_c], ra[keep_c], rn[keep_c], rng),
        gap90_vs_pseudo=boot_diff(pa[keep_p], pn[keep_p], ra_p[keep_p], rn_p[keep_p], rng),
        spread_skill=dict(county_members=spread_skill(S[member], y[member]), region=spread_skill(TS, TY),
                          pseudo=spread_skill(PS, PY), storm=spread_skill(STS, STY)),
        crps_total=dict(region=float(crps(TS, TY).mean()), region_obs_mean=float(TY.mean()),
                        pseudo=float(crps(PS, PY).mean()), pseudo_obs_mean=float(PY.mean())))
    ss = res["spread_skill"]; ss["design_effect_region_over_county"] = ss["region"] / ss["county_members"]
    return res


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J1)"}
    for origin in (0, 12):
        rng = np.random.default_rng(SEED + origin)
        R = rows(origin, smoke); DR = draws(R, rng)
        print(f"origin {origin}: rows {len(R['g'])} | storms {len(np.unique(R['g']))} | draws {DR.shape}", flush=True)
        if smoke:
            j = R["lags"].index(MAIN_L); v = np.isfinite(R["Y"][:, j])
            S = np.clip(R["pred"][v, j][:, None] + (R["Y"] - R["pred"])[DR[v], j], 0, 1.5)
            print("  smoke checks: finite", bool(np.isfinite(S).all()), "| mean scenario share", float(S.mean()),
                  "| mean prediction", float(R["pred"][v, j].mean()), "| stock finite", bool(np.isfinite(R["stock"]).all()), flush=True)
            r = one_lag(R, DR, MAIN_L, rng)
            print("  smoke structure:", {k: r[k] for k in ("county_rows", "regions", "region_members_median", "pseudo_regions", "storm_totals")}, flush=True)
            continue
        out[f"origin_{origin}"] = {f"L{L}": one_lag(R, DR, L, rng) for L in EVAL}
        m = out[f"origin_{origin}"][f"L{MAIN_L}"]
        print(f"  L={MAIN_L}: coverage90 {m['coverage90']} | gap vs county {m['gap90_vs_county']} | gap vs pseudo {m['gap90_vs_pseudo']}"
              f" | design effect {m['spread_skill']['design_effect_region_over_county']:.2f}", flush=True)
    if smoke:
        return
    gaps = {o: (out[f"origin_{o}"][f"L{MAIN_L}"]["gap90_vs_county"], out[f"origin_{o}"][f"L{MAIN_L}"]["gap90_vs_pseudo"]) for o in (0, 12)}
    passed = any(a[0] >= GAP_MIN and a[1] > 0 and b[0] >= GAP_MIN and b[1] > 0 for a, b in gaps.values())
    stop = all(a[0] < GAP_MIN for a, _ in gaps.values())
    out["decision"] = {"joint_gap": "established" if passed else ("absent" if stop else "uncertain"),
                       "next": "register J2" if passed else ("stop the joint route, report to PI" if stop else "report to PI")}
    OUTJ.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
