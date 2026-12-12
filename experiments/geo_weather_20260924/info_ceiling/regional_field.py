"""R2F (notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md): beyond the regional burden, do county-episodes of the same storm
share a spatial restoration field (the latent-field reading of a non-stationary spatial GP kernel)? Correlogram of out-of-fold A24
residuals between county-episodes, same storm minus different storms at the same county distance.
  python regional_restoration_r2.py rows   (input table, not in git)
  python regional_field.py smoke           (pair counts only, no correlation)
  python regional_field.py                 -> results/v1/info_ceiling/regional_field.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb  # noqa: F401   (load its OpenMP runtime first)
import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from regional_restoration_r2 import ROWS, SEED, oof  # noqa: E402
from probe import RES, ROOT  # noqa: E402

EDGES = np.array([0.0, 50.0, 100.0, 150.0, 300.0, 600.0])
NAMES = ["0-50", "50-100", "100-150", "150-300", "300-600"]
SAME_COUNTY = len(NAMES)                      # extra index: same county, different storms
NB = len(NAMES) + 1
GAP_H = 7 * 24                                # different-storm pairs: peaks more than 7 days apart
B = 2000
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
G = ["g0", "g1", "g2"]


def county_setup(D: pd.DataFrame):
    cty, ci = np.unique(D.county.to_numpy(), return_inverse=True)
    first = pd.Series(np.arange(len(D))).groupby(ci).first().to_numpy()
    la, lo = np.radians(D.lat.to_numpy()[first]), np.radians(D.lon.to_numpy()[first])
    Dc = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[:, None] - la[None, :]) / 2) ** 2
                                        + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2))
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    area = gz.set_index(gz.GEOID.str.zfill(5)).ALAND.reindex(cty).to_numpy(float) / 1e6
    dens = np.exp(D.logcust.to_numpy()[first]) / np.maximum(area, 1.0)
    dense = (dens > np.median(dens)).astype(int)                     # 0 sparse, 1 dense (median over counties in the table)
    cbin = np.searchsorted(EDGES, Dc, side="right") - 1
    cbin[Dc >= EDGES[-1]] = -1
    np.fill_diagonal(cbin, SAME_COUNTY)
    return ci, cbin, dense


def pair_class(dense, a, b):                                        # 0 both sparse, 1 both dense, -1 mixed
    return np.where(dense[a] == dense[b], dense[a], -1)


def same_storm_pairs(D, ci, cbin):
    st = D.storm.to_numpy(); order = np.argsort(st, kind="stable"); s = st[order]
    cut = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    I, J = [], []
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a < 2:
            continue
        idx = order[a:b]; ii, jj = np.triu_indices(b - a, 1)
        i, j = idx[ii], idx[jj]; k = cbin[ci[i], ci[j]]
        keep = k >= 0
        I.append(i[keep]); J.append(j[keep])
    return np.concatenate(I), np.concatenate(J)


def close_time_pairs(D, ci, cbin):
    t = D.tpk.to_numpy(); order = np.argsort(t, kind="stable"); ts = t[order]
    hi = np.searchsorted(ts, ts + GAP_H, side="right")
    I, J = [], []
    for s0 in range(0, len(ts), 4000):                                  # chunks keep memory small
        a = np.arange(s0, min(s0 + 4000, len(ts))); n = hi[a] - a - 1
        ii = np.repeat(a, n); jj = ii + 1 + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        i, j = order[ii], order[jj]; keep = cbin[ci[i], ci[j]] >= 0
        I.append(i[keep]); J.append(j[keep])
    return np.concatenate(I), np.concatenate(J)


def build(D):
    ci, cbin, dense = county_setup(D)
    si, sj = same_storm_pairs(D, ci, cbin)
    ti, tj = close_time_pairs(D, ci, cbin)
    st = D.storm.to_numpy(); t = D.tpk.to_numpy()
    far_same = np.abs(t[si] - t[sj]) > GAP_H                             # same storm but far apart in time: exclude as well
    ei, ej = np.r_[ti, si[far_same]], np.r_[tj, sj[far_same]]
    return dict(ci=ci, cbin=cbin, dense=dense, si=si, sj=sj, ss=st[si], ei=ei, ej=ej,
                diffc=ci[si] != ci[sj])


def correlogram(z, D, X):
    ci, cbin, dense = X["ci"], X["cbin"], X["dense"]; C = len(dense)
    S = np.bincount(ci, weights=z, minlength=C); n = np.bincount(ci, minlength=C).astype(float); Q = np.bincount(ci, weights=z * z, minlength=C)
    out = {}
    for cls, cmask in (("all", np.ones(C, bool)), ("sparse", dense == 0), ("dense", dense == 1)):
        pm = cmask[:, None] & cmask[None, :]
        tot_s, tot_c = np.zeros(NB), np.zeros(NB)
        for k in range(len(NAMES)):                                     # unordered county pairs a < b
            M = np.triu((cbin == k) & pm, 1)
            tot_s[k] = S @ M @ S; tot_c[k] = n @ M @ n
        tot_s[SAME_COUNTY] = ((S * S - Q) / 2)[cmask].sum(); tot_c[SAME_COUNTY] = ((n * n - n) / 2)[cmask].sum()
        ei, ej = X["ei"], X["ej"]
        okE = cmask[ci[ei]] & cmask[ci[ej]]; kE = cbin[ci[ei], ci[ej]][okE]
        ex_s = np.bincount(kE, weights=(z[ei] * z[ej])[okE], minlength=NB); ex_c = np.bincount(kE, minlength=NB).astype(float)
        diff = (tot_s - ex_s) / np.maximum(tot_c - ex_c, 1)
        si, sj = X["si"], X["sj"]
        okS = X["diffc"] & cmask[ci[si]] & cmask[ci[sj]]
        kS = cbin[ci[si], ci[sj]][okS]; ssS = X["ss"][okS]; pr = (z[si] * z[sj])[okS]
        _, sidx = np.unique(ssS, return_inverse=True); NS = sidx.max() + 1 if len(sidx) else 0
        Ssum = np.zeros((NS, NB)); Scnt = np.zeros((NS, NB))
        np.add.at(Ssum, (sidx, kS), pr); np.add.at(Scnt, (sidx, kS), 1.0)
        out[cls] = dict(diff=diff, diff_pairs=tot_c - ex_c, Ssum=Ssum, Scnt=Scnt)
    return out


def summarise(cg, rng_seed):
    rng = np.random.default_rng(rng_seed); res = {}
    merged = {"50-150": [1, 2]}
    for cls, v in cg.items():
        Ssum, Scnt, diff, NS = v["Ssum"], v["Scnt"], v["diff"], v["Ssum"].shape[0]
        W = np.stack([np.bincount(rng.integers(0, NS, NS), minlength=NS) for _ in range(B)]).astype(float)
        def stat(cols):
            sp = Ssum[:, cols].sum(1); cp = Scnt[:, cols].sum(1)
            dref = (diff[cols] * v["diff_pairs"][cols]).sum() / v["diff_pairs"][cols].sum()
            same = sp.sum() / max(cp.sum(), 1); bs = (W @ sp) / np.maximum(W @ cp, 1) - dref
            return dict(same=float(same), different=float(dref), field=float(same - dref),
                        ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], same_pairs=int(cp.sum()),
                        different_pairs=int(v["diff_pairs"][cols].sum()))
        r = {nm: stat([k]) for k, nm in enumerate(NAMES)}
        r.update({nm: stat(cols) for nm, cols in merged.items()})
        r["same county, different storms"] = dict(correlation=float(diff[SAME_COUNTY]), pairs=int(v["diff_pairs"][SAME_COUNTY]))
        res[cls] = r
    return res


def main(smoke: bool = False) -> None:
    D = pd.read_parquet(ROWS)
    D = D[D.a24.notna()].reset_index(drop=True)
    X = build(D)
    if smoke:
        k = X["cbin"][X["ci"][X["si"]], X["ci"][X["sj"]]]
        print("rows", len(D), "| counties", len(X["dense"]), "| same-storm pairs by bin (different counties)",
              np.bincount(k[X["diffc"]], minlength=NB)[:len(NAMES)].tolist(), "| exclusion pairs", len(X["ei"]),
              "| dense counties", int(X["dense"].sum()))
        return
    y = D.a24.to_numpy(); g = D.storm.to_numpy()
    out = {"design": "notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md (R2F)", "rows": int(len(D)), "counties": int(len(X["dense"])),
           "note": "CI resamples storms for the same-storm term; the different-storm reference is held fixed", "residuals": {}}
    for nm, cols in (("e_P", P), ("e_PR", P + G)):
        pred = oof(D[cols].to_numpy(), y, g); e = y - pred
        r2 = float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
        z = (e - e.mean()) / e.std()
        out["residuals"][nm] = dict(oof_r2=r2, **summarise(correlogram(z, D, X), SEED + (nm == "e_PR")))
        a = out["residuals"][nm]["all"]
        print(nm, f"R2 {r2:.3f} |", " | ".join(f"{b} {a[b]['field']:+.3f} [{a[b]['ci'][0]:+.3f}, {a[b]['ci'][1]:+.3f}] (same {a[b]['same']:+.3f}, diff {a[b]['different']:+.3f})"
                                              for b in NAMES + ["50-150"]), "| same county", round(a["same county, different storms"]["correlation"], 3), flush=True)
        for cls in ("sparse", "dense"):
            c = out["residuals"][nm][cls]
            print("   ", cls, " | ".join(f"{b} {c[b]['field']:+.3f} [{c[b]['ci'][0]:+.3f}, {c[b]['ci'][1]:+.3f}] n={c[b]['same_pairs']}" for b in ("0-50", "50-150")), flush=True)
    rP, rR = out["residuals"]["e_P"], out["residuals"]["e_PR"]
    f1 = rR["all"]["0-50"]
    out["F1_field_beyond_burden"] = bool(f1["ci"][0] > 0 and f1["field"] >= 0.05)
    out["F2_absorbed_share"] = {b: (1 - rR["all"][b]["field"] / rP["all"][b]["field"]) if rP["all"][b]["field"] > 0 else None for b in ("0-50", "50-150")}
    half = rP["all"]["0-50"]["field"] / 2
    out["F3_range"] = max((b for b in NAMES if rP["all"][b]["field"] >= half), key=NAMES.index)
    sp, de = rP["sparse"]["50-150"], rP["dense"]["50-150"]
    lo_, hi_ = (sp, de) if sp["field"] <= de["field"] else (de, sp)
    out["F4_nonstationary_range"] = bool(hi_["field"] > 0 and hi_["field"] >= 2 * max(lo_["field"], 0.0) and hi_["ci"][0] > lo_["ci"][1])
    print("F1 field beyond burden:", out["F1_field_beyond_burden"], "| F2 absorbed:", {k: None if v is None else round(v, 2) for k, v in out["F2_absorbed_share"].items()},
          "| F3 range:", out["F3_range"], "| F4 non-stationary range:", out["F4_nonstationary_range"])
    (RES / "regional_field.json").write_text(json.dumps(out, indent=1) + "\n")


def posthoc() -> None:
    """Post hoc descriptives (not registered): the registered statistic pools pairs, so large storms weigh ~n^2. Here: Pearson
    correlation over same-storm pairs, a storm-equal-weight version, and the pooled field without the 5 storms with most pairs."""
    D = pd.read_parquet(ROWS); D = D[D.a24.notna()].reset_index(drop=True); X = build(D)
    y = D.a24.to_numpy(); g = D.storm.to_numpy(); ci, cbin = X["ci"], X["cbin"]
    ok = X["diffc"]; si, sj, ss = X["si"][ok], X["sj"][ok], X["ss"][ok]; k = cbin[ci[si], ci[sj]]
    out = {}
    for nm, cols in (("e_P", P), ("e_PR", P + G)):
        e = y - oof(D[cols].to_numpy(), y, g); z = (e - e.mean()) / e.std()
        diff = correlogram(z, D, X)["all"]["diff"]; res = {}
        for b, ks in list(zip(NAMES, [[0], [1], [2], [3], [4]])) + [("50-150", [1, 2])]:
            m = np.isin(k, ks); a, c, st = z[si[m]], z[sj[m]], ss[m]
            pear = float(np.corrcoef(np.r_[a, c], np.r_[c, a])[0, 1])
            u, inv, cnt = np.unique(st, return_inverse=True, return_counts=True)
            per = np.bincount(inv, weights=a * c) / cnt
            dref = float(np.average(diff[ks], weights=[(k == q).sum() for q in ks]))
            top = u[np.argsort(cnt)[-5:]]; rest = ~np.isin(st, top)
            res[b] = dict(pearson=pear, storm_equal_weight_field=float(per.mean() - dref), storms=int(len(u)),
                          median_pairs_per_storm=float(np.median(cnt)), top5_share_of_pairs=float(np.sort(cnt)[-5:].sum() / cnt.sum()),
                          field_without_top5=float((a * c)[rest].mean() - dref))
        out[nm] = res
        print(nm, " | ".join(f"{b} r={v['pearson']:+.3f} eq={v['storm_equal_weight_field']:+.3f} (storms {v['storms']}, top5 {100 * v['top5_share_of_pairs']:.0f}% of pairs) w/o top5 {v['field_without_top5']:+.3f}"
                             for b, v in res.items()), flush=True)
    (RES / "regional_field_posthoc.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[:1] == ["posthoc"]:
        posthoc()
    else:
        main(smoke=_ARGS[:1] == ["smoke"])
