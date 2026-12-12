"""R2N (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): is the event-level restoration field of R2F organised by crew pools
(utility service territories, states) beyond distance? Same correlogram as R2F (out-of-fold A24 residuals, same storm minus
different storms at the same county distance), split by pair class:
  U / N : the two counties share at least one utility in EIA-861 2023 (Service Territory, Counties_States) / share none
  S / X : same state / different states
A paired storm bootstrap gives the class difference.
  python regional_field_org.py smoke   (matching rate and pair counts only, no correlation)
  python regional_field_org.py         -> results/v1/info_ceiling/regional_field_org.json
  python regional_field_org.py eventscale -> results/v1/info_ceiling/regional_field_eventscale.json (amendment 1, N5)
"""
from __future__ import annotations

import json
import re
import sys

import lightgbm as lgb  # noqa: F401   (load its OpenMP runtime first)
import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from regional_field import B, G, P, build  # noqa: E402
from regional_restoration_r2 import ROWS, SEED, oof  # noqa: E402
from probe import RES, ROOT  # noqa: E402

EF = np.r_[np.arange(0.0, 151.0, 10.0), 300.0]                 # 10-km bins to 150 km, then one 150-300 km bin
NF = len(EF) - 1
BANDS = {"0-50": list(range(0, 5)), "50-150": list(range(5, 15)), "150-300": [15], "50-100": list(range(5, 10)), "100-150": list(range(10, 15))}
REGION = {**{f: "northeast" for f in ("09", "23", "25", "33", "44", "50", "34", "36", "42")},
          **{f: "midwest" for f in ("17", "18", "26", "39", "55", "19", "20", "27", "29", "31", "38", "46")},
          **{f: "south" for f in ("10", "11", "12", "13", "24", "37", "45", "51", "54", "01", "21", "28", "47", "05", "22", "40", "48")},
          **{f: "west" for f in ("04", "08", "16", "30", "32", "35", "49", "56", "02", "06", "15", "41", "53")}}
AXES = ("0deg", "45deg", "90deg", "135deg")                             # pair orientation, degrees clockwise from north
SUFFIX = (" city and borough", " census area", " municipality", " municipio", " borough", " parish", " county")


def _norm(s: str, drop_city: bool = False) -> str:
    s = str(s).lower().strip()
    for suf in SUFFIX:
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    if drop_city and s.endswith(" city"):
        s = s[:-5]
    s = re.sub(r"\bsaint\b", "st", s).replace("ste.", "ste").replace("st.", "st")
    return re.sub(r"[^a-z]", "", s)


def utility_incidence(cty: np.ndarray):
    """County x utility incidence from EIA-861 2023 (public), matched to FIPS by state + normalised county name."""
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    gz["GEOID"] = gz.GEOID.str.zfill(5)
    key1, key2 = {}, {}
    for g, st, nm in zip(gz.GEOID, gz.USPS, gz.NAME):
        key1.setdefault((st, _norm(nm)), []).append(g)
        key2.setdefault((st, _norm(nm, drop_city=True)), []).append(g)
    et = pd.read_excel(ROOT / "data" / "raw" / "eia" / "861" / "Service_Territory_2023.xlsx", sheet_name="Counties_States")
    pos = {c: k for k, c in enumerate(cty)}
    rows, cols, miss = [], [], 0
    uid = {u: k for k, u in enumerate(sorted(et["Utility Number"].unique()))}
    for u, st, nm in zip(et["Utility Number"], et["State"], et["County"]):
        g = key1.get((st, _norm(nm))) or key2.get((st, _norm(nm, drop_city=True)))
        if not g:
            miss += 1
            continue
        for gg in g:
            if gg in pos:
                rows.append(pos[gg]); cols.append(uid[u])
    M = np.zeros((len(cty), len(uid)), bool)
    M[rows, cols] = True
    return M, miss, len(et)


def pair_masks(D: pd.DataFrame, X: dict):
    cty = np.unique(D.county.to_numpy())
    M, miss, n_et = utility_incidence(cty)
    has = M.any(1)
    Mi = M.astype(np.int32)
    share = (Mi @ Mi.T) > 0
    known = has[:, None] & has[None, :]
    state = np.array([c[:2] for c in cty])
    same_state = state[:, None] == state[None, :]
    masks = {"U": share & known, "N": ~share & known, "S": same_state, "X": ~same_state,
             "XU": ~same_state & share & known, "XN": ~same_state & ~share & known,
             "SU": same_state & share & known, "SN": same_state & ~share & known}
    info = {"eia_rows": int(n_et), "eia_rows_unmatched": int(miss), "counties": int(len(cty)),
            "counties_with_a_utility": int(has.sum()), "utilities": int(M.shape[1])}
    ci = X["ci"]; first = pd.Series(np.arange(len(D))).groupby(ci).first().to_numpy()
    lat, lon = D.lat.to_numpy()[first], D.lon.to_numpy()[first]
    dx = (lon[None, :] - lon[:, None]) * np.cos(np.radians((lat[None, :] + lat[:, None]) / 2)); dy = lat[None, :] - lat[:, None]
    ang = np.degrees(np.arctan2(dx, dy)) % 180.0                                     # orientation of the pair, 0 = north-south
    axis = (((ang + 22.5) % 180.0) // 45.0).astype(int)                              # 0, 45, 90, 135 degrees
    reg = np.array([REGION.get(c[:2], "other") for c in cty]); same_reg = reg[:, None] == reg[None, :]
    desc = {f"{r}|{AXES[o]}": same_reg & (reg[:, None] == r) & (axis == o) for r in ("northeast", "midwest", "south", "west") for o in range(4)}
    return masks, desc, info


def class_stats(z, X, masks, Dc, cbin):
    """Per class and 10-km bin: different-storm reference (pooled), same-storm sums by storm on a common storm index, mean distance.
    cbin: county x county fine-bin index (-1 = same county or beyond 300 km)."""
    ci = X["ci"]; C = cbin.shape[0]
    S = np.bincount(ci, weights=z, minlength=C); n = np.bincount(ci, minlength=C).astype(float)
    si, sj, ss = X["si"], X["sj"], X["ss"]; dc = X["diffc"]
    kS_all = cbin[ci[si], ci[sj]]
    storms, sidx = np.unique(ss, return_inverse=True); NS = len(storms)
    ei, ej = X["ei"], X["ej"]; kE_all = cbin[ci[ei], ci[ej]]
    out = {}
    for name, mk in masks.items():
        diff = np.zeros(NF); dpairs = np.zeros(NF); dist = np.zeros(NF)
        okE = mk[ci[ei], ci[ej]] & (kE_all >= 0)
        ex_s = np.bincount(kE_all[okE], weights=(z[ei] * z[ej])[okE], minlength=NF)
        ex_c = np.bincount(kE_all[okE], minlength=NF).astype(float)
        for k in range(NF):
            Mk = np.triu((cbin == k) & mk, 1)
            ts, tc = S @ Mk @ S, n @ Mk @ n
            diff[k] = (ts - ex_s[k]) / max(tc - ex_c[k], 1); dpairs[k] = tc - ex_c[k]
        okS = dc & mk[ci[si], ci[sj]] & (kS_all >= 0)
        kS = kS_all[okS]; pr = (z[si] * z[sj])[okS]; dd = Dc[ci[si], ci[sj]][okS]
        Ssum = np.zeros((NS, NF)); Scnt = np.zeros((NS, NF))
        np.add.at(Ssum, (sidx[okS], kS), pr); np.add.at(Scnt, (sidx[okS], kS), 1.0)
        for k in range(NF):
            dist[k] = float(dd[kS == k].mean()) if (kS == k).any() else float("nan")
        out[name] = dict(diff=diff, dpairs=dpairs, Ssum=Ssum, Scnt=Scnt, dist=dist)
    return out, NS


def summarise(cs, NS, rng_seed, pairs=(("U", "N"), ("S", "X"), ("XU", "XN"), ("SU", "SN"))):
    rng = np.random.default_rng(rng_seed)
    W = np.stack([np.bincount(rng.integers(0, NS, NS), minlength=NS) for _ in range(B)]).astype(float)

    def per_bin(v, k):
        sp = v["Ssum"][:, k]; cp = v["Scnt"][:, k]
        return sp.sum() / max(cp.sum(), 1) - v["diff"][k], (W @ sp) / np.maximum(W @ cp, 1) - v["diff"][k]

    def matched(va, vb, cols):
        """Distance-matched fields: 10-km bins weighted by the pooled same-storm pair count of the two classes."""
        w = np.array([va["Scnt"][:, k].sum() + vb["Scnt"][:, k].sum() for k in cols], float)
        ok = np.array([va["Scnt"][:, k].sum() > 0 and vb["Scnt"][:, k].sum() > 0 for k in cols]); w = w * ok; w = w / w.sum()
        fa = fb = 0.0; ba = bb = 0.0
        for wk, k in zip(w, cols):
            if wk == 0:
                continue
            a0, a1 = per_bin(va, k); b0, b1 = per_bin(vb, k)
            fa, fb, ba, bb = fa + wk * a0, fb + wk * b0, ba + wk * a1, bb + wk * b1
        return fa, fb, ba, bb

    def field(v, cols):
        sp = v["Ssum"][:, cols].sum(1); cp = v["Scnt"][:, cols].sum(1)
        dref = (v["diff"][cols] * v["dpairs"][cols]).sum() / max(v["dpairs"][cols].sum(), 1)
        return sp.sum() / max(cp.sum(), 1) - dref, (W @ sp) / np.maximum(W @ cp, 1) - dref, int(cp.sum()), dref

    res = {}
    for nm, cols in BANDS.items():
        r = {}
        for c, v in cs.items():
            f, bs, npairs, dref = field(v, cols)
            r[c] = dict(field=float(f), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], same_pairs=npairs,
                        different_storm_ref=float(dref),
                        mean_km=float(np.nansum(v["dist"][cols] * v["Scnt"][:, cols].sum(0)) / max(v["Scnt"][:, cols].sum(), 1)))
        for a, b in pairs:
            fa, fb, ba, bb = matched(cs[a], cs[b], cols)
            d = ba - bb
            r[f"{a}-{b}"] = dict(diff=float(fa - fb), ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                 matched_fields=[float(fa), float(fb)], ratio=float(fa / fb) if fb > 0 else None)
        res[nm] = r
    return res


def main(smoke: bool = False) -> None:
    D = pd.read_parquet(ROWS)
    D = D[D.a24.notna()].reset_index(drop=True)
    X = build(D)
    masks, desc, info = pair_masks(D, X)
    ci = X["ci"]
    first = pd.Series(np.arange(len(D))).groupby(ci).first().to_numpy()
    la, lo = np.radians(D.lat.to_numpy()[first]), np.radians(D.lon.to_numpy()[first])
    Dc = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[:, None] - la[None, :]) / 2) ** 2
                                        + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2))
    cbin = np.searchsorted(EF, Dc, side="right") - 1
    cbin[Dc >= EF[-1]] = -1
    np.fill_diagonal(cbin, -1)
    if smoke:
        si, sj = X["si"][X["diffc"]], X["sj"][X["diffc"]]; k = cbin[ci[si], ci[sj]]
        print(info)
        for c, mk in {**masks, **desc}.items():
            m = mk[ci[si], ci[sj]] & (k >= 0)
            cnt = np.bincount(k[m], minlength=NF)
            print(c, "same-storm pairs by band", {b: int(cnt[cols].sum()) for b, cols in BANDS.items()}, "| smallest 10-km bin in 50-150:", int(cnt[5:15].min()))
        return
    y = D.a24.to_numpy(); g = D.storm.to_numpy()
    out = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (R2N)", "rows": int(len(D)), "matching": info,
           "note": "CI: storm bootstrap for the same-storm term, different-storm reference held fixed; class differences use the same resample",
           "residuals": {}}
    for nm, cols in (("e_P", P), ("e_PR", P + G)):
        e = y - oof(D[cols].to_numpy(), y, g); z = (e - e.mean()) / e.std()
        cs, NS = class_stats(z, X, masks, Dc, cbin)
        out["residuals"][nm] = summarise(cs, NS, SEED + 7 + (nm == "e_PR"))
        cd, _ = class_stats(z, X, desc, Dc, cbin)
        out.setdefault("N4_orientation", {})[nm] = {
            reg: summarise({f"{reg}|{o}": cd[f"{reg}|{o}"] for o in AXES}, NS, SEED + 11,
                           pairs=tuple((f"{reg}|{a}", f"{reg}|{b}") for a in AXES for b in AXES if AXES.index(a) < AXES.index(b)))["50-150"]
            for reg in ("northeast", "midwest", "south", "west")}
        for band in ("0-50", "50-150", "150-300"):
            r = out["residuals"][nm][band]
            print(nm, band, " | ".join(f"{c} {r[c]['field']:+.3f} [{r[c]['ci'][0]:+.3f}, {r[c]['ci'][1]:+.3f}] n={r[c]['same_pairs']} {r[c]['mean_km']:.0f}km"
                                       for c in masks), flush=True)
            print("    matched:", " | ".join(f"{d} {r[d]['diff']:+.3f} [{r[d]['ci'][0]:+.3f}, {r[d]['ci'][1]:+.3f}] ({r[d]['matched_fields'][0]:+.3f} vs {r[d]['matched_fields'][1]:+.3f}, ratio {r[d]['ratio'] if r[d]['ratio'] is None else round(r[d]['ratio'], 2)})"
                                      for d in ("U-N", "S-X", "XU-XN", "SU-SN")), flush=True)
        for reg, v in out["N4_orientation"][nm].items():
            print("    N4", reg, " | ".join(f"{o} {v[f'{reg}|{o}']['field']:+.3f} n={v[f'{reg}|{o}']['same_pairs']}" for o in AXES), flush=True)
    r = out["residuals"]["e_PR"]["50-150"]

    def passes(d):
        return bool(r[d]["ci"][0] > 0 and r[d]["ratio"] is not None and r[d]["ratio"] >= 1.5)
    out["N1_utility"] = passes("U-N"); out["N2_state"] = passes("S-X")
    out["N3_utility_within_cross_state"] = bool(r["XU-XN"]["ci"][0] > 0); out["N3_utility_within_same_state"] = bool(r["SU-SN"]["ci"][0] > 0)
    print("N1 utility:", out["N1_utility"], "| N2 state:", out["N2_state"], "| N3 utility within cross-state:", out["N3_utility_within_cross_state"],
          "within same state:", out["N3_utility_within_same_state"])
    (RES / "regional_field_org.json").write_text(json.dumps(out, indent=1) + "\n")


SIZES = (("2-30", 2, 30), ("31-100", 31, 100), ("101-300", 101, 300), ("301+", 301, 10 ** 9))


def eventscale() -> None:
    """R2N amendment 1 (N5): does the range of the field grow with the size of the event? Same correlogram, same residuals;
    same-storm pairs split by the storm's number of county-episodes. Range statistic per class: q = field(100-150) / field(0-50)
    (e_P), so the per-class residual variance cancels. Storm bootstrap within class; the different-storm reference is the
    pooled one of R2F (static similarity does not depend on the storm's size)."""
    from regional_field import NAMES, correlogram
    D = pd.read_parquet(ROWS); D = D[D.a24.notna()].reset_index(drop=True); X = build(D)
    y = D.a24.to_numpy(); g = D.storm.to_numpy(); ci, cbin = X["ci"], X["cbin"]
    nst = D.groupby("storm").size()
    ok = X["diffc"]; si, sj, ss = X["si"][ok], X["sj"][ok], X["ss"][ok]; k = cbin[ci[si], ci[sj]]; ns = nst.reindex(ss).to_numpy()
    rng = np.random.default_rng(SEED + 13); out = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (R2N amendment 1, N5)", "rows": int(len(D))}
    for nm, cols in (("e_P", P), ("e_PR", P + G)):
        e = y - oof(D[cols].to_numpy(), y, g); z = (e - e.mean()) / e.std()
        dref = correlogram(z, D, X)["all"]["diff"]
        res, boots = {}, {}
        for lab, lo, hi in SIZES:
            m = (ns >= lo) & (ns <= hi); st = ss[m]; kk = k[m]; pr = (z[si[m]] * z[sj[m]])
            u, inv = np.unique(st, return_inverse=True); NS = len(u)
            Ssum = np.zeros((NS, len(NAMES))); Scnt = np.zeros((NS, len(NAMES)))
            np.add.at(Ssum, (inv, kk), pr); np.add.at(Scnt, (inv, kk), 1.0)
            W = np.stack([np.bincount(rng.integers(0, NS, NS), minlength=NS) for _ in range(B)]).astype(float)
            f = Ssum.sum(0) / np.maximum(Scnt.sum(0), 1) - dref[:len(NAMES)]
            fb = (W @ Ssum) / np.maximum(W @ Scnt, 1) - dref[None, :len(NAMES)]
            q, qb = f[2] / f[0], fb[:, 2] / fb[:, 0]
            boots[lab] = qb
            res[lab] = dict(storms=int(NS), pairs=Scnt.sum(0).astype(int).tolist(), field={b: float(v) for b, v in zip(NAMES, f)},
                            q_100_150_over_0_50=float(q), q_ci=[float(np.quantile(qb, .025)), float(np.quantile(qb, .975))],
                            q_150_300_over_0_50=float(f[3] / f[0]))
            print(nm, lab, f"storms {NS} | field", " ".join(f"{b} {v:+.3f}" for b, v in zip(NAMES, f)), f"| q {q:.2f} [{np.quantile(qb, .025):.2f}, {np.quantile(qb, .975):.2f}]", flush=True)
        d = boots["301+"] - boots["2-30"]
        res["q_301+_minus_2-30"] = dict(diff=float(res["301+"]["q_100_150_over_0_50"] - res["2-30"]["q_100_150_over_0_50"]),
                                         ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])
        out[nm] = res
    r = out["e_P"]; qs, ql = r["2-30"]["q_100_150_over_0_50"], r["301+"]["q_100_150_over_0_50"]
    out["N5_event_dependent_range"] = bool(r["q_301+_minus_2-30"]["ci"][0] > 0 and qs > 0 and ql >= 1.5 * qs)
    print("N5 event-dependent range:", out["N5_event_dependent_range"], "| q small", round(qs, 2), "q largest", round(ql, 2), r["q_301+_minus_2-30"])
    (RES / "regional_field_eventscale.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[:1] == ["eventscale"]:
        eventscale()
    else:
        main(smoke=_ARGS[:1] == ["smoke"])
