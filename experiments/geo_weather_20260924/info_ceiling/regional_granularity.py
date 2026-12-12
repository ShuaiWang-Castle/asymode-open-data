"""R2G (notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md): does the way an outage arrives (15-min onset shape: one jump vs a
gradual accumulation, a proxy of failure granularity) predict its restoration at the peak, and does it explain the regional burden's
effect? Sample I county-episodes; onset window = the 24 h before the end of the peak hour (past data only).
  python regional_granularity.py smoke [years]   (feature build only, no model)
  python regional_granularity.py                 -> results/v1/info_ceiling/regional_granularity.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb  # noqa: F401   (load its OpenMP runtime first)
import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import load_span  # noqa: E402
from regional_context import CACHE as CTX, KF, gain  # noqa: E402
from regional_field import build as field_build, correlogram, summarise  # noqa: E402
from regional_restoration_r2 import SEED, T_REF, oof  # noqa: E402
from probe import RES  # noqa: E402

P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
G = ["g0_d0", "g1_d0", "g2_d0"]
K = [f"{k}_d0" for k in KF]
S = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac", "J1_cty"]
WIN_SLOTS = 100                                                      # [P - 24 h, P + 1 h) in 15-min slots
PCLS = [.05, .10, .25, np.inf]
BCLS = [0.0, .005, .02, .05, np.inf]


def onset_features(rows: pd.DataFrame, years) -> pd.DataFrame:
    feats = []
    for Y in years:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        h0, h1 = (y0 - T_REF) / pd.Timedelta(hours=1), (y1 - T_REF) / pd.Timedelta(hours=1)
        R = rows[(rows.tpk >= h0) & (rows.tpk < h1)]
        if R.empty:
            continue
        df = load_span(y0 - pd.Timedelta(days=2), y1 + pd.Timedelta(days=2))
        t0 = df.ts.min().floor("h")
        q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        ranq = np.bincount(q, minlength=q.max() + 1) >= 5                  # valid snapshots, as in the hourly build
        keep = ranq[q] & df.fips.isin(set(R.county)).to_numpy()
        d = pd.DataFrame({"fips": df.fips.to_numpy()[keep], "q": q[keep], "v": df.customers_out.to_numpy(float)[keep]})
        del df
        d = d.groupby(["fips", "q"], as_index=False).v.sum().sort_values(["fips", "q"])
        uf, first = np.unique(d.fips.to_numpy(), return_index=True)
        idx = dict(zip(uf, zip(first, np.r_[first[1:], len(d)])))
        dq, dv = d.q.to_numpy(), d.v.to_numpy()
        s0 = ((T_REF + pd.to_timedelta(R.tpk.to_numpy() - 24, unit="h")) - t0) / pd.Timedelta(minutes=15)
        out = np.full((len(R), 6), np.nan)
        for n, (f, a) in enumerate(zip(R.county.to_numpy(), s0.astype(np.int64))):
            if a < 0 or a + WIN_SLOTS > len(ranq):
                continue
            vs = a + np.flatnonzero(ranq[a:a + WIN_SLOTS])
            if len(vs) < 60:
                continue
            ser = np.zeros(len(vs))
            if f in idx:
                lo_, hi_ = idx[f]; rq, rv = dq[lo_:hi_], dv[lo_:hi_]
                m = (rq >= a) & (rq < a + WIN_SLOTS); pos = np.searchsorted(vs, rq[m]); ok = (pos < len(vs)) & (vs[np.minimum(pos, len(vs) - 1)] == rq[m])
                ser[pos[ok]] = rv[m][ok]
            cpk = ser.max()
            if cpk <= 0:
                continue
            inc = np.diff(ser); pinc = np.sort(inc[inc > 0])[::-1]
            t90 = int(np.argmax(ser >= .9 * cpk)); below = np.flatnonzero(ser[:t90 + 1] <= .1 * cpk)
            cens = len(below) == 0; t10 = 0 if cens else int(below[-1])
            out[n] = [pinc[0] / cpk if len(pinc) else 0.0, pinc[:3].sum() / cpk if len(pinc) else 0.0, float((inc >= .05 * cpk).sum()),
                      (vs[t90] - vs[t10]) * .25, float(cens), ser[0] / cpk]
        F = pd.DataFrame(out, columns=S[:-1], index=R.index)
        feats.append(F)
        print(Y, f"rows {len(R)}, onset features for {int(np.isfinite(out[:, 0]).sum())}", flush=True)
    F = pd.concat(feats)
    D = rows.join(F)
    j = D.J1.to_numpy(); c = D.county.to_numpy()
    s = pd.Series(j).groupby(c).transform("sum").to_numpy(); k = pd.Series(np.isfinite(j).astype(float)).groupby(c).transform("sum").to_numpy()
    D["J1_cty"] = np.where(k - np.isfinite(j) > 0, (np.nan_to_num(s) - np.nan_to_num(j)) / np.maximum(k - np.isfinite(j), 1), np.nan)   # leave-one-out
    return D


def analyse(Dall: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    permG = rng.permutation(len(Dall)); permS = np.random.default_rng(SEED + 1).permutation(len(Dall))
    Gp = Dall[G].to_numpy()[permG]; Sp = Dall[S].to_numpy()[permS]
    ok = Dall.a24.notna().to_numpy(); D = Dall[ok].reset_index(drop=True); Gp, Sp = Gp[ok], Sp[ok]
    y, g = D.a24.to_numpy(), D.storm.to_numpy(); allr = np.ones(len(D), bool)
    X = lambda cols: D[cols].to_numpy()
    pred = {"P+G+K": oof(X(P + G + K), y, g), "P+G+K+S": oof(X(P + G + K + S), y, g), "P+G+K+S_perm": oof(np.c_[X(P + G + K), Sp], y, g),
            "P+G": oof(X(P + G), y, g), "P+G_perm": oof(np.c_[X(P), Gp], y, g),
            "P+S": oof(X(P + S), y, g), "P+S+G": oof(X(P + S + G), y, g), "P+S+G_perm": oof(np.c_[X(P + S), Gp], y, g)}
    r2 = {k: float(1 - ((y - v) ** 2).sum() / ((y - y.mean()) ** 2).sum()) for k, v in pred.items()}
    out = {"design": "notes/REGIONAL_CONGESTION_EVIDENCE_SCOPE_20261211_ZH.md (R2G)", "rows": int(len(D)),
           "rows_with_onset": int(np.isfinite(D.J1).sum()), "oof_r2": r2,
           "G2_onset_vs_permuted": gain(y, pred["P+G+K+S"], pred["P+G+K+S_perm"], g, allr, SEED + 50),
           "G2_onset_vs_base": gain(y, pred["P+G+K+S"], pred["P+G+K"], g, allr, SEED + 51),
           "burden_gain_without_onset": gain(y, pred["P+G"], pred["P+G_perm"], g, allr, SEED + 52),
           "burden_gain_with_onset": gain(y, pred["P+S+G"], pred["P+S+G_perm"], g, allr, SEED + 53),
           "onset_vs_burden_alone": gain(y, pred["P+S"], pred["P+G"], g, allr, SEED + 54)}
    out["G2"] = bool(out["G2_onset_vs_permuted"][1] > 0)
    a, b = out["burden_gain_with_onset"][0], out["burden_gain_without_onset"][0]
    out["G3_absorbed_share"] = float(1 - a / b) if b > 0 else None
    out["G3"] = ("mostly granularity" if out["G3_absorbed_share"] is not None and out["G3_absorbed_share"] >= .5 else
                 "partly" if out["G3_absorbed_share"] is not None and out["G3_absorbed_share"] >= .2 else "not explained by onset granularity")
    # G1: county-demeaned jump share by regional burden class within own-peak classes
    jd = (D.J1 - D.J1_cty).to_numpy(); pc = np.digitize(D.peak.to_numpy(), PCLS[1:-1]); bc = np.digitize(D.b150.to_numpy(), BCLS[1:-1])
    tab = {}
    for i, pn in enumerate(("5-10%", "10-25%", ">=25%")):
        tab[pn] = {}
        for kk, bn in enumerate(("<0.5%", "0.5-2%", "2-5%", ">=5%")):
            m = (pc == i) & (bc == kk) & np.isfinite(jd)
            tab[pn][bn] = [round(float(jd[m].mean()), 3) if m.any() else None, round(float(D.J1.to_numpy()[m].mean()), 3) if m.any() else None, int(m.sum())]
    out["G1_jump_share_by_burden"] = tab
    # G4: field left after the onset shape
    e = y - pred["P+G+K+S"]; z = (e - e.mean()) / e.std()
    s = summarise(correlogram(z, D, field_build(D)), SEED + 55)["all"]
    prev = json.loads((RES / "regional_context.json").read_text())["K4"]
    out["G4_field"] = {bb: dict(with_onset=s[bb]["field"], ci=s[bb]["ci"], before=prev[bb]["field_with_context"],
                                absorbed_share=1 - s[bb]["field"] / prev[bb]["field_with_context"]) for bb in ("0-50", "50-150")}
    pr = lambda v: [round(100 * x, 1) for x in v]
    print("R2", {k: round(v, 3) for k, v in r2.items()})
    print("G2 onset vs permuted", pr(out["G2_onset_vs_permuted"]), "| vs base", pr(out["G2_onset_vs_base"]), "| G2:", out["G2"])
    print("burden gain without onset", pr(out["burden_gain_without_onset"]), "| with onset", pr(out["burden_gain_with_onset"]),
          "| absorbed share", None if out["G3_absorbed_share"] is None else round(out["G3_absorbed_share"], 2), "| G3:", out["G3"],
          "| onset alone vs burden alone", pr(out["onset_vs_burden_alone"]))
    for pn, v in tab.items():
        print("G1", pn, v)
    print("G4", {bb: (round(v["with_onset"], 3), round(v["absorbed_share"], 2)) for bb, v in out["G4_field"].items()})
    (RES / "regional_granularity.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    rows = pd.read_parquet(CTX)
    if _ARGS[:1] == ["smoke"]:
        D = onset_features(rows, [int(a) for a in _ARGS[1:]] or [2018])
        print("smoke:", D.shape, "| rows with onset features", int(np.isfinite(D.J1).sum()), "| non-finite J1_cty", int((~np.isfinite(D.J1_cty)).sum()))
    else:
        analyse(onset_features(rows, list(range(2018, 2026))))
