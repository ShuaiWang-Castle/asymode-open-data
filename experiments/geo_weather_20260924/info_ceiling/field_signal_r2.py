"""R2N-F2 (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): on the independent EAGLE-I sample I of R2R (66k county-episodes,
2018-2025, peaks outside the panel windows), at each episode's own peak hour: does the restoration progress of the
neighbouring counties observed up to that hour predict the restoration over the next 24 h (a24) beyond the own peak, time and
the regional burden, and does splitting the neighbours by a shared utility (EIA-861 2023) add to it?
  python field_signal_r2.py build   -> evidence_cache/field_signal_r2_rows.parquet (R2R rows + neighbour signals; not in git)
  python field_signal_r2.py smoke   -> coverage only (no target)
  python field_signal_r2.py         -> results/v1/info_ceiling/field_signal_r2.json
Episodes are rebuilt with the code of regional_restoration_r2.main (same rules) and matched to its rows on (county, peak hour).
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb  # noqa: F401   (before anything that may load another OpenMP runtime)
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_replication import HOR, PEAK_W, county_table, haversine, load_span, panel_windows  # noqa: E402
from congestion_structure import STEPS  # noqa: E402
from probe import RES  # noqa: E402
from regional_restoration_r2 import B, ROWS, SEED, T_REF, oof  # noqa: E402

OUTROWS = STEPS.parent / "field_signal_r2_rows.parquet"          # not in git
RADIUS_KM, LOOKBACK_H, ELL_KM = 300.0, 72, 100.0
SEED_PLACEBO = 20261218
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
G = ["g0", "g1", "g2"]
TAGS = ("d", "u", "n")
KEYS = ("rate", "prog", "mass")


def _signals(fw, cur, d, cust, share, rng):
    """fw: neighbours x hours up to and including the own peak (NaN = unreported). Same rules as field_signal.signals."""
    fv = np.where(np.isnan(fw), -1.0, fw)
    m = fv.max(1); tau = fw.shape[1] - 1 - fv.argmax(1)
    elig = (m >= 0.01) & (tau >= 3) & (m * cust >= 500) & np.isfinite(cur)
    c = np.nan_to_num(cur, nan=0.0)
    rate = np.clip(np.log((m + 1e-3) / (c + 1e-3)) / np.maximum(tau, 1), 0, 0.5)
    prog = np.clip(1 - c / np.maximum(m, 1e-9), 0, 1)
    w = np.exp(-0.5 * (d / ELL_KM) ** 2) * cust * np.maximum(m, 0) * elig
    plc = share.copy(); band = np.minimum((d // 50).astype(int), 5)
    for k in np.unique(band):
        idx = np.where(band == k)[0]; plc[idx] = share[rng.permutation(idx)]
    out = {}
    for lab, sh in (("", share), ("p", plc)):
        for tag, sel in (("d", np.ones_like(sh)), ("u", sh), ("n", ~sh)):
            if lab == "p" and tag == "d":
                continue
            ww = w * sel; W = ww.sum()
            out[f"F{tag}{lab}_rate"] = float((ww * rate).sum() / W) if W > 0 else np.nan
            out[f"F{tag}{lab}_prog"] = float((ww * prog).sum() / W) if W > 0 else np.nan
            out[f"F{tag}{lab}_mass"] = float(np.log1p(W / 1000.0))
    return out


def build(years=None) -> None:
    from congestion_structure import clusters
    from regional_field_org import utility_incidence
    years = years or list(range(2018, 2026))
    fips, la, lo, cust = county_table(); C = len(fips)
    D = haversine(la, lo, la, lo)
    big = cust >= 1000
    M_u, miss, n_et = utility_incidence(np.asarray(fips).astype(str)); Mi = M_u.astype(np.int32)
    NB = [np.where((D[c] <= RADIUS_KM) & (np.arange(C) != c))[0] for c in range(C)]
    SH = [(Mi[NB[c]] @ Mi[c]) > 0 for c in range(C)]
    wins = panel_windows(); first_ts = None; rows = []
    rng = np.random.default_rng(SEED_PLACEBO)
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
        col = {f_: j for j, f_ in enumerate(fips)}
        j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
        h = q // 4
        counts = np.zeros((C, NH), np.float64); np.add.at(counts, (jj, h), df.customers_out.to_numpy(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.clip(np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan), 0, 1)
        pos = df.customers_out.to_numpy() > 0; day0 = t0.floor("D")
        dd = ((df.ts[pos] - day0) / pd.Timedelta(days=1)).astype(int).to_numpy()
        ND = int((hi_ts.floor("D") - day0) / pd.Timedelta(days=1)) + 1
        posday = np.zeros((C, ND), bool); posday[jj[pos], dd] = True
        del df, counts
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
        _ = clusters                                                    # storms are taken from the R2R rows on the join
        for e in iI:
            c, Pk = ca[e], pa[e]; nb = NB[c]; a0 = max(Pk - LOOKBACK_H + 1, 0)
            sg = _signals(f[nb, a0:Pk + 1], f[nb, Pk], D[c, nb], cust[nb], SH[c], rng)
            rows.append(dict(county=str(fips[c]), tpk=float((pt[e] - T_REF) / pd.Timedelta(hours=1)), **sg))
        print(Y, f"episodes {len(iI)}, rows so far {len(rows)}", flush=True)
        del f, posday
    F = pd.DataFrame(rows)
    R = pd.read_parquet(ROWS)
    J = R.merge(F, on=["county", "tpk"], how="left", validate="one_to_one")
    miss_ = int(J["Fd_mass"].isna().sum())
    J.to_parquet(OUTROWS)
    print("saved", J.shape, "->", OUTROWS.name, "| R2R rows without a rebuilt episode:", miss_, "| EIA rows unmatched:", miss, "of", n_et)


def smoke() -> None:
    J = pd.read_parquet(OUTROWS); S = J[J.a24.notna()]
    print("rows", len(J), "with a24", len(S), "| any eligible neighbour", float(np.isfinite(S.Fd_rate).mean()),
          "| sharing", float(np.isfinite(S.Fu_rate).mean()), "| non-sharing", float(np.isfinite(S.Fn_rate).mean()))


def main() -> None:
    J = pd.read_parquet(OUTROWS); S = J[J.a24.notna()].reset_index(drop=True)
    y = S.a24.to_numpy(); g = S.storm.to_numpy()
    cols = lambda tags, lab="": [f"F{t}{lab}_{k}" for t in tags for k in KEYS]  # noqa: E731
    Xs = {"PG": S[P + G].to_numpy(), "PGF": S[P + G + cols(("d",))].to_numpy(),
          "PGFU": S[P + G + cols(("u", "n"))].to_numpy(), "PGFP": S[P + G + cols(("u", "n"), "p")].to_numpy()}
    pr = {k: oof(X, y, g) for k, X in Xs.items()}
    r2 = {k: float(1 - ((y - v) ** 2).sum() / ((y - y.mean()) ** 2).sum()) for k, v in pr.items()}
    _, gi = np.unique(g, return_inverse=True); NG = gi.max() + 1
    se = {k: np.bincount(gi, weights=(y - v) ** 2, minlength=NG) for k, v in pr.items()}
    cnt = np.bincount(gi, minlength=NG).astype(float)
    bs = np.random.default_rng(SEED + 21); Wb = np.stack([np.bincount(bs.integers(0, NG, NG), minlength=NG) for _ in range(B)]).astype(float)

    def gain(a, b, sel=None):
        sa, sb, cn = (se[a], se[b], cnt) if sel is None else sel
        pt_ = 1 - np.sqrt(sa.sum() / cn.sum()) / np.sqrt(sb.sum() / cn.sum())
        d = 1 - np.sqrt((Wb @ sa) / (Wb @ cn)) / np.sqrt((Wb @ sb) / (Wb @ cn))
        return [float(pt_), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
    res = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (R2N-F2)", "n": int(len(S)), "storms": int(NG), "oof_r2": r2,
           "J1_PGF_vs_PG": gain("PGF", "PG"), "J2_PGFU_vs_PGF": gain("PGFU", "PGF"), "J3_PGFU_vs_PGFP": gain("PGFU", "PGFP"),
           "PGFP_vs_PGF": gain("PGFP", "PGF")}
    res["J1"] = bool(res["J1_PGF_vs_PG"][1] > 0); res["J2"] = bool(res["J2_PGFU_vs_PGF"][1] > 0); res["J3"] = bool(res["J3_PGFU_vs_PGFP"][1] > 0)
    res["organisational_signal"] = bool(res["J2"] and res["J3"])
    bc = np.digitize(S.b150.to_numpy(), [.005, .05]); res["by_burden"] = {}
    for k, nm in enumerate(("< 0.5%", "0.5-5%", ">= 5%")):
        m = bc == k
        sel = {a: np.bincount(gi[m], weights=((y - pr[a]) ** 2)[m], minlength=NG) for a in pr}; cm = np.bincount(gi[m], minlength=NG).astype(float)
        res["by_burden"][nm] = {"n": int(m.sum()), "PGF_vs_PG": gain(None, None, (sel["PGF"], sel["PG"], cm)),
                                "PGFU_vs_PGF": gain(None, None, (sel["PGFU"], sel["PGF"], cm)), "PGFU_vs_PGFP": gain(None, None, (sel["PGFU"], sel["PGFP"], cm))}
    pc = lambda v: f"{100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]"  # noqa: E731
    print("n", res["n"], "storms", NG, "| OOF R2", {k: round(v, 4) for k, v in r2.items()})
    for k in ("J1_PGF_vs_PG", "J2_PGFU_vs_PGF", "J3_PGFU_vs_PGFP", "PGFP_vs_PGF"):
        print(k, pc(res[k]))
    for nm, v in res["by_burden"].items():
        print("  burden", nm, v["n"], "| F vs PG", pc(v["PGF_vs_PG"]), "| U vs F", pc(v["PGFU_vs_PGF"]), "| U vs placebo", pc(v["PGFU_vs_PGFP"]))
    print("J1", res["J1"], "J2", res["J2"], "J3", res["J3"], "-> organisational signal:", res["organisational_signal"])
    (RES / "field_signal_r2.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[:1] == ["build"]:
        build([int(a) for a in _ARGS[1:]] or None)
    elif _ARGS[:1] == ["smoke"]:
        smoke()
    else:
        main()
