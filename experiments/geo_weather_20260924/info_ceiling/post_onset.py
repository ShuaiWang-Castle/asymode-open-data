"""Unified post-onset benchmark at origin +48 h (notes/POST_ONSET_BENCHMARK_SCOPE_20261210_ZH.md). Public panel D.

  python post_onset.py fit     LightGBM arms GBM and GBMb, event folds -> OUT/post48_<arm>.npy
  python post_onset.py score   all arms -> results/v1/info_ceiling/post_onset_48.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from probe import BOOT_SEED, B, EXP, OUT, REGIMES, RES, ROOT, TRAJ_PARAMS, TRAJ_ROUNDS, folds, load_static
from score_dose import collect

sys.path.insert(0, str(EXP))
SHIFT = 48
H = 144 - SHIFT
NEURAL = {"host": "v1r48_host_s0", "hostF": "v1r48_hostf_s0", "RKF": "v1r48_rkf_s0", "Zhu": "v1r48_zhu_s0"}
SIZE_BINS = [(.01, .05), (.05, .10), (.10, .25), (.25, 1.01)]


def panel():
    import screen
    F = screen.load("v1D"); Fs = screen.shift_origin(F, SHIFT)
    hist = screen.hist_features(F["y_full"][:, SHIFT:SHIFT + 72].astype(np.float64), F["obs_full"][:, SHIFT:SHIFT + 72].astype(bool))
    return F, Fs, hist


def b_block(s, hist):
    """B block at the new origin: the five history inputs recomputed over the 72 hours before it, the rest unchanged."""
    cols = list(s["Bcols"].astype(str)); Bn = s["B"].astype(np.float32).copy()
    for j, c in enumerate(["y0", "prefix_p_max_prefix", "prefix_p_mean_66_71", "prefix_p_trend_65_71", "prefix_prefix_active_share"]):
        Bn[:, cols.index(c)] = hist[:, j]
    return Bn


def rows(Bn, Wh, extra, units, hrs):
    ui, hi = np.repeat(units, len(hrs)), np.tile(hrs, len(units))
    parts = [Bn[ui], Wh[ui, SHIFT + hi], hi[:, None].astype(np.float32)]
    if extra is not None:
        parts.append(extra[ui])
    return np.concatenate(parts, 1).astype(np.float32), ui, hi


def fit() -> None:
    import lightgbm as lgb
    s = load_static(); F, Fs, hist = panel()
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r"))
    y, m, w = Fs["y"].astype(np.float32), Fs["m"].astype(np.float32), s["w"].astype(np.float32)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); assert np.array_equal(zb["fips"].astype(str), np.asarray(F["fips"]).astype(str))
    rings = np.nan_to_num(zb["rings"][:, int(zb["col_origin"]) + SHIFT - 1, :].astype(np.float32))      # the hour before the new origin
    Bn = b_block(s, hist)
    params = dict(TRAJ_PARAMS, num_threads=2)
    for arm, extra in (("GBM", None), ("GBMb", rings)):
        f = OUT / f"post48_{arm}.npy"
        if f.exists():
            print(arm, "exists"); continue
        P = np.zeros(y.shape, np.float32); t0 = time.time()
        for k, dev, outer in folds():
            X, ui, hi = rows(Bn, Wh, extra, dev, np.arange(0, H, 2)); ok = m[ui, hi] > 0
            bst = lgb.train(params, lgb.Dataset(X[ok], y[ui, hi][ok], weight=w[ui][ok], free_raw_data=True), TRAJ_ROUNDS)
            Xo, uo, ho = rows(Bn, Wh, extra, outer, np.arange(H))
            P[uo, ho] = np.clip(bst.predict(Xo), 0, 1)
            print(f"{arm} fold {k} done ({time.time() - t0:.0f} s)", flush=True)
        np.save(f, P)


def empirical(y, m, w, y0, reg):
    """EMP: size-class x regime survival of the stock for units out at the origin; regime climatology for the others."""
    P = np.zeros_like(y); out = y0 >= .01
    for k, dev, outer in folds():
        for r in REGIMES:
            for lo, hi in SIZE_BINS:
                tr = np.isin(np.arange(len(y)), dev) & (reg == r) & (y0 >= lo) & (y0 < hi)
                te = np.isin(np.arange(len(y)), outer) & (reg == r) & (y0 >= lo) & (y0 < hi)
                if not te.any():
                    continue
                if tr.sum() < 5:                                            # pool regimes when a cell is too thin
                    tr = np.isin(np.arange(len(y)), dev) & (y0 >= lo) & (y0 < hi)
                ratio = (w[tr, None] * m[tr] * y[tr] / y0[tr, None]).sum(0) / np.maximum((w[tr, None] * m[tr]).sum(0), 1e-12)
                P[te] = np.clip(y0[te, None] * ratio[None, :], 0, 1)
            tr = np.isin(np.arange(len(y)), dev) & (reg == r) & ~out; te = np.isin(np.arange(len(y)), outer) & (reg == r) & ~out
            clim = (w[tr, None] * m[tr] * y[tr]).sum(0) / np.maximum((w[tr, None] * m[tr]).sum(0), 1e-12)
            P[te] = clim[None, :]
    P[:, H:] = 0
    return P


def etr(P, y0, frac, hrs=H):
    below = P[:, :hrs] <= frac * y0[:, None]
    return np.where(below.any(1), np.argmax(below, 1) + 1, hrs + 1).astype(float)


def score() -> None:
    s = load_static(); F, Fs, hist = panel()
    y, m, y0, w = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float), s["w"].astype(float)
    reg, fam, peak = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float)
    n = len(y); cnt = m.sum(1)
    arms = {"PER": np.where(np.arange(144)[None, :] < H, y0[:, None], 0.0), "EMP": empirical(y, m, w, y0, reg)}
    for a_ in ("GBM", "GBMb"):
        if (OUT / f"post48_{a_}.npy").exists():
            arms[a_] = np.load(OUT / f"post48_{a_}.npy").astype(float)
    for a_, lab in NEURAL.items():
        P = collect(lab, n)[0]
        if not np.isnan(P).all():
            arms[a_] = P
    keys = sorted(set(zip(reg, fam))); gid = {kk: j for j, kk in enumerate(keys)}; g = np.array([gid[kk] for kk in zip(reg, fam)])
    rng = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in REGIMES:
        js = np.array([gid[kk] for kk in keys if kk[0] == r]); counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)

    def sse(P, hours=H):
        mm = m * (np.arange(144) < hours)[None, :]
        return (mm * (np.nan_to_num(P) - y) ** 2).sum(1)

    def rel(a, b, sub):
        def gs(v):
            o = np.zeros(len(keys)); np.add.at(o, g[sub], (w * v)[sub]); return o
        qa, qb = counts @ gs(a), counts @ gs(b); okb = qb > 0
        d = 1 - np.sqrt(qa[okb] / qb[okb])
        return [float(1 - np.sqrt((w * a)[sub].sum() / (w * b)[sub].sum())), float(np.quantile(d, .025)), float(np.quantile(d, .975))]

    out_ = y0 >= .01; S = peak >= .10
    obs_pk = np.where(m > 0, y, 0)[:, :H].max(1)
    yobs = np.where(m > 0, y, np.inf)                                # unobserved hours never count as restored
    res = {"shift": SHIFT, "horizon_h": H, "units": int((cnt > 0).sum()), "out_at_origin": int((out_ & (cnt > 0)).sum()), "arms": {}}
    ref = arms["hostF"]
    strata = {"all": np.ones(n, bool), "out": out_, "not_out": ~out_, "S": S, **{r: reg == r for r in REGIMES}}
    for name, P in arms.items():
        av = ~np.isnan(P[:, :H]).any(1) & ~np.isnan(ref[:, :H]).any(1) & (cnt > 0)
        row = {"units": int(av.sum()), "rmse": {}, "vs_hostF": {}}
        for sk, sv in strata.items():
            sub = av & sv
            if sub.sum() < 10:
                continue
            row["rmse"][sk] = float(np.sqrt((w * sse(P))[sub].sum() / (w * m[:, :H].sum(1))[sub].sum()))
            if name != "hostF":
                row["vs_hostF"][sk] = rel(sse(P), sse(ref), sub)
        if name != "hostF":
            row["vs_hostF"]["first48_all"] = rel(sse(P, 48), sse(ref, 48), av)
        row["false_peaks"] = int(((np.nan_to_num(P[:, :H]).max(1) >= .10) & (obs_pk < .10) & av).sum())
        e_sel = av & out_
        for frac, lab in ((.5, "half"), (.1, "ninety")):
            to, tp = etr(yobs, y0, frac), etr(np.nan_to_num(P), y0, frac)
            ae = np.abs(tp - to)[e_sel]
            row[f"etr_{lab}"] = dict(mae_h=float(np.average(ae, weights=w[e_sel])), median_ae_h=float(np.median(ae)),
                                     obs_median_h=float(np.median(to[e_sel])), pred_median_h=float(np.median(tp[e_sel])), units=int(e_sel.sum()))
        res["arms"][name] = row
    if "GBM" in arms and "GBMb" in arms:
        av = ~np.isnan(arms["GBM"][:, :H]).any(1) & (cnt > 0)
        res["GBMb_vs_GBM"] = {sk: rel(sse(arms["GBMb"]), sse(arms["GBM"]), av & sv) for sk, sv in strata.items() if (av & sv).sum() >= 10}
    (RES / "post_onset_48.json").write_text(json.dumps(res, indent=1) + "\n")
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print(f"units {res['units']}, out at origin {res['out_at_origin']}")
    for name, row in res["arms"].items():
        vs = row["vs_hostF"]
        print(f"{name:6s} RMSE all {row['rmse']['all']:.4f} out {row['rmse']['out']:.4f} | vs hostF all {f(vs['all']) if 'all' in vs else '-':>24} out {f(vs['out']) if 'out' in vs else '-':>24} "
              f"not_out {f(vs['not_out']) if 'not_out' in vs else '-':>24} S {f(vs['S']) if 'S' in vs else '-':>24} | FP {row['false_peaks']} | ETR50 MAE {row['etr_half']['mae_h']:.1f} h "
              f"(pred med {row['etr_half']['pred_median_h']:.0f}, obs {row['etr_half']['obs_median_h']:.0f}) ETR90 MAE {row['etr_ninety']['mae_h']:.1f} h", flush=True)
    if "GBMb_vs_GBM" in res:
        print("GBMb vs GBM:", {k: f(v) for k, v in res["GBMb_vs_GBM"].items()})


if __name__ == "__main__":
    {"fit": fit, "score": score}[sys.argv[1]]()
