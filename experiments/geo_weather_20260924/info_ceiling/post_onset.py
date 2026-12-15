"""Unified post-onset benchmark at origin +48 h (notes/POST_ONSET_BENCHMARK_SCOPE_20261210_ZH.md). Public panel D.

  python post_onset.py fit     LightGBM arms GBM and GBMb, event folds -> OUT/post48_<arm>.npy
  python post_onset.py score   all arms -> results/v1/info_ceiling/post_onset_48.json
  python post_onset.py etr     follow-ups E1 (restoration-time intervals at +48 h) and E2 (origins +24/+72/+96, models
                               trained at +48 h transferred) -> results/v1/info_ceiling/post_onset_etr.json
  python post_onset.py clim0   follow-up E3: regime climatology at the registered (pre-storm) origin -> post_onset_clim0.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from probe import BOOT_SEED, B, EVENT_PARAMS, EVENT_ROUNDS, EXP, FEAT, OUT, REGIMES, RES, ROOT, TRAJ_PARAMS, TRAJ_ROUNDS, folds, load_static
from score_dose import collect

sys.path.insert(0, str(EXP))
SHIFT = 48
H = 144 - SHIFT
NEURAL = {"host": "v1r48_host_s0", "hostF": "v1r48_hostf_s0", "RKF": "v1r48_rkf_s0", "Zhu": "v1r48_zhu_s0"}
SIZE_BINS = [(.01, .05), (.05, .10), (.10, .25), (.25, 1.01)]
RATIO_OF_MEANS = False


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


def empirical(y, m, w, y0, reg, H=H):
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


def boot_setup(reg, fam):
    keys = sorted(set(zip(reg, fam))); gid = {kk: j for j, kk in enumerate(keys)}; g = np.array([gid[kk] for kk in zip(reg, fam)])
    rng = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in REGIMES:
        js = np.array([gid[kk] for kk in keys if kk[0] == r]); counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    return keys, g, counts


def ratio_ci(a, b, sub, w, keys, g, counts, sqrt=False):
    """1 - sum w a / sum w b over sub (sqrt: RMSE scale), family-cluster bootstrap within regime."""
    def gs(v):
        o = np.zeros(len(keys)); np.add.at(o, g[sub], (w * v)[sub]); return o
    qa, qb = counts @ gs(a), counts @ gs(b); ok = qb > 0
    tr = (lambda x: np.sqrt(x)) if sqrt else (lambda x: x)
    d = 1 - tr(qa[ok] / qb[ok])
    return [float(1 - tr((w * a)[sub].sum() / (w * b)[sub].sum())), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def transfer(F0, label, arm, burden, d, n, mode="real", dyn=False):
    """Held-out rollout of a model trained at +48 h on the panel shifted by d (as transfer_roll.py); dyn: RKD burden path
    recomputed per fold at this origin from that fold's training units."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fs = screen.shift_origin(F0, d); Fb = screen.attach_burden(Fs, "v1D", d, mode) if burden else Fs
    P = np.full((n, 144), np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        Fe = Fb
        if dyn:
            Fe = dict(Fb); Fe["burden"] = screen.burden_path(Fb, "v1D", d, dev)
        e = G.Engine(Fe, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        if e.model.rest is not None:
            e.model.rest.open = True
        P[held] = G.export(e, Fe, held)["P"].astype(float)
    return P


def direct_etr(Tobs, y0, reg, w, Xd, sel):
    """EMPm (weighted median by size class x regime) and GBMd (LightGBM L1 on the restoration time), event folds."""
    import lightgbm as lgb
    n = len(y0); em, gb = np.full(n, np.nan), np.full(n, np.nan); ar = np.arange(n)
    for k, dev, outer in folds():
        tr_all = np.isin(ar, dev) & sel; te_all = np.isin(ar, outer) & sel
        for r in REGIMES:
            for lo, hi in SIZE_BINS:
                cell = (y0 >= lo) & (y0 < hi)
                tr = tr_all & cell & (reg == r); te = te_all & cell & (reg == r)
                if not te.any():
                    continue
                if tr.sum() < 5:
                    tr = tr_all & cell
                o = np.argsort(Tobs[tr]); c = np.cumsum(w[tr][o]) / w[tr].sum()
                em[te] = Tobs[tr][o][min(np.searchsorted(c, .5), tr.sum() - 1)]
        bst = lgb.train(dict(EVENT_PARAMS, objective="l1", num_threads=2, verbose=-1), lgb.Dataset(Xd[tr_all], Tobs[tr_all], weight=w[tr_all]), EVENT_ROUNDS)
        gb[te_all] = bst.predict(Xd[te_all])
    return em, gb


def etr_followup() -> None:
    import screen
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str)
    F0 = screen.load("v1D"); n = len(w); keys, g, counts = boot_setup(reg, fam)
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    out = {}
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for d, Hh in ((48, 96), (24, 48), (48, 48), (72, 48), (96, 48)):
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool))
        cnt = m[:, :Hh].sum(1); sel = (y0 >= .01) & (cnt > 0)
        yobs = np.where(m > 0, y, np.inf)
        P = {"hostF": transfer(F0, "v1r48_hostf_s0", "W+Cin", False, d, n), "RKF": transfer(F0, "v1r48_rkf_s0", "W+Cin+RK", True, d, n),
             "EMP": empirical(y, m, w, y0, reg, 144 - d)}
        if d == 48:
            ref = collect("v1r48_hostf_s0", n)[0]; hh = ~np.isnan(ref).any(1)
            out["transfer_check_max_abs_diff_at_48"] = float(np.nanmax(np.abs(P["hostF"][hh, :96] - ref[hh, :96])))
        rings = np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(np.float32))
        summ = []
        for L in (24, 48):
            seg = Wh[:, d:d + L]
            summ += [seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1), seg[:, :, wc.index("gust_excess_energy")].max(1),
                     seg[:, :, wc.index("precip")].sum(1), seg[:, :, wc.index("snowfall")].sum(1), seg[:, :, wc.index("t2m_c")].min(1)]
        Xd = np.column_stack([b_block(s, hist), rings, np.stack(summ, 1)]).astype(np.float32)
        res = {"origin": d, "hours": Hh, "units_out": int(sel.sum())}
        for frac, lab in ((.5, "half"), (.1, "ninety")):
            To = etr(yobs, y0, frac, Hh)
            Tp = {k_: etr(np.nan_to_num(v), y0, frac, Hh) for k_, v in P.items()}
            Tp["EMPm"], Tp["GBMd"] = direct_etr(To, y0, reg, w, Xd, sel)
            ae = {k_: np.abs(np.clip(v, 1, Hh + 1) - To) for k_, v in Tp.items()}
            ok = sel & np.all([~np.isnan(v) for v in ae.values()], 0)
            r_ = {"mae_h": {k_: float(np.average(v[ok], weights=w[ok])) for k_, v in ae.items()}, "obs_median_h": float(np.median(To[ok])),
                  "units": int(ok.sum())}
            for a_, b_ in (("RKF", "hostF"), ("hostF", "EMP"), ("RKF", "EMP"), ("hostF", "EMPm"), ("RKF", "EMPm"), ("hostF", "GBMd"), ("RKF", "GBMd"), ("GBMd", "EMPm")):
                r_[f"{a_}_vs_{b_}"] = ratio_ci(ae[a_], ae[b_], ok, w, keys, g, counts)
            big = ok & (y0 >= .10)
            r_["y0_ge_10pct"] = {"units": int(big.sum()), "mae_h": {k_: float(np.average(v[big], weights=w[big])) for k_, v in ae.items()},
                                 "RKF_vs_hostF": ratio_ci(ae["RKF"], ae["hostF"], big, w, keys, g, counts)}
            res[lab] = r_
            print(f"origin +{d} h, {Hh} h, {lab}: units {r_['units']} obs median {r_['obs_median_h']:.0f} h | MAE", {k_: round(v, 1) for k_, v in r_["mae_h"].items()},
                  "| RKF vs hostF", f(r_["RKF_vs_hostF"]), "| hostF vs EMPm", f(r_["hostF_vs_EMPm"]), "| hostF vs GBMd", f(r_["hostF_vs_GBMd"]),
                  "| RKF vs GBMd", f(r_["RKF_vs_GBMd"]), "| y0>=10%: RKF vs hostF", f(r_["y0_ge_10pct"]["RKF_vs_hostF"]), flush=True)
        out[f"{d}_{Hh}"] = res
    (RES / "post_onset_etr.json").write_text(json.dumps(out, indent=1) + "\n")


def clim0() -> None:
    s = load_static(); y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, fam, peak = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float)
    z = np.load(FEAT, allow_pickle=False); y0 = z["y0"].astype(float); n = len(y)
    keys, g, counts = boot_setup(reg, fam)
    C = empirical(y, m, w, y0, reg, 144)
    sse = lambda P: (m * (np.nan_to_num(P) - y) ** 2).sum(1)  # noqa: E731
    out = {}
    for lab in ("v1_host_s0", "v1_hostf_s0"):
        P = collect(lab, n)[0]; av = ~np.isnan(P).any(1) & (m.sum(1) > 0)
        out[lab] = {k_: ratio_ci(sse(C), sse(P), av & sv, w, keys, g, counts, sqrt=True)
                    for k_, sv in (("S", peak >= .10), ("all", np.ones(n, bool)), ("nonS", peak < .10))}
        print("CLIM vs", lab, {k_: f"{100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]" for k_, v in out[lab].items()}, flush=True)
    zero = np.zeros_like(y); av = m.sum(1) > 0
    out["CLIM_vs_zero"] = {k_: ratio_ci(sse(C), sse(zero), av & sv, w, keys, g, counts, sqrt=True) for k_, sv in (("S", peak >= .10), ("all", np.ones(n, bool)), ("nonS", peak < .10))}
    print("CLIM vs all-zero", {k_: f"{100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]" for k_, v in out["CLIM_vs_zero"].items()})
    (RES / "post_onset_clim0.json").write_text(json.dumps(out, indent=1) + "\n")


def n1(seed: str = "1") -> None:
    """N1 (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): hostF, RKF and burden-permuted RKF of one seed (1 =
    first replication, 2 = second) trained at +48 h, transferred to +24/+48/+72/+96 h, first 48 h; 90% restoration time of
    the units out at the origin, pooled over the four origins (rows of one county-event share its family cluster); N2
    table EMPb alongside."""
    import screen
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str)
    F0 = screen.load("v1D"); n = len(w); keys, g, counts = boot_setup(reg, fam)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    arms = {"hostF": (f"v1r48_hostf_s{seed}", "W+Cin", False, "real"), "RKF": (f"v1r48_rkf_s{seed}", "W+Cin+RK", True, "real"),
            "RKpF": (f"v1r48_rkpf_s{seed}", "W+Cin+RK", True, "perm")}
    rows = {lab: {k_: [] for k_ in ("ae", "sel", "big")} for lab in ("half", "ninety")}
    per = {}
    ar = np.arange(n)
    for d in (24, 48, 72, 96):
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        sel = (y0 >= .01) & (m[:, :48].sum(1) > 0); yobs = np.where(m > 0, y, np.inf)
        P = {k_: transfer(F0, lab_, arm_, bur_, d, n, mode_) for k_, (lab_, arm_, bur_, mode_) in arms.items()}
        b2 = np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float))           # 50-150 km ring before the origin
        bcls = np.digitize(b2, [.005, .05])
        per[d] = {}
        for frac, lab in ((.5, "half"), (.1, "ninety")):
            To = etr(yobs, y0, frac, 48)
            Tp = {k_: etr(np.nan_to_num(v), y0, frac, 48) for k_, v in P.items()}
            em, eb = np.full(n, np.nan), np.full(n, np.nan)
            for k, dev, outer in folds():
                trs, tes = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
                for lo, hi in SIZE_BINS:
                    cell = (y0 >= lo) & (y0 < hi)
                    for c in range(3):
                        tr, te = trs & cell & (bcls == c), tes & cell & (bcls == c)
                        if not te.any():
                            continue
                        if tr.sum() < 5:
                            tr = trs & cell
                        o = np.argsort(To[tr]); cw = np.cumsum(w[tr][o]) / w[tr].sum(); eb[te] = To[tr][o][min(np.searchsorted(cw, .5), tr.sum() - 1)]
                    for r in REGIMES:
                        tr, te = trs & cell & (reg == r), tes & cell & (reg == r)
                        if not te.any():
                            continue
                        if tr.sum() < 5:
                            tr = trs & cell
                        o = np.argsort(To[tr]); cw = np.cumsum(w[tr][o]) / w[tr].sum(); em[te] = To[tr][o][min(np.searchsorted(cw, .5), tr.sum() - 1)]
            Tp["EMPb"], Tp["EMPm"] = eb, em
            ae = {k_: np.abs(np.clip(v, 1, 49) - To) for k_, v in Tp.items()}
            ok = sel & np.all([~np.isnan(v) for v in ae.values()], 0)
            rows[lab]["ae"].append(ae); rows[lab]["sel"].append(ok); rows[lab]["big"].append(ok & (y0 >= .10))
            per[d][lab] = {"units": int(ok.sum()), "mae_h": {k_: float(np.average(v[ok], weights=w[ok])) for k_, v in ae.items()},
                           "RKF_vs_hostF": ratio_ci(ae["RKF"], ae["hostF"], ok, w, keys, g, counts),
                           "RKF_vs_RKpF": ratio_ci(ae["RKF"], ae["RKpF"], ok, w, keys, g, counts)}
    out = {"per_origin": per, "pooled": {}}
    W4, G4 = np.tile(w, 4), np.tile(g, 4)
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for lab in ("half", "ninety"):
        AE = {k_: np.concatenate([r_[k_] for r_ in rows[lab]["ae"]]) for k_ in rows[lab]["ae"][0]}
        SEL, BIG = np.concatenate(rows[lab]["sel"]), np.concatenate(rows[lab]["big"])
        res = {"rows": int(SEL.sum()), "mae_h": {k_: float(np.average(v[SEL], weights=W4[SEL])) for k_, v in AE.items()},
               "big_rows": int(BIG.sum()), "big_mae_h": {k_: float(np.average(v[BIG], weights=W4[BIG])) for k_, v in AE.items()}}
        for a_, b_ in (("RKF", "hostF"), ("RKF", "RKpF"), ("RKpF", "hostF"), ("RKF", "EMPb"), ("RKF", "EMPm"), ("EMPb", "EMPm"), ("hostF", "EMPm")):
            res[f"{a_}_vs_{b_}"] = ratio_ci(AE[a_], AE[b_], SEL, W4, keys, G4, counts)
            res[f"big_{a_}_vs_{b_}"] = ratio_ci(AE[a_], AE[b_], BIG, W4, keys, G4, counts)
        out["pooled"][lab] = res
        print(f"pooled {lab}: rows {res['rows']} MAE", {k_: round(v, 1) for k_, v in res["mae_h"].items()}, "| RKF vs hostF", f(res["RKF_vs_hostF"]),
              "| RKF vs RKpF", f(res["RKF_vs_RKpF"]), "| RKF vs EMPb", f(res["RKF_vs_EMPb"]), "| EMPb vs EMPm", f(res["EMPb_vs_EMPm"]), flush=True)
        print(f"   y0>=10%: rows {res['big_rows']} MAE", {k_: round(v, 1) for k_, v in res["big_mae_h"].items()}, "| RKF vs hostF", f(res["big_RKF_vs_hostF"]),
              "| RKF vs RKpF", f(res["big_RKF_vs_RKpF"]), "| RKF vs EMPb", f(res["big_RKF_vs_EMPb"]), flush=True)
    r9 = out["pooled"]["ninety"]
    out["verdict"] = "replicated" if r9["RKF_vs_hostF"][1] > 0 and r9["RKF_vs_RKpF"][1] > 0 else "not replicated"
    print(f"N1 verdict (seed {seed}):", out["verdict"])
    (RES / ("post_onset_n1.json" if seed == "1" else f"post_onset_n1_s{seed}.json")).write_text(json.dumps(out, indent=1) + "\n")


def n1_rmse48(seed: str = "1", out_path: str | None = None) -> dict:
    """N1 side result, not in the verdict: 96-h RMSE at the +48 h training origin for the seed's hostF, RKF and burden-
    permuted RKF (all units / units out at the origin / severe events, peak >= 10%), plus the seed's hostF and RKF against
    seed 0 and the design-weighted per-observation RMSE of each, to see whether a weak host seed recurs."""
    s = load_static(); F, Fs, hist = panel()
    y, m, w = Fs["y"].astype(float), Fs["m"].astype(float), s["w"].astype(float)
    reg, fam, peak, y0 = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float), Fs["y0"].astype(float)
    n = len(y); keys, g, counts = boot_setup(reg, fam)
    P = {k: collect(f"v1r48_{lab}_s{seed}", n)[0] for k, lab in (("hostF", "hostf"), ("RKF", "rkf"), ("RKpF", "rkpf"))}
    Q = {"hostF_s0": collect("v1r48_hostf_s0", n)[0], "RKF_s0": collect("v1r48_rkf_s0", n)[0]}
    ok = lambda D: np.all([~np.isnan(v[:, :H]).any(1) for v in D.values()], 0) & (m.sum(1) > 0)  # noqa: E731
    av, av5 = ok(P), ok({**P, **Q})
    sse = lambda X: (m[:, :H] * (np.nan_to_num(X[:, :H]) - y[:, :H]) ** 2).sum(1)  # noqa: E731
    subs = lambda a: (("all", a), ("out", a & (y0 >= .01)), ("S", a & (peak >= .10)))  # noqa: E731
    res = {"units": int(av.sum())}
    for a_, b_ in (("RKF", "hostF"), ("RKF", "RKpF"), ("RKpF", "hostF")):
        res[f"{a_}_vs_{b_}"] = {k: ratio_ci(sse(P[a_]), sse(P[b_]), sub, w, keys, g, counts, sqrt=True) for k, sub in subs(av)}
    A = {**P, **Q}
    res["vs_seed0"] = {"units": int(av5.sum())}
    for a_, b_ in (("hostF", "hostF_s0"), ("RKF", "RKF_s0"), ("RKF", "hostF_s0")):
        res["vs_seed0"][f"{a_}_vs_{b_}"] = {k: ratio_ci(sse(A[a_]), sse(A[b_]), sub, w, keys, g, counts, sqrt=True) for k, sub in subs(av5)}
    res["vs_seed0"]["rmse"] = {k: float(np.sqrt((w[av5] * sse(v)[av5]).sum() / (w[av5] * m[av5, :H].sum(1)).sum())) for k, v in A.items()}
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print(f"RMSE +48 seed {seed}: units", res["units"], {k: {kk: f(vv) for kk, vv in v.items()} for k, v in res.items() if "_vs_" in k})
    print("   vs seed 0:", {k: {kk: f(vv) for kk, vv in v.items()} for k, v in res["vs_seed0"].items() if "_vs_" in k}, "| RMSE",
          {k: round(v, 5) for k, v in res["vs_seed0"]["rmse"].items()}, flush=True)
    dst = out_path or (RES / ("post_onset_n1_rmse48.json" if seed == "1" else f"post_onset_n1_rmse48_s{seed}.json"))
    with open(dst, "w") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    return res


def rkuf() -> None:
    """RKuF (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md): the regional burden as an added damage hazard (the published
    excitation form, local saturation kept on restoration) vs on the restoration flow (RKF), seed 2, N1 protocol; hostF
    and burden-permuted RKF as BASE and NULL; +48 h 96-h RMSE alongside."""
    s = load_static(); F, Fs, hist = panel()
    y, m, w = Fs["y"].astype(float), Fs["m"].astype(float), s["w"].astype(float)
    reg, fam, peak, y0 = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float), Fs["y0"].astype(float)
    n = len(y); keys, g, counts = boot_setup(reg, fam)
    arms = {"hostF": ("v1r48_hostf_s2", "W+Cin", False, "real", False), "RKF": ("v1r48_rkf_s2", "W+Cin+RK", True, "real", False),
            "RKpF": ("v1r48_rkpf_s2", "W+Cin+RK", True, "perm", False), "RKuF": ("v1r48_rkuf_s2", "W+Cin+RKu", True, "real", False)}
    pairs = (("RKF", "RKuF"), ("RKuF", "hostF"), ("RKuF", "RKpF"), ("RKF", "hostF"), ("RKF", "RKpF"))
    res = {"pooled_first48": pooled_etr(arms, pairs, "RKuF", per_origin=True)}
    P48 = {k: collect(v[0], n)[0] for k, v in arms.items()}
    av = np.all([~np.isnan(v[:, :H]).any(1) for v in P48.values()], 0) & (m.sum(1) > 0)
    sse = lambda Q: (m[:, :H] * (np.nan_to_num(Q[:, :H]) - y[:, :H]) ** 2).sum(1)  # noqa: E731
    res["rmse48"] = {f"{a_}_vs_{b_}": {k: ratio_ci(sse(P48[a_]), sse(P48[b_]), sub, w, keys, g, counts, sqrt=True)
                                       for k, sub in (("all", av), ("out", av & (y0 >= .01)), ("S", av & (peak >= .10)))} for a_, b_ in pairs}
    q = res["pooled_first48"]["ninety"]["RKF_vs_RKuF"]
    res["verdict"] = ("regional term belongs on restoration" if q[1] > 0 else "placement not distinguishable" if q[2] >= 0
                      else "damage side better")
    res["kappa"] = {lab: [{kk: json.loads((ROOT / "runs" / "geo_weather_20260924" / lab / f"fold{f_:02d}" / "DONE.json").read_text()).get(kk)
                           for kk in ("rest_kappa_l", "rest_kappa_b")} for f_ in range(1, 6)] for lab in ("v1r48_rkuf_s2", "v1r48_rkf_s2")}
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for lab in ("half", "ninety"):
        q_ = res["pooled_first48"][lab]
        print(f"pooled {lab}: MAE", {k: round(v, 1) for k, v in q_["mae_h"].items()}, {k: f(v) for k, v in q_.items() if "_vs_" in k and not k.startswith("big_")})
        print("   y0>=10%: MAE", {k: round(v, 1) for k, v in q_["big_mae_h"].items()}, {k: f(v) for k, v in q_.items() if k.startswith("big_") and "_vs_" in k})
    for d, v in res["pooled_first48"]["per_origin"].items():
        print(f"+{d} ninety MAE", {k: round(x, 1) for k, x in v["ninety"]["mae_h"].items()}, "| RKF vs RKuF", f(v["ninety"]["RKF_vs_RKuF"]),
              "| RKuF vs hostF", f(v["ninety"]["RKuF_vs_hostF"]))
    print("RMSE +48", {k: {kk: f(vv) for kk, vv in v.items()} for k, v in res["rmse48"].items()})
    print("kappa", res["kappa"])
    print("verdict:", res["verdict"])
    (RES / "post_onset_rkuf.json").write_text(json.dumps(res, indent=1) + "\n")


def emp_tables(To, y0, sel, bcls, reg, w):
    """N2 tables as in n1: EMPb = design-weighted median observed restoration time of training-fold units in the same
    size bin x 50-150 km burden class (pooled over burden classes when a cell has <5), EMPm = size bin x regime."""
    n = len(To); ar = np.arange(n); eb, em = np.full(n, np.nan), np.full(n, np.nan)
    for k, dev, outer in folds():
        trs, tes = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
        for lo, hi in SIZE_BINS:
            cell = (y0 >= lo) & (y0 < hi)
            for c in range(3):
                tr, te = trs & cell & (bcls == c), tes & cell & (bcls == c)
                if not te.any():
                    continue
                if tr.sum() < 5:
                    tr = trs & cell
                o = np.argsort(To[tr]); cw = np.cumsum(w[tr][o]) / w[tr].sum(); eb[te] = To[tr][o][min(np.searchsorted(cw, .5), tr.sum() - 1)]
            for r in REGIMES:
                tr, te = trs & cell & (reg == r), tes & cell & (reg == r)
                if not te.any():
                    continue
                if tr.sum() < 5:
                    tr = trs & cell
                o = np.argsort(To[tr]); cw = np.cumsum(w[tr][o]) / w[tr].sum(); em[te] = To[tr][o][min(np.searchsorted(cw, .5), tr.sum() - 1)]
    return eb, em


def pooled_etr(arms: dict, pairs, tag: str, tables: bool = False, per_origin: bool = False) -> dict:
    """Restoration-time MAE of the units out at the origin, models trained at +48 h transferred to +24/+48/+72/+96 h,
    first 48 h, pooled over the four origins (as n1). arms: name -> (label, arm, burden, mode, dyn). tables: add the N2
    tables EMPb/EMPm; per_origin: also the MAE and the pairs at each origin."""
    import screen
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str)
    F0 = screen.load("v1D"); n = len(w); keys, g, counts = boot_setup(reg, fam)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    rows = {lab: {k_: [] for k_ in ("ae", "sel", "big")} for lab in ("half", "ninety")}
    per = {}
    for d in (24, 48, 72, 96):
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        sel = (y0 >= .01) & (m[:, :48].sum(1) > 0); yobs = np.where(m > 0, y, np.inf)
        P = {k_: transfer(F0, lab_, arm_, bur_, d, n, mode_, dyn_) for k_, (lab_, arm_, bur_, mode_, dyn_) in arms.items()}
        bcls = np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05])
        per[d] = {}
        for frac, lab in ((.5, "half"), (.1, "ninety")):
            To = etr(yobs, y0, frac, 48)
            Tp = {k_: np.clip(etr(np.nan_to_num(v), y0, frac, 48), 1, 49) for k_, v in P.items()}
            if tables:
                Tp["EMPb"], Tp["EMPm"] = emp_tables(To, y0, sel, bcls, reg, w)
            ae = {k_: np.abs(v - To) for k_, v in Tp.items()}
            ok = sel & np.all([~np.isnan(v[:, :48]).any(1) for v in P.values()], 0) & np.all([~np.isnan(v) for v in ae.values()], 0)
            rows[lab]["ae"].append(ae); rows[lab]["sel"].append(ok); rows[lab]["big"].append(ok & (y0 >= .10))
            if per_origin:
                per[d][lab] = {"units": int(ok.sum()), "mae_h": {k_: float(np.average(v[ok], weights=w[ok])) for k_, v in ae.items()},
                               **{f"{a_}_vs_{b_}": ratio_ci(ae[a_], ae[b_], ok, w, keys, g, counts) for a_, b_ in pairs}}
        print(f"[{tag}] origin +{d} h done", flush=True)
    W4, G4 = np.tile(w, 4), np.tile(g, 4); out = {"per_origin": per} if per_origin else {}
    for lab in ("half", "ninety"):
        AE = {k_: np.concatenate([r_[k_] for r_ in rows[lab]["ae"]]) for k_ in rows[lab]["ae"][0]}
        SEL, BIG = np.concatenate(rows[lab]["sel"]), np.concatenate(rows[lab]["big"])
        res = {"rows": int(SEL.sum()), "mae_h": {k_: float(np.average(v[SEL], weights=W4[SEL])) for k_, v in AE.items()},
               "big_rows": int(BIG.sum()), "big_mae_h": {k_: float(np.average(v[BIG], weights=W4[BIG])) for k_, v in AE.items()}}
        for a_, b_ in pairs:
            res[f"{a_}_vs_{b_}"] = ratio_ci(AE[a_], AE[b_], SEL, W4, keys, G4, counts)
            res[f"big_{a_}_vs_{b_}"] = ratio_ci(AE[a_], AE[b_], BIG, W4, keys, G4, counts)
        out[lab] = res
    return out


def rkd() -> None:
    """RKD (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md): time-varying regional burden vs fixed (RKF) and hostF, seed 0."""
    s = load_static(); F, Fs, hist = panel()
    y, m, y0, w = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float), s["w"].astype(float)
    reg, fam, peak = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float)
    n = len(y); keys, g, counts = boot_setup(reg, fam)
    import screen
    P = {"hostF": collect("v1r48_hostf_s0", n)[0], "RKF": collect("v1r48_rkf_s0", n)[0], "RKD": collect("v1r48_rkd_s0", n)[0], "Zhu": collect("v1r48_zhu_s0", n)[0]}
    av = np.all([~np.isnan(v[:, :H]).any(1) for v in P.values()], 0) & (m.sum(1) > 0)
    out_, S = y0 >= .01, peak >= .10
    sse = lambda Q: (m[:, :H] * (np.nan_to_num(Q[:, :H]) - y[:, :H]) ** 2).sum(1)  # noqa: E731
    res = {"units": int(av.sum()), "rmse": {}, "etr48": {}}
    for b_ in ("RKF", "hostF", "Zhu"):
        res["rmse"][f"RKD_vs_{b_}"] = {k: ratio_ci(sse(P["RKD"]), sse(P[b_]), sub, w, keys, g, counts, sqrt=True)
                                       for k, sub in (("all", av), ("out", av & out_), ("S", av & S))}
    yobs = np.where(m > 0, y, np.inf); sel = av & out_; big = sel & (y0 >= .10)
    for frac, lab in ((.5, "half"), (.1, "ninety")):
        To = etr(yobs, y0, frac); ae = {k: np.abs(etr(np.nan_to_num(v), y0, frac) - To) for k, v in P.items()}
        r_ = {"mae_h": {k: float(np.average(v[sel], weights=w[sel])) for k, v in ae.items()},
              "big_mae_h": {k: float(np.average(v[big], weights=w[big])) for k, v in ae.items()}}
        for b_ in ("RKF", "hostF", "Zhu"):
            r_[f"RKD_vs_{b_}"] = ratio_ci(ae["RKD"], ae[b_], sel, w, keys, g, counts)
            r_[f"big_RKD_vs_{b_}"] = ratio_ci(ae["RKD"], ae[b_], big, w, keys, g, counts)
        res["etr48"][lab] = r_
    arms = {"hostF": ("v1r48_hostf_s0", "W+Cin", False, "real", False), "RKF": ("v1r48_rkf_s0", "W+Cin+RK", True, "real", False),
            "RKD": ("v1r48_rkd_s0", "W+Cin+RK", True, "real", True)}
    res["pooled_first48"] = pooled_etr(arms, (("RKD", "RKF"), ("RKD", "hostF"), ("RKF", "hostF")), "RKD")
    p9 = res["pooled_first48"]["ninety"]["RKD_vs_RKF"]; rm = res["rmse"]["RKD_vs_RKF"]["all"]
    res["verdict"] = "candidate (seed-1 replication next)" if p9[0] >= .10 and p9[1] > 0 and rm[0] >= -.01 else "dynamic burden not better than fixed"
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print("RMSE", {k: {kk: f(vv) for kk, vv in v.items()} for k, v in res["rmse"].items()})
    for lab in ("half", "ninety"):
        r_ = res["etr48"][lab]; q_ = res["pooled_first48"][lab]
        print(f"+48 {lab}: MAE", {k: round(v, 1) for k, v in r_["mae_h"].items()}, {k: f(v) for k, v in r_.items() if "_vs_" in k})
        print(f"pooled {lab}: MAE", {k: round(v, 1) for k, v in q_["mae_h"].items()}, {k: f(v) for k, v in q_.items() if "_vs_" in k})
    print("verdict:", res["verdict"])
    (RES / "post_onset_rkd.json").write_text(json.dumps(res, indent=1) + "\n")


def cc(label: str = "v1r48_rkf_s0", dyn: bool = False) -> None:
    """CC (notes/DECISION_LAYER_SCOPE_20261210_ZH.md): customer-outage-hours the restoration kernel attributes to regional
    congestion at origin +48 h: fitted vs all ring kappas zero vs halved, held-out folds, kappa_L unchanged."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    s = load_static(); F, Fs, hist = panel()
    y, m, y0, w = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float), s["w"].astype(float)
    reg, fam = s["regime"].astype(str), s["family"].astype(str); n = len(y); keys, g, counts = boot_setup(reg, fam)
    cust = F["cust"].astype(float)
    Fb = screen.attach_burden(Fs, "v1D", SHIFT, "real")
    P = {k: np.full((n, 144), np.nan) for k in ("fit", "zero", "half")}
    fold_of = np.zeros(n, int); kap = []
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        Fe = Fb
        if dyn:
            Fe = dict(Fb); Fe["burden"] = screen.burden_path(Fb, "v1D", SHIFT, dev)
        e = G.Engine(Fe, dev[:64], None, 0, "W+Cin+RK"); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        rk = e.model.rest; rk.open = True; th = rk.theta_b.detach().clone()
        kap.append((rk.B_SCALE * th).tolist())
        for name, f_ in (("fit", 1.0), ("zero", 0.0), ("half", 0.5)):
            with torch.no_grad():
                rk.theta_b.copy_(th * f_)
            P[name][held] = G.export(e, Fe, held)["P"].astype(float)
        with torch.no_grad():
            rk.theta_b.copy_(th)
        fold_of[held] = k
    av = ~np.isnan(P["fit"][:, :H]).any(1) & (m.sum(1) > 0)
    coh = {k: cust * np.nan_to_num(v[:, :H]).sum(1) for k, v in P.items()}
    (OUT / "evidence_cache").mkdir(exist_ok=True)    # per-unit outage customer-hours for the maps (CC-M, added 12-15)
    np.savez_compressed(OUT / "evidence_cache" / f"cc_{label}.npz", av=av, fold=fold_of, **{f"coh_{k}": v for k, v in coh.items()})
    mm = m[:, :H]
    fit_obs = float((w * cust * (mm * np.nan_to_num(P["fit"][:, :H])).sum(1))[av].sum() / (w * cust * (mm * y[:, :H]).sum(1))[av].sum())
    out_ = y0 >= .01
    strata = {"all": av, "out": av & out_, "y0_ge_10": av & (y0 >= .10), **{r: av & (reg == r) for r in REGIMES}}
    res = {"label": label, "dyn": dyn, "units": int(av.sum()), "kappa_rings_by_fold": kap, "fitted_over_observed_coh": fit_obs,
           "sanity_pass": bool(.75 <= fit_obs <= 1.25), "share": {}, "fold_range": {}, "etr_shift_h": {}}
    for sk, sv in strata.items():
        if sv.sum() < 10:
            continue
        res["share"][sk] = {"zero": ratio_ci(coh["zero"], coh["fit"], sv, w, keys, g, counts), "half": ratio_ci(coh["half"], coh["fit"], sv, w, keys, g, counts),
                            "coh_fit_weighted": float((w * coh["fit"])[sv].sum())}
    for sc in ("zero", "half"):
        fr = [float(1 - (w * coh[sc])[av & (fold_of == k)].sum() / (w * coh["fit"])[av & (fold_of == k)].sum()) for k in range(1, 6)]
        res["fold_range"][sc] = fr
    sel = av & out_
    for frac, lab in ((.5, "half"), (.1, "ninety")):
        T = {k: etr(np.nan_to_num(v), y0, frac) for k, v in P.items()}
        res["etr_shift_h"][lab] = {sc: float(np.average((T[sc] - T["fit"])[sel], weights=w[sel])) for sc in ("zero", "half")}
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print(f"{label}: units {res['units']}, fitted/observed COH {fit_obs:.3f} (sanity {'pass' if res['sanity_pass'] else 'FAIL'}) | ring kappas by fold", [[round(x, 1) for x in r] for r in kap])
    for sk, v in res["share"].items():
        print(f"   {sk:14s} share removed if no congestion {f(v['zero'])} | halved {f(v['half'])}")
    print("   fold range (zero)", [round(100 * x, 1) for x in res["fold_range"]["zero"]], "| (half)", [round(100 * x, 1) for x in res["fold_range"]["half"]])
    print("   restoration-time shift of out units (h):", res["etr_shift_h"])
    (RES / f"post_onset_cc_{label}.json").write_text(json.dumps(res, indent=1) + "\n")


def ro() -> None:
    """RO (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): RKF trained with each county-event at a random origin
    of +24/+48/+72/+96 h vs RKF trained at +48 h only, hostF and the N2 tables, N1 protocol; +48 h 96-h RMSE alongside."""
    import screen
    s = load_static(); F, Fs, hist = panel()
    y, m, w = Fs["y"].astype(float), Fs["m"].astype(float), s["w"].astype(float)
    reg, fam, peak, y0 = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float), Fs["y0"].astype(float)
    n = len(y); keys, g, counts = boot_setup(reg, fam)
    arms = {"hostF": ("v1r48_hostf_s0", "W+Cin", False, "real", False), "RKF": ("v1r48_rkf_s0", "W+Cin+RK", True, "real", False),
            "RO": ("v1ro_rkf_s0", "W+Cin+RK", True, "real", False)}
    pairs = (("RO", "RKF"), ("RO", "EMPb"), ("RKF", "EMPb"), ("RO", "hostF"), ("EMPb", "EMPm"))
    res = {"pooled_first48": pooled_etr(arms, pairs, "RO", tables=True, per_origin=True)}
    F0 = screen.load("v1D")
    P48 = {"RO": transfer(F0, *arms["RO"][:3], 48, n), "RKF": collect("v1r48_rkf_s0", n)[0], "hostF": collect("v1r48_hostf_s0", n)[0]}
    av = np.all([~np.isnan(v[:, :H]).any(1) for v in P48.values()], 0) & (m.sum(1) > 0)
    sse = lambda Q: (m[:, :H] * (np.nan_to_num(Q[:, :H]) - y[:, :H]) ** 2).sum(1)  # noqa: E731
    res["rmse48"] = {f"RO_vs_{b_}": {k: ratio_ci(sse(P48["RO"]), sse(P48[b_]), sub, w, keys, g, counts, sqrt=True)
                                     for k, sub in (("all", av), ("out", av & (y0 >= .01)), ("S", av & (peak >= .10)))} for b_ in ("RKF", "hostF")}
    q = res["pooled_first48"]["ninety"]
    res["verdict"] = ("gap was the training design (run hostF-RO and RKpF-RO next)" if q["RO_vs_RKF"][1] > 0 and q["RO_vs_EMPb"][2] >= 0
                      else "the burden table stays the better restoration-time tool" if q["RO_vs_EMPb"][2] < 0 else "mixed")
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for lab in ("half", "ninety"):
        q_ = res["pooled_first48"][lab]
        print(f"pooled {lab}: MAE", {k: round(v, 1) for k, v in q_["mae_h"].items()}, {k: f(v) for k, v in q_.items() if "_vs_" in k and not k.startswith("big_")})
        print(f"   y0>=10%: MAE", {k: round(v, 1) for k, v in q_["big_mae_h"].items()}, {k: f(v) for k, v in q_.items() if k.startswith("big_") and "_vs_" in k})
    for d, v in res["pooled_first48"]["per_origin"].items():
        print(f"+{d} ninety MAE", {k: round(x, 1) for k, x in v["ninety"]["mae_h"].items()}, "| RO vs RKF", f(v["ninety"]["RO_vs_RKF"]), "| RO vs EMPb", f(v["ninety"]["RO_vs_EMPb"]))
    print("RMSE +48", {k: {kk: f(vv) for kk, vv in v.items()} for k, v in res["rmse48"].items()})
    print("verdict:", res["verdict"])
    (RES / "post_onset_ro.json").write_text(json.dumps(res, indent=1) + "\n")


def rko() -> None:
    """RKO (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): RKF's held-out rates and kappas with the ring burden
    fixed at the origin (implementation check) or the observed burden of each previous hour (oracle)."""
    import screen
    from geo_evidence import fold_of_unit
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str)
    F0 = screen.load("v1D"); n = len(w); keys, g, counts = boot_setup(reg, fam); fold = fold_of_unit(n)
    Fs = screen.shift_origin(F0, SHIFT); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
    P0, U, R, _, _ = collect("v1r48_rkf_s0", n)
    kap = {k: json.loads((ROOT / "runs" / "geo_weather_20260924" / "v1r48_rkf_s0" / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)}
    KL = np.array([kap[f]["rest_kappa_l"] for f in fold]); KB = np.array([kap[f]["rest_kappa_b"] for f in fold])
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    rings = np.nan_to_num(zb["rings"].astype(float))

    def path(kb):                                      # kb [n, H]
        p_, out = y0.copy(), np.zeros((n, 144))
        for t in range(H):
            p_ = np.clip(p_ + U[:, t] * (1 - p_) - R[:, t] * p_ / ((1 + KL * R[:, t] * p_) * (1 + kb[:, t])), 0, 1); out[:, t] = p_
        return out
    kb_fix = np.repeat(np.einsum("nk,nk->n", rings[:, c0 + SHIFT - 1, :], KB)[:, None], H, 1)
    kb_orc = np.einsum("ntk,nk->nt", rings[:, c0 + SHIFT - 1:c0 + SHIFT - 1 + H, :], KB)
    # RKE: forecastable burden path = burden at the origin x empirical decay curve (regime x origin-burden class), event folds
    b0 = rings[:, c0 + SHIFT - 1, :]; fut = rings[:, c0 + SHIFT - 1:c0 + SHIFT - 1 + H, :]
    D = np.zeros_like(fut); ar = np.arange(n)
    for k_, dev, outer in folds():
        for j in range(3):
            cls = np.digitize(b0[:, j], [.005, .05])
            for r_ in REGIMES:
                for c in range(3):
                    te = np.isin(ar, outer) & (reg == r_) & (cls == c) & (b0[:, j] > 0)
                    if not te.any():
                        continue
                    tr = np.isin(ar, dev) & (reg == r_) & (cls == c) & (b0[:, j] > 0)
                    if tr.sum() < 5:
                        tr = np.isin(ar, dev) & (cls == c) & (b0[:, j] > 0)
                    if RATIO_OF_MEANS:          # RKE2: ratio of weighted means
                        D[te, :, j] = (w[tr, None] * fut[tr, :, j]).sum(0) / (w[tr] * b0[tr, j]).sum()
                    else:                       # RKE (registered first): mean of ratios
                        D[te, :, j] = (w[tr, None] * fut[tr, :, j] / b0[tr, j][:, None]).sum(0) / w[tr].sum()
    kb_emp = np.einsum("ntk,nk->nt", b0[:, None, :] * D, KB)
    Pf, Po, Pe = path(kb_fix), path(kb_orc), path(kb_emp)
    hh = ~np.isnan(P0[:, :H]).any(1)
    res = {"check_max_abs_diff_fixed_vs_saved": float(np.abs(Pf[hh, :H] - P0[hh, :H]).max())}
    sel = (y0 >= .01) & (m[:, :H].sum(1) > 0) & hh; yobs = np.where(m > 0, y, np.inf)
    sse = lambda P: (m[:, :H] * (P[:, :H] - y[:, :H]) ** 2).sum(1)  # noqa: E731
    allu = hh & (m[:, :H].sum(1) > 0)
    res["rmse_oracle_vs_fixed"] = {"all": ratio_ci(sse(Po), sse(Pf), allu, w, keys, g, counts, sqrt=True), "out": ratio_ci(sse(Po), sse(Pf), sel, w, keys, g, counts, sqrt=True)}
    res["rmse_emp_vs_fixed"] = {"all": ratio_ci(sse(Pe), sse(Pf), allu, w, keys, g, counts, sqrt=True), "out": ratio_ci(sse(Pe), sse(Pf), sel, w, keys, g, counts, sqrt=True)}
    for frac, lab in ((.5, "half"), (.1, "ninety")):
        To = etr(yobs, y0, frac, H); ef, eo, ee = (np.abs(etr(P_, y0, frac, H) - To) for P_ in (Pf, Po, Pe))
        res[lab] = {"mae_fixed_h": float(np.average(ef[sel], weights=w[sel])), "mae_oracle_h": float(np.average(eo[sel], weights=w[sel])),
                    "mae_emp_h": float(np.average(ee[sel], weights=w[sel])),
                    "oracle_vs_fixed": ratio_ci(eo, ef, sel, w, keys, g, counts),
                    "big_oracle_vs_fixed": ratio_ci(eo, ef, sel & (y0 >= .10), w, keys, g, counts),
                    "emp_vs_fixed": ratio_ci(ee, ef, sel, w, keys, g, counts),
                    "big_emp_vs_fixed": ratio_ci(ee, ef, sel & (y0 >= .10), w, keys, g, counts)}
    res["burden_path_r2"] = {f"ring{j}": float(1 - np.average(((b0[:, None, j] * D[:, :, j] - fut[:, :, j]) ** 2)[sel], axis=0, weights=w[sel]).sum()
                                              / np.average(((b0[:, None, j] - fut[:, :, j]) ** 2)[sel], axis=0, weights=w[sel]).sum()) for j in range(3)}
    res["verdict"] = "design an evolving-backlog component" if res["ninety"]["oracle_vs_fixed"][0] >= .10 and res["ninety"]["oracle_vs_fixed"][1] > 0 else "fixed burden suffices"
    res["verdict_rke"] = "register the end-to-end backlog component" if res["ninety"]["emp_vs_fixed"][1] > 0 else "backlog evolution not forecastable yet"
    print(json.dumps(res, indent=1))
    (RES / ("post_onset_rke2.json" if RATIO_OF_MEANS else "post_onset_rko.json")).write_text(json.dumps(res, indent=1) + "\n")


def zhu48() -> None:
    """Registered comparisons of the 2109 model at origin +48 h (notes/ZHU_BASELINE_SCOPE_20261209_ZH.md): hostF, RKF and
    the shifted host vs Zhu, and Zhu vs persistence; 96-h design-weighted RMSE, family-cluster bootstrap within regime."""
    import torch
    s = load_static(); F, Fs, hist = panel()
    y, m, y0, w = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float), s["w"].astype(float)
    reg, fam, peak = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float)
    n = len(y); cnt = m.sum(1); keys, g, counts = boot_setup(reg, fam)
    arms = {"PER": np.where(np.arange(144)[None, :] < H, y0[:, None], 0.0)}
    for a_, lab in NEURAL.items():
        arms[a_] = collect(lab, n)[0]
    assert not np.isnan(arms["Zhu"][:, :H]).all(), "Zhu +48 h has no held-out predictions yet"

    def sse(P, hours=H):
        mm = m * (np.arange(144) < hours)[None, :]
        return (mm * (np.nan_to_num(P) - y) ** 2).sum(1)
    out_ = y0 >= .01; S = peak >= .10
    av = np.all([~np.isnan(P[:, :H]).any(1) for P in arms.values()], 0) & (cnt > 0)
    strata = {"all": av, "out": av & out_, "not_out": av & ~out_, "S": av & S, **{r: av & (reg == r) for r in REGIMES}}
    res = {"units": int(av.sum()), "comparisons": {}}
    for a_, b_ in (("hostF", "Zhu"), ("RKF", "Zhu"), ("host", "Zhu"), ("Zhu", "PER")):
        row = {sk: ratio_ci(sse(arms[a_]), sse(arms[b_]), sv, w, keys, g, counts, sqrt=True) for sk, sv in strata.items() if sv.sum() >= 10}
        row["first48_all"] = ratio_ci(sse(arms[a_], 48), sse(arms[b_], 48), av, w, keys, g, counts, sqrt=True)
        res["comparisons"][f"{a_}_vs_{b_}"] = row
    obs_pk = np.where(m > 0, y, 0)[:, :H].max(1)
    res["false_peaks"] = {k: int(((np.nan_to_num(P[:, :H]).max(1) >= .10) & (obs_pk < .10) & av).sum()) for k, P in arms.items()}
    al, be = [], []
    for k in range(1, 6):
        ck = ROOT / "runs" / "geo_weather_20260924" / NEURAL["Zhu"] / f"fold{k:02d}" / "DONE.json"
        if ck.exists():
            dj = json.loads(ck.read_text()); al.append(dj.get("alpha0")); be.append(dj.get("beta_median"))
    res["zhu_alpha0_by_fold"], res["zhu_beta_median_by_fold"] = al, be
    f = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for k, row in res["comparisons"].items():
        print(k, {sk: f(v) for sk, v in row.items()})
    print("false peaks", res["false_peaks"], "| Zhu alpha0", al, "beta median", be)
    (RES / "post_onset_zhu48.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "rke2":
        RATIO_OF_MEANS = True
    if sys.argv[1] == "n1" and len(sys.argv) > 2:
        n1(sys.argv[2]); n1_rmse48(sys.argv[2])
        sys.exit(0)
    if sys.argv[1] == "n1rmse":
        n1_rmse48(sys.argv[2], *sys.argv[3:4])
        sys.exit(0)
    if sys.argv[1] == "cc":
        cc(*sys.argv[2:3], *([True] if sys.argv[3:4] == ["dyn"] else []))
        sys.exit(0)
    {"fit": fit, "score": score, "etr": etr_followup, "clim0": clim0, "n1": n1, "rko": rko, "rke2": rko, "zhu48": zhu48, "rkd": rkd, "ro": ro, "rkuf": rkuf}[sys.argv[1]]()
