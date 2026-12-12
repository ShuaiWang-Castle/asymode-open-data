"""Component evidence standard (notes/COMPONENT_EVIDENCE_STANDARD_20261211_ZH.md): checks C1-C4 on trained models,
public panel D. N1 protocol: models trained at +48 h transferred to +24/+48/+72/+96 h, units out (>= 1%) at the origin,
first 48 h, 90% restoration time (49 = not reached), pooled over the four origins, family-cluster bootstrap within regime.

  c1  same information without the kernel's structure: BinF (burden as plain recovery inputs) vs RKF vs hostF, seed 0 (or 2)
  c2  the information in three hosts (table, LightGBM, ODE), each with / without / permuted burden
  c3  dose-response: RKF's gain by 50-150 km burden class; ring weights scaled by c at inference (seeds 1, 2)
  c4  consistency: RKF vs RKpF by regime; leave-one-family-out and without the two most influential families

  c3c ring term on vs off at inference (c = 1 vs 0) by burden class (registered after C3a)
  c4b C4 on seeds 1-3 and on the absolute error averaged over seeds 1-3; seed 3's E2 (registered after C4)
  wsens main comparisons design-weighted and unweighted (descriptive)
  uq   conformal intervals for the 90% restoration time: coverage and width (decision layer)
  tropdiag  not-reached (49 h) predictions and MAE by regime and seed (post hoc, descriptive)
  stab seed 3's RKF per-regime MAE within 1.5 h of the seeds 0-2 mean (prediction registered before seed 3 finished)
  seeddesc  every arm and seed side by side, seed-mean E2, per-fold gains vs learned strengths, seed 3 by burden class (post hoc)
  rel  training randomness on new seeds 4-6: within-fold across-seed variance, F tests vs RKF (registered before training)
  med  MED: the same hosts trained for the conditional median trajectory (L1), seed 0, vs the tables and the MSE models
  medfull  MED follow-up on new seeds 1-2: E2, E3b (BinFM), E4 (ring on/off), E6, vs the table, intervals, seed spread

usage: python evidence.py c1 [seed]|c2|c3|c3c|c4|c4b|wsens [e2 seeds]|uq|tropdiag|stab|seeddesc|rel|med [seed]|medfull
"""
from __future__ import annotations

import json
import sys

import numpy as np

from post_onset import SIZE_BINS, b_block, boot_setup, collect, direct_etr, emp_tables, etr, transfer
from probe import BOOT_SEED, B, EVENT_PARAMS, EVENT_ROUNDS, OUT, REGIMES, RES, ROOT, folds, load_static

ORIGINS = (24, 48, 72, 96)
RUNS = ROOT / "runs" / "geo_weather_20260924"
CACHE = OUT / "evidence_cache"
PERM_SEED = 20261002              # the RKpF null's permutation over county-events (screen.attach_burden)
BCUTS = [.005, .05]               # 50-150 km burden classes (as EMPb)
ODE = {"hostF": ("v1r48_hostf_s{}", "W+Cin", False, "real"), "RKF": ("v1r48_rkf_s{}", "W+Cin+RK", True, "real"),
       "RKpF": ("v1r48_rkpf_s{}", "W+Cin+RK", True, "perm"),
       "hostM": ("v1r48_hostm_s{}", "W+Cin", False, "real"), "RKM": ("v1r48_rkm_s{}", "W+Cin+RK", True, "real"),
       "RKpM": ("v1r48_rkpm_s{}", "W+Cin+RK", True, "perm"),      # MED: trained with the L1 loss (screen.py --loss l1)
       "hostMO": ("v1r48_hostmo_s{}", "W+Cin", False, "real"), "RKMO": ("v1r48_rkmo_s{}", "W+Cin+RK", True, "real")}  # MO: + stacked origins
MSE_ARMS = ("hostF", "RKF", "RKpF")
SCALES = (0.0, 0.5, 2.0)


def setup():
    import screen
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str)
    F0 = screen.load("v1D"); n = len(w); keys, g, counts = boot_setup(reg, fam)
    org = []
    for d in ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        sel = (y0 >= .01) & (m[:, :48].sum(1) > 0)
        org.append(dict(d=d, y0=y0, sel=sel, To=etr(np.where(m > 0, y, np.inf), y0, .1, 48)))
    return dict(s=s, w=w, reg=reg, fam=fam, F0=F0, n=n, keys=keys, g=g, counts=counts, org=org,
                W4=np.tile(w, 4), G4=np.tile(g, 4), R4=np.tile(reg, 4), F4=np.tile(fam, 4), O4=np.repeat(np.arange(4), n))


def rollout(F0, label, arm, d, n, binput=None, c=1.0):
    """Held-out rollout at origin d of a model trained at +48 h (as post_onset.transfer, real burden for RK arms).
    binput: the burden as plain recovery inputs (BinF, as screen.py --burden-input); c: ring weights x c at inference."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.shift_origin(F0, d)
    if "RK" in arm:
        Fe = screen.attach_burden(Fe, "v1D", d, "real")
    if binput:
        Fb = screen.attach_burden(Fe, "v1D", d, binput)
        extra = np.log1p(100.0 * Fb["burden"])[:, None, :].repeat(Fe["xr"].shape[1], 1).astype(np.float32)
        Fe = dict(Fe); Fe["xr"] = np.concatenate([Fe["xr"], extra], -1); Fe["xr_extra"] = extra.shape[-1]
    P = np.full((n, 144), np.nan)
    for k, dev, held in folds():
        ck = torch.load(RUNS / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        if e.model.rest is not None:
            e.model.rest.open = True
            with torch.no_grad():
                e.model.rest.theta_b.mul_(c)
        P[held] = G.export(e, Fe, held)["P"].astype(float)
    return P


def t90_of(P, y0):
    T = np.clip(etr(np.nan_to_num(P), y0, .1, 48), 1, 49)
    T[np.isnan(P[:, :48]).any(1)] = np.nan
    return T


def t90(ctx, tag, j, make):
    """Predicted 90% restoration time at origin ORIGINS[j], cached as <tag>_d<origin>.npy."""
    f = CACHE / f"{tag}_d{ORIGINS[j]}.npy"
    if f.exists():
        return np.load(f)
    T = t90_of(make(ORIGINS[j]), ctx["org"][j]["y0"])
    CACHE.mkdir(exist_ok=True); np.save(f, T)
    return T


def ode(ctx, name, seed, c=1.0):
    """Pooled (4n) predicted restoration time of hostF / RKF / RKpF at a seed; c != 1: RKF with scaled ring weights."""
    lab, arm, bur, mode = ODE[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    if c == 1.0:
        mk = lambda d: transfer(F0, lab, arm, bur, d, n, mode)  # noqa: E731
        tag = lab
    else:
        mk = lambda d: rollout(F0, lab, arm, d, n, c=c)  # noqa: E731
        tag = f"{lab}_c{c:g}"
    out = []
    for j in range(4):
        out.append(t90(ctx, tag, j, mk)); print(f"  {tag} origin +{ORIGINS[j]} h", flush=True)
    return np.concatenate(out)


def pooled_obs(ctx):
    return np.concatenate([o["To"] for o in ctx["org"]]), np.concatenate([o["sel"] for o in ctx["org"]])


def draws(a, b, sub, ctx, counts=None):
    """Per-draw gain 1 - sum w a / sum w b over sub (pooled rows), family-cluster bootstrap within regime."""
    K = len(ctx["keys"]); oa, ob = np.zeros(K), np.zeros(K); W, G = ctx["W4"], ctx["G4"]
    np.add.at(oa, G[sub], (W * a)[sub]); np.add.at(ob, G[sub], (W * b)[sub])
    cm = ctx["counts"] if counts is None else counts
    qa, qb = cm @ oa, cm @ ob
    return np.where(qb > 0, 1 - qa / np.where(qb > 0, qb, 1.0), np.nan)


def point(a, b, sub, W):
    return float(1 - (W * a)[sub].sum() / (W * b)[sub].sum())


def ci(a, b, sub, ctx, counts=None):
    dd = draws(a, b, sub, ctx, counts)
    return [point(a, b, sub, ctx["W4"]), float(np.nanquantile(dd, .025)), float(np.nanquantile(dd, .975))]


def mae(ae, sub, W):
    return float(np.average(ae[sub], weights=W[sub]))


fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731


def report(res, name):
    (RES / f"evidence_{name}.json").write_text(json.dumps(res, indent=1) + "\n")


def c1(seed: str = "0") -> None:
    ctx = setup(); F0, n = ctx["F0"], ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]
    lab = f"v1r48_binf_s{seed}"; j48 = ORIGINS.index(48); hl, rl = f"v1r48_hostf_s{seed}", f"v1r48_rkf_s{seed}"
    P48 = rollout(F0, lab, "W+Cin", 48, n, binput="real")       # code check: equals the training-time held-out export
    ref = collect(lab, n)[0]; hh = ~np.isnan(ref[:, :96]).any(1)
    chk = float(np.nanmax(np.abs(P48[hh, :96] - ref[hh, :96])))
    f48 = CACHE / f"{lab}_d48.npy"
    if not f48.exists():
        CACHE.mkdir(exist_ok=True); np.save(f48, t90_of(P48, ctx["org"][j48]["y0"]))
    T = {"hostF": np.concatenate([t90(ctx, hl, j, lambda d: transfer(F0, hl, "W+Cin", False, d, n)) for j in range(4)]),
         "RKF": np.concatenate([t90(ctx, rl, j, lambda d: transfer(F0, rl, "W+Cin+RK", True, d, n)) for j in range(4)]),
         "BinF": np.concatenate([t90(ctx, lab, j, lambda d: rollout(F0, lab, "W+Cin", d, n, binput="real")) for j in range(4)])}
    T = {f"{k}_s{seed}": v for k, v in T.items()}
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    pairs = [(f"RKF_s{seed}", f"BinF_s{seed}"), (f"BinF_s{seed}", f"hostF_s{seed}"), (f"RKF_s{seed}", f"hostF_s{seed}")]
    res = {"check_binf_max_abs_diff_at_48": chk, "rows": int(ok.sum()), "mae_h": {k: mae(v, ok, W) for k, v in AE.items()},
           "pooled": {f"{a}_vs_{b}": ci(AE[a], AE[b], ok, ctx) for a, b in pairs},
           "per_origin": {ORIGINS[j]: {f"{a}_vs_{b}": ci(AE[a], AE[b], ok & (ctx["O4"] == j), ctx) for a, b in pairs} for j in range(4)}}
    lo, hi = res["pooled"][f"RKF_s{seed}_vs_BinF_s{seed}"][1:]
    res["verdict"] = ("kernel form adds accuracy" if lo > 0 else "accuracy comes from the information; kernel value = interpretation"
                      if hi >= 0 else "kernel form worse")
    print(f"BinF check (max |diff| at +48 h, first 96 h): {chk:.2e}; rows {res['rows']}")
    print("MAE h:", {k: round(v, 2) for k, v in res["mae_h"].items()})
    for k, v in res["pooled"].items():
        print(f"  {k}: {fmt(v)}")
    print("verdict:", res["verdict"]); report(res, "c1" if seed == "0" else f"c1_s{seed}")


def tables(To, y0, sel, cls, w, ncls=3):
    """Design-weighted median observed restoration time of training-fold units in the same size bin (x class, ncls classes),
    falling back to the size bin when a cell has <5 (as post_onset.emp_tables)."""
    n = len(To); ar = np.arange(n); out = np.full(n, np.nan)
    for k, dev, outer in folds():
        trs, tes = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
        for lo, hi in SIZE_BINS:
            cell = (y0 >= lo) & (y0 < hi)
            for c in ((None,) if cls is None else range(ncls)):
                inc = np.ones(n, bool) if c is None else (cls == c)
                tr, te = trs & cell & inc, tes & cell & inc
                if not te.any():
                    continue
                if tr.sum() < 5:
                    tr = trs & cell
                o = np.argsort(To[tr]); cw = np.cumsum(w[tr][o]) / w[tr].sum(); out[te] = To[tr][o][min(np.searchsorted(cw, .5), tr.sum() - 1)]
    return out


def gbm(X, To, w, sel):
    import lightgbm as lgb
    n = len(To); ar = np.arange(n); out = np.full(n, np.nan)
    for k, dev, outer in folds():
        tr, te = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
        bst = lgb.train(dict(EVENT_PARAMS, objective="l1", num_threads=2, verbose=-1), lgb.Dataset(X[tr], To[tr], weight=w[tr]), EVENT_ROUNDS)
        out[te] = np.clip(bst.predict(X[te]), 1, 49)
    return out


def c2() -> None:
    import screen
    ctx = setup(); s, w, F0, n = ctx["s"], ctx["w"], ctx["F0"], ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    perm = np.random.default_rng(PERM_SEED).permutation(n)
    T = {k: [] for k in ("EMP0", "EMPb", "EMPpb", "GBM0", "GBMb", "GBMpb")}; checks = {}
    for j, o in enumerate(ctx["org"]):
        d, y0, sel, Toj = o["d"], o["y0"], o["sel"], o["To"]
        R = np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float)); Rp = R[perm]
        bc, bcp = np.digitize(R[:, 1], BCUTS), np.digitize(Rp[:, 1], BCUTS)
        T["EMP0"].append(tables(Toj, y0, sel, None, w)); T["EMPb"].append(tables(Toj, y0, sel, bc, w)); T["EMPpb"].append(tables(Toj, y0, sel, bcp, w))
        eb, _ = emp_tables(Toj, y0, sel, bc, ctx["reg"], w)
        checks[f"EMPb_vs_emp_tables_max_abs_diff_{d}"] = float(np.nanmax(np.abs(T["EMPb"][-1] - eb)))
        hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool))
        summ = []
        for L in (24, 48):
            seg = Wh[:, d:d + L]
            summ += [seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1), seg[:, :, wc.index("gust_excess_energy")].max(1),
                     seg[:, :, wc.index("precip")].sum(1), seg[:, :, wc.index("snowfall")].sum(1), seg[:, :, wc.index("t2m_c")].min(1)]
        Bn, Sm = b_block(s, hist), np.stack(summ, 1)
        for k, X in (("GBM0", [Bn, Sm]), ("GBMb", [Bn, R, Sm]), ("GBMpb", [Bn, Rp, Sm])):
            T[k].append(gbm(np.column_stack(X).astype(np.float32), Toj, w, sel))
        _, gbd = direct_etr(Toj, y0, ctx["reg"], w, np.column_stack([Bn, R, Sm]).astype(np.float32), sel)
        checks[f"GBMb_vs_GBMd_max_abs_diff_{d}"] = float(np.nanmax(np.abs(T["GBMb"][-1] - np.clip(gbd, 1, 49))))
        print(f"  tables and LightGBM at origin +{d} h", flush=True)
    T = {k: np.concatenate(v) for k, v in T.items()}
    for sd in ("1", "2"):
        for nm in MSE_ARMS:
            T[f"{nm}_s{sd}"] = ode(ctx, nm, sd)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    hosts = {"table": ("EMPb", "EMP0", "EMPpb"), "lightgbm": ("GBMb", "GBM0", "GBMpb"),
             "ode_s1": ("RKF_s1", "hostF_s1", "RKpF_s1"), "ode_s2": ("RKF_s2", "hostF_s2", "RKpF_s2")}
    res = {"checks": checks, "rows": int(ok.sum()), "mae_h": {k: mae(v, ok, W) for k, v in AE.items()}, "hosts": {}}
    for h, (wb, wo, wp) in hosts.items():
        r = {"with_vs_without": ci(AE[wb], AE[wo], ok, ctx), "with_vs_permuted": ci(AE[wb], AE[wp], ok, ctx)}
        r["information_effective"] = bool(r["with_vs_without"][1] > 0 and r["with_vs_permuted"][1] > 0); res["hosts"][h] = r
    res["all_hosts"] = all(v["information_effective"] for v in res["hosts"].values())
    print("checks:", {k: round(v, 6) for k, v in checks.items()}); print("rows", res["rows"])
    print("MAE h:", {k: round(v, 2) for k, v in res["mae_h"].items()})
    for h, r in res["hosts"].items():
        print(f"  {h}: with vs without {fmt(r['with_vs_without'])}; with vs permuted {fmt(r['with_vs_permuted'])}; effective {r['information_effective']}")
    print("information effective in every host:", res["all_hosts"]); report(res, "c2")


def c3() -> None:
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), BCUTS) for d in ORIGINS])
    res = {"classes": ["<0.5%", "0.5-5%", ">=5%"], "dose": {}, "scale": {}}
    for sd in ("1", "2"):
        T = {nm: ode(ctx, nm, sd) for nm in MSE_ARMS}
        for c in SCALES:
            T[f"RKF_c{c:g}"] = ode(ctx, "RKF", sd, c)
        ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
        r = {"units_by_class": [int((ok & (BC == c)).sum()) for c in range(3)]}
        for b_ in ("hostF", "RKpF"):
            r[f"RKF_vs_{b_}"] = [ci(AE["RKF"], AE[b_], ok & (BC == c), ctx) for c in range(3)]
            dh = draws(AE["RKF"], AE[b_], ok & (BC == 2), ctx) - draws(AE["RKF"], AE[b_], ok & (BC == 0), ctx)
            r[f"RKF_vs_{b_}_high_minus_low"] = [r[f"RKF_vs_{b_}"][2][0] - r[f"RKF_vs_{b_}"][0][0], float(np.nanquantile(dh, .025)), float(np.nanquantile(dh, .975))]
        res["dose"][f"s{sd}"] = r
        sc = {"mae_h": {f"c{c:g}": mae(AE[f"RKF_c{c:g}"], ok, W) for c in SCALES} | {"c1": mae(AE["RKF"], ok, W)},
              "vs_c1": {f"c{c:g}": ci(AE[f"RKF_c{c:g}"], AE["RKF"], ok, ctx) for c in SCALES}}
        res["scale"][f"s{sd}"] = sc
        print(f"seed {sd}: units by class {r['units_by_class']}")
        for b_ in ("hostF", "RKpF"):
            print(f"  RKF vs {b_} by class: " + "; ".join(fmt(v) for v in r[f"RKF_vs_{b_}"]) + f"; high - low {fmt(r[f'RKF_vs_{b_}_high_minus_low'])}")
        print("  scale MAE h:", {k: round(v, 2) for k, v in sorted(sc["mae_h"].items())}, "| vs c=1:", {k: fmt(v) for k, v in sc["vs_c1"].items()})
    res["dose_pass"] = all(res["dose"][f"s{sd}"]["RKF_vs_RKpF_high_minus_low"][1] > 0 for sd in ("1", "2"))
    print("C3a pass (high - low vs RKpF > 0 on both seeds):", res["dose_pass"]); report(res, "c3")


def c3c() -> None:
    """C3c (registered 12-11 after C3a): the ring term switched on vs off at inference in the same trained RKF
    (c = 1 vs c = 0), by 50-150 km burden class, seeds 1 and 2. Pass: high-class gain CI > 0 on both seeds."""
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), BCUTS) for d in ORIGINS])
    res = {"classes": ["<0.5%", "0.5-5%", ">=5%"], "by_seed": {}}
    for sd in ("1", "2"):
        T1, T0 = ode(ctx, "RKF", sd), ode(ctx, "RKF", sd, 0.0)
        ok = SEL & ~np.isnan(T1) & ~np.isnan(T0); a, b = np.abs(T1 - To), np.abs(T0 - To)
        r = {"units_by_class": [int((ok & (BC == c)).sum()) for c in range(3)],
             "mae_on_h": [mae(a, ok & (BC == c), W) for c in range(3)], "mae_off_h": [mae(b, ok & (BC == c), W) for c in range(3)],
             "on_vs_off": [ci(a, b, ok & (BC == c), ctx) for c in range(3)],
             "mean_shift_h": [float(np.average((T1 - T0)[ok & (BC == c)], weights=W[ok & (BC == c)])) for c in range(3)]}
        res["by_seed"][f"s{sd}"] = r
        print(f"seed {sd}: ring term on vs off by class: " + "; ".join(fmt(v) for v in r["on_vs_off"])
              + " | MAE off/on h: " + "; ".join(f"{x:.1f}/{y:.1f}" for x, y in zip(r["mae_off_h"], r["mae_on_h"]))
              + " | mean shift h: " + ", ".join(f"{x:+.1f}" for x in r["mean_shift_h"]))
    res["pass"] = all(res["by_seed"][f"s{sd}"]["on_vs_off"][2][1] > 0 for sd in ("1", "2"))
    print("C3c pass (high-class gain CI > 0 on both seeds):", res["pass"]); report(res, "c3c")


def consistency(a, b, ok, ctx):
    """C4 core: gain of a over b by regime, leave-one-family-out range, and without the two most influential families
    (resampling only the remaining families)."""
    W, keys = ctx["W4"], ctx["keys"]
    by_regime = {r: {"rows": int((ok & (ctx["R4"] == r)).sum()), "RKF_vs_RKpF": ci(a, b, ok & (ctx["R4"] == r), ctx)}
                 for r in REGIMES if (ok & (ctx["R4"] == r)).any()}
    full = point(a, b, ok, W); fams = sorted(set(ctx["F4"][ok]))
    lofo = {f: point(a, b, ok & (ctx["F4"] != f), W) for f in fams}
    infl = sorted(fams, key=lambda f: lofo[f])[:2]            # removal lowers the gain most
    rng = np.random.default_rng(BOOT_SEED); cm = np.zeros((B, len(keys)))
    for r in REGIMES:
        js = np.array([jj for jj, kk in enumerate(keys) if kk[0] == r and kk[1] not in infl])
        if len(js):
            cm[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    sub = ok & ~np.isin(ctx["F4"], infl)
    return {"by_regime": by_regime,
            "leave_one_family": {"full": full, "min": min(lofo.values()), "max": max(lofo.values()), "families": len(fams)},
            "without_top2": {"families_removed": infl, "rows_removed": int((ok & ~sub).sum()), "RKF_vs_RKpF": ci(a, b, sub, ctx, cm)}}


def show(tag, out):
    lo, wt = out["leave_one_family"], out["without_top2"]
    print(f"{tag}: by regime " + "; ".join(f"{r} ({v['rows']}) {fmt(v['RKF_vs_RKpF'])}" for r, v in out["by_regime"].items()))
    print(f"  leave one family out: full {100 * lo['full']:+.1f}%, range {100 * lo['min']:+.1f}…{100 * lo['max']:+.1f}% over {lo['families']} families")
    print(f"  without the two most influential families ({wt['rows_removed']} rows): {fmt(wt['RKF_vs_RKpF'])}")


def c4() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx)
    res = {"by_regime": {}, "leave_one_family": {}, "without_top2": {}}
    for sd in ("1", "2"):
        T = {nm: ode(ctx, nm, sd) for nm in ("RKF", "RKpF")}
        ok = SEL & ~np.isnan(T["RKF"]) & ~np.isnan(T["RKpF"])
        out = consistency(np.abs(T["RKF"] - To), np.abs(T["RKpF"] - To), ok, ctx)
        for k, v in out.items():
            res[k][f"s{sd}"] = v
        show(f"seed {sd}", out)
    res["pass"] = all(res["without_top2"][f"s{sd}"]["RKF_vs_RKpF"][1] > 0 for sd in ("1", "2"))
    print("C4 pass (without top two families, lower bound > 0 on both seeds):", res["pass"]); report(res, "c4")


def c4b() -> None:
    """E6 follow-up registered before training seed 3: C4 on each of seeds 1-3 and on the per-unit absolute error
    averaged over seeds 1-3 (training randomness averaged out); seed 3's E2."""
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; seeds = ("1", "2", "3")
    AE = {(nm, sd): np.abs(ode(ctx, nm, sd) - To) for sd in seeds for nm in ("hostF", "RKF", "RKpF")}
    ok = SEL & np.all([~np.isnan(v) for v in AE.values()], 0)
    s3 = {nm: AE[(nm, "3")] for nm in ("hostF", "RKF", "RKpF")}
    res = {"rows": int(ok.sum()),
           "e2_s3": {"mae_h": {nm: mae(v, ok, W) for nm, v in s3.items()},
                     "RKF_vs_hostF": ci(s3["RKF"], s3["hostF"], ok, ctx), "RKF_vs_RKpF": ci(s3["RKF"], s3["RKpF"], ok, ctx)}}
    e2 = res["e2_s3"]
    print(f"rows {res['rows']}; seed 3 E2: MAE", {k: round(v, 2) for k, v in e2["mae_h"].items()},
          "| RKF vs hostF", fmt(e2["RKF_vs_hostF"]), "| RKF vs RKpF", fmt(e2["RKF_vs_RKpF"]))
    mean = lambda nm: np.mean([AE[(nm, sd)] for sd in seeds], 0)  # noqa: E731
    arms = [(f"s{sd}", AE[("RKF", sd)], AE[("RKpF", sd)]) for sd in seeds] + [("mean_s123", mean("RKF"), mean("RKpF"))]
    ctx_u = dict(ctx, W4=np.ones_like(W)); fams = sorted(set(ctx["F4"][ok]))
    for tag, a, b in arms:
        res[tag] = consistency(a, b, ok, ctx); show(tag, res[tag])
        # descriptive only (added before seed 3 finished; verdict unchanged): weight concentration and family-level sign
        rm = ok & np.isin(ctx["F4"], res[tag]["without_top2"]["families_removed"])
        res[tag]["without_top2"]["weight_share_removed"] = float(W[rm].sum() / W[ok].sum())
        res[tag]["unweighted"] = consistency(a, b, ok, ctx_u)
        better = [f for f in fams if (W * a)[ok & (ctx["F4"] == f)].sum() < (W * b)[ok & (ctx["F4"] == f)].sum()]
        res[tag]["families_rkf_better"] = {"n": len(better), "of": len(fams)}
        uw = res[tag]["unweighted"]["without_top2"]
        print(f"  [descriptive] removed families carry {100 * res[tag]['without_top2']['weight_share_removed']:.1f}% of the weight; "
              f"unweighted full {100 * res[tag]['unweighted']['leave_one_family']['full']:+.1f}%, without top two {fmt(uw['RKF_vs_RKpF'])}; "
              f"RKF better in {len(better)} of {len(fams)} families")
    lb = {tag: res[tag]["without_top2"]["RKF_vs_RKpF"][1] for tag, _, _ in arms}
    res["seeds_passing_without_top2"] = [sd for sd in seeds if lb[f"s{sd}"] > 0]
    res["verdict"] = ("E6 holds in expectation: the gain does not rest on a few storms; training noise can leave one seed insignificant"
                      if lb["s3"] > 0 and lb["mean_s123"] > 0 else
                      "E6 fails: the gain is concentrated in a few storm families (limitation)")
    print("seeds passing without the top two families:", res["seeds_passing_without_top2"], "| verdict:", res["verdict"])
    report(res, "c4b")


def wsens(*seeds_e2) -> None:
    """Descriptive (registered before running): the main comparisons design-weighted (as registered) and unweighted
    (every county-event-origin row equal); E2 seeds default 1 2, C1 seeds 0 2."""
    ctx = setup(); To, SEL = pooled_obs(ctx); F0, n = ctx["F0"], ctx["n"]; ctx_u = dict(ctx, W4=np.ones_like(ctx["W4"]))
    seeds_e2 = seeds_e2 or ("1", "2"); T = {}
    for sd in seeds_e2:
        for nm in ("hostF", "RKF", "RKpF"):
            T[f"{nm}_s{sd}"] = ode(ctx, nm, sd)
    for sd in ("0", "2"):
        lab = f"v1r48_binf_s{sd}"
        T[f"BinF_s{sd}"] = np.concatenate([t90(ctx, lab, j, lambda d: rollout(F0, lab, "W+Cin", d, n, binput="real")) for j in range(4)])
        for nm in ("hostF", "RKF"):
            if f"{nm}_s{sd}" not in T:
                T[f"{nm}_s{sd}"] = ode(ctx, nm, sd)
    pairs = [(f"RKF_s{sd}", f"{b}_s{sd}") for sd in seeds_e2 for b in ("hostF", "RKpF")] + \
            [(a.format(sd), b.format(sd)) for sd in ("0", "2") for a, b in (("RKF_s{}", "BinF_s{}"), ("BinF_s{}", "hostF_s{}"))]
    res = {"rows": {}, "weighted": {}, "unweighted": {}}
    for a, b in pairs:
        ok = SEL & ~np.isnan(T[a]) & ~np.isnan(T[b]); ea, eb = np.abs(T[a] - To), np.abs(T[b] - To); k = f"{a}_vs_{b}"
        res["rows"][k] = int(ok.sum()); res["weighted"][k] = ci(ea, eb, ok, ctx); res["unweighted"][k] = ci(ea, eb, ok, ctx_u)
        print(f"  {k:24s} weighted {fmt(res['weighted'][k])} | unweighted {fmt(res['unweighted'][k])}")
    res["same_reading"] = {k: bool((res["weighted"][k][1] > 0) == (res["unweighted"][k][1] > 0)
                                   and (res["weighted"][k][2] < 0) == (res["unweighted"][k][2] < 0)) for k in res["weighted"]}
    print("same reading weighted vs unweighted:", res["same_reading"])
    # post hoc (added after the registered run): seed 0 RKF vs hostF, and unweighted points by regime for every pair
    ph = pairs + [("RKF_s0", "hostF_s0")]; res["post_hoc"] = {"RKF_s0_vs_hostF_s0": {}, "by_regime_unweighted": {}}
    a0, b0 = np.abs(T["RKF_s0"] - To), np.abs(T["hostF_s0"] - To); ok0 = SEL & ~np.isnan(T["RKF_s0"]) & ~np.isnan(T["hostF_s0"])
    res["post_hoc"]["RKF_s0_vs_hostF_s0"] = {"weighted": ci(a0, b0, ok0, ctx), "unweighted": ci(a0, b0, ok0, ctx_u)}
    res["post_hoc"]["unweighted_mae_h"] = {k: float(np.abs(v - To)[SEL & ~np.isnan(v)].mean()) for k, v in T.items()}
    for a, b in ph:
        ea, eb = np.abs(T[a] - To), np.abs(T[b] - To); ok = SEL & ~np.isnan(T[a]) & ~np.isnan(T[b])
        res["post_hoc"]["by_regime_unweighted"][f"{a}_vs_{b}"] = {r: {"rows": int((ok & (ctx["R4"] == r)).sum()),
                                                                     "gain": point(ea, eb, ok & (ctx["R4"] == r), ctx_u["W4"])} for r in REGIMES}
    print("post hoc: RKF_s0 vs hostF_s0", {k: fmt(v) for k, v in res["post_hoc"]["RKF_s0_vs_hostF_s0"].items()})
    for k, v in res["post_hoc"]["by_regime_unweighted"].items():
        print(f"  {k:24s}", " ".join(f"{r[:5]} ({d['rows']}) {100 * d['gain']:+.0f}%" for r, d in v.items()))
    report(res, "wsens")


def conformal(T, To, ok, fold4, sb, alpha):
    """Cross-conformal by event fold, Mondrian by origin-stock size bin: rows of fold k get T +- q, q = the
    ceil((m+1)(1-alpha))-th smallest absolute residual of the m rows of the other folds in the same size bin (all bins
    pooled when m < 30); clipped to [1, 49]."""
    r = np.abs(T - To); lo, hi = np.full(len(T), np.nan), np.full(len(T), np.nan)
    for k in np.unique(fold4):
        for b in np.unique(sb):
            te = ok & (fold4 == k) & (sb == b)
            if not te.any():
                continue
            cal = ok & (fold4 != k) & (sb == b)
            if cal.sum() < 30:
                cal = ok & (fold4 != k)
            m = int(cal.sum()); j = int(np.ceil((m + 1) * (1 - alpha)))
            q = np.inf if j > m else float(np.sort(r[cal])[j - 1])
            lo[te], hi[te] = np.clip(T[te] - q, 1, 49), np.clip(T[te] + q, 1, 49)
    return lo, hi


def uq() -> None:
    """UQ (registered before running): conformal intervals for the 90% restoration time (ETR); coverage and width."""
    from geo_evidence import fold_of_unit
    ctx = setup(); To, SEL = pooled_obs(ctx); W, n, w = ctx["W4"], ctx["n"], ctx["w"]; ctx_u = dict(ctx, W4=np.ones_like(W))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    T = {"EMP0": [], "EMPb": []}
    for o in ctx["org"]:
        bc = np.digitize(np.nan_to_num(zb["rings"][:, c0 + o["d"] - 1, 1].astype(float)), BCUTS)
        T["EMP0"].append(tables(o["To"], o["y0"], o["sel"], None, w)); T["EMPb"].append(tables(o["To"], o["y0"], o["sel"], bc, w))
    T = {k: np.concatenate(v) for k, v in T.items()}
    for sd in ("1", "2"):
        for nm in ("hostF", "RKF", "RKpF"):
            T[f"{nm}_s{sd}"] = ode(ctx, nm, sd)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0)
    fold4 = np.tile(fold_of_unit(n), 4); y04 = np.concatenate([o["y0"] for o in ctx["org"]])
    sb = np.digitize(y04, [b[1] for b in SIZE_BINS[:-1]])
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), BCUTS) for d in ORIGINS])
    res = {"rows": int(ok.sum()), "by_alpha": {}}
    for alpha in (.2, .1):
        out = {"coverage": {}, "coverage_weighted": {}, "width_h": {}, "width_h_weighted": {}, "coverage_by_regime": {}, "coverage_by_burden_class": {},
               "width_reduction": {}, "width_reduction_unweighted": {}}; WD = {}
        for k, v in T.items():
            lo, hi = conformal(v, To, ok, fold4, sb, alpha); cov = ((To >= lo) & (To <= hi)).astype(float); WD[k] = hi - lo
            out["coverage"][k] = float(cov[ok].mean()); out["coverage_weighted"][k] = float(np.average(cov[ok], weights=W[ok]))
            out["width_h"][k] = float(WD[k][ok].mean()); out["width_h_weighted"][k] = float(np.average(WD[k][ok], weights=W[ok]))
            out["coverage_by_regime"][k] = {r: float(cov[ok & (ctx["R4"] == r)].mean()) for r in REGIMES}
            out["coverage_by_burden_class"][k] = {c: float(cov[ok & (BC == c)].mean()) for c in range(3)}
        for sd in ("1", "2"):
            for b in ("hostF", "RKpF", "EMPb", "EMP0"):
                a_, b_ = f"RKF_s{sd}", (f"{b}_s{sd}" if b in ("hostF", "RKpF") else b)
                out["width_reduction"][f"{a_}_vs_{b_}"] = ci(WD[a_], WD[b_], ok, ctx)
                out["width_reduction_unweighted"][f"{a_}_vs_{b_}"] = ci(WD[a_], WD[b_], ok, ctx_u)
        nom = 1 - alpha
        out["calibrated_unweighted"] = {k: bool(abs(v - nom) <= .05) for k, v in out["coverage"].items()}
        out["sharper_than_host_both_seeds"] = all(out["width_reduction"][f"RKF_s{sd}_vs_hostF_s{sd}"][1] > 0 for sd in ("1", "2"))
        out["sharper_than_null_both_seeds"] = all(out["width_reduction"][f"RKF_s{sd}_vs_RKpF_s{sd}"][1] > 0 for sd in ("1", "2"))
        res["by_alpha"][f"{alpha:g}"] = out
        print(f"alpha {alpha:g} (nominal {100 * nom:.0f}%): coverage unweighted / weighted, width h unweighted / weighted")
        for k in T:
            print(f"  {k:9s} {100 * out['coverage'][k]:5.1f}% / {100 * out['coverage_weighted'][k]:5.1f}%   {out['width_h'][k]:5.1f} / {out['width_h_weighted'][k]:5.1f} h   "
                  + " ".join(f"{r[:4]} {100 * c:.0f}%" for r, c in out["coverage_by_regime"][k].items()))
        for k, v in out["width_reduction"].items():
            print(f"  width reduction {k:20s} weighted {fmt(v)} | unweighted {fmt(out['width_reduction_unweighted'][k])}")
        print("  calibrated (unweighted, +-5 points):", out["calibrated_unweighted"])
        print("  sharper than host on both seeds:", out["sharper_than_host_both_seeds"], "| than permuted null:", out["sharper_than_null_both_seeds"])
    report(res, "uq")


def tropdiag() -> None:
    """Post hoc (descriptive, after wsens): per regime and seed, the share of rows each model predicts as not reached
    within 48 h (49), agreement with the observed reached/not split, and MAE on observed-not-reached vs reached rows."""
    ctx = setup(); To, SEL = pooled_obs(ctx)
    T = {f"{nm}_s{sd}": ode(ctx, nm, sd) for sd in ("0", "1", "2") for nm in (("hostF", "RKF") if sd == "0" else ("hostF", "RKF", "RKpF"))}
    res = {}
    for r in REGIMES:
        k = SEL & (ctx["R4"] == r); o49 = To[k] >= 49
        res[r] = {"rows": int(k.sum()), "observed_not_reached": float(o49.mean()), "models": {}}
        for nm, v in T.items():
            e = np.abs(v[k] - To[k])
            res[r]["models"][nm] = {"predicts_not_reached": float((v[k] >= 49).mean()), "agree_reached": float(((v[k] >= 49) == o49).mean()),
                                    "mae_h": float(e.mean()), "mae_obs_not_reached_h": float(e[o49].mean()) if o49.any() else None,
                                    "mae_obs_reached_h": float(e[~o49].mean())}
        print(f"{r}: rows {res[r]['rows']}, observed not reached {100 * res[r]['observed_not_reached']:.0f}%")
        for nm, d in res[r]["models"].items():
            print(f"   {nm:9s} predicts not reached {100 * d['predicts_not_reached']:3.0f}% | agree {100 * d['agree_reached']:3.0f}% | MAE {d['mae_h']:5.1f} h")
    report(res, "tropdiag")


STAB_RKF = {"tropical": 11.94, "winter": 12.74, "synoptic_wind": 16.33, "convective": 10.65, "heavy_rain": 19.54}
STAB_HOST = {"tropical": 14.71, "winter": 17.50, "synoptic_wind": 18.92, "convective": 13.41, "heavy_rain": 18.66}
# registered 2026-12-11 before seed 3 finished: seeds 0-2 mean unweighted T90 MAE by regime (h), from evidence_tropdiag.json


def stab() -> None:
    """Prediction registered before seed 3 finished: seed 3's RKF unweighted T90 MAE lies within +-1.5 h of the seeds 0-2
    mean in every regime (the host's deviation is reported, no prediction)."""
    ctx = setup(); To, SEL = pooled_obs(ctx)
    T = {nm: ode(ctx, nm, "3") for nm in ("hostF", "RKF", "RKpF")}
    res = {"registered_rkf_means_h": STAB_RKF, "host_means_h": STAB_HOST, "seed3_mae_h": {}, "rkf_deviation_h": {}, "host_deviation_h": {}}
    for r in REGIMES:
        k = SEL & (ctx["R4"] == r) & np.all([~np.isnan(v) for v in T.values()], 0)
        res["seed3_mae_h"][r] = {nm: float(np.abs(v[k] - To[k]).mean()) for nm, v in T.items()}
        res["rkf_deviation_h"][r] = res["seed3_mae_h"][r]["RKF"] - STAB_RKF[r]; res["host_deviation_h"][r] = res["seed3_mae_h"][r]["hostF"] - STAB_HOST[r]
        print(f"  {r:14s} seed 3 MAE RKF {res['seed3_mae_h'][r]['RKF']:5.2f} (dev {res['rkf_deviation_h'][r]:+.2f}) | "
              f"hostF {res['seed3_mae_h'][r]['hostF']:5.2f} (dev {res['host_deviation_h'][r]:+.2f}) | RKpF {res['seed3_mae_h'][r]['RKpF']:5.2f}")
    res["rkf_within_1p5h"] = {r: bool(abs(v) <= 1.5) for r, v in res["rkf_deviation_h"].items()}
    res["verdict"] = ("the kernel's seed stability replicates on a new seed" if all(res["rkf_within_1p5h"].values())
                      else "seed stability not confirmed")
    print("RKF within 1.5 h in every regime:", res["rkf_within_1p5h"], "| verdict:", res["verdict"]); report(res, "stab")


def binf(ctx, seed):
    """Pooled (4n) predicted restoration time of BinF (burden as three plain recovery inputs) at a seed."""
    lab, F0, n = f"v1r48_binf_s{seed}", ctx["F0"], ctx["n"]
    return np.concatenate([t90(ctx, lab, j, lambda d: rollout(F0, lab, "W+Cin", d, n, binput="real")) for j in range(4)])


def fold_seed_mae(AE, arm, seeds, ok, fold4, Wt):
    """MAE of each (fold, seed) model on its fold's held-out rows: array [5 folds, len(seeds)]."""
    return np.array([[np.average(AE[f"{arm}_s{sd}"][ok & (fold4 == k)], weights=Wt[ok & (fold4 == k)]) for sd in seeds]
                     for k in range(1, 6)])


def churn(T, arm, seeds, ok, Wt):
    """Mean per-row |T_s - T_s'| over all seed pairs (h): how much the prediction moves when only the seed changes."""
    pr = [(s, t) for i, s in enumerate(seeds) for t in seeds[i + 1:]]
    return float(np.mean([np.average(np.abs(T[f"{arm}_s{s}"] - T[f"{arm}_s{t}"])[ok], weights=Wt[ok]) for s, t in pr]))


def seeddesc() -> None:
    """Post hoc (descriptive, added after the registered seed-3 checks c4b / stab / wsens): pooled T90 MAE of every arm
    and seed on common rows (weighted and unweighted); the seed-mean E2 (absolute error averaged over seeds 1-3); the
    same arm compared between seeds; per-fold gains next to the learned kernel strengths; on seed 3 the gain by
    50-150 km burden class (as C3), the ring term switched off at inference (as C3c) and the share predicted not reached;
    the within-fold across-seed SD of the MAE (training randomness only) and the prediction churn of every arm."""
    from geo_evidence import fold_of_unit
    ctx = setup(); To, SEL = pooled_obs(ctx); W, n = ctx["W4"], ctx["n"]; ctx_u = dict(ctx, W4=np.ones_like(W))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), BCUTS) for d in ORIGINS])
    fold4 = np.tile(fold_of_unit(n), 4)
    T = {f"{nm}_s{sd}": ode(ctx, nm, sd) for sd in "0123" for nm in (("hostF", "RKF") if sd == "0" else ODE)}
    T["RKF_s3_c0"] = ode(ctx, "RKF", "3", 0.0)
    T["BinF_s0"], T["BinF_s2"] = binf(ctx, "0"), binf(ctx, "2")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    res = {"rows": int(ok.sum()), "mae_weighted_h": {k: mae(v, ok, W) for k, v in AE.items()},
           "mae_unweighted_h": {k: float(v[ok].mean()) for k, v in AE.items()}}
    M = {nm: np.mean([AE[f"{nm}_s{sd}"] for sd in "123"], 0) for nm in MSE_ARMS}
    res["seed_mean_e2"] = {f"RKF_vs_{b}": {"weighted": ci(M["RKF"], M[b], ok, ctx), "unweighted": ci(M["RKF"], M[b], ok, ctx_u)}
                           for b in ("hostF", "RKpF")}
    res["between_seeds"] = {nm: {f"s{a}_vs_s{b}": ci(AE[f"{nm}_s{a}"], AE[f"{nm}_s{b}"], ok, ctx) for a, b in (("3", "1"), ("3", "2"), ("2", "1"))}
                            for nm in MSE_ARMS}
    pf = {}
    for sd in "0123":
        for k in range(1, 6):
            sub = ok & (fold4 == k); row = {"rows": int(sub.sum()), "RKF_vs_hostF": point(AE[f"RKF_s{sd}"], AE[f"hostF_s{sd}"], sub, W)}
            if sd != "0":
                row["RKF_vs_RKpF"] = point(AE[f"RKF_s{sd}"], AE[f"RKpF_s{sd}"], sub, W)
            for nm, lab in (("RKF", "rkf"), ("RKpF", "rkpf")):
                f = RUNS / f"v1r48_{lab}_s{sd}" / f"fold{k:02d}" / "DONE.json"
                if f.exists():
                    dj = json.loads(f.read_text()); row[f"{nm}_kappa_l"] = dj["rest_kappa_l"]; row[f"{nm}_kappa_b"] = dj["rest_kappa_b"]
            pf[f"s{sd}_f{k}"] = row
    res["per_fold"] = pf
    ks = [k for k in pf if "RKF_vs_RKpF" in pf[k]]
    res["corr_kappa_b_ring2_vs_gain"] = {
        "vs_hostF_20_fits": float(np.corrcoef([pf[k]["RKF_kappa_b"][1] for k in pf], [pf[k]["RKF_vs_hostF"] for k in pf])[0, 1]),
        "vs_RKpF_15_fits": float(np.corrcoef([pf[k]["RKF_kappa_b"][1] for k in ks], [pf[k]["RKF_vs_RKpF"] for k in ks])[0, 1])}
    s3 = {"units_by_class": [int((ok & (BC == c)).sum()) for c in range(3)]}
    for b in ("hostF", "RKpF"):
        s3[f"RKF_vs_{b}"] = [ci(AE["RKF_s3"], AE[f"{b}_s3"], ok & (BC == c), ctx) for c in range(3)]
    s3["ring_on_vs_off"] = [ci(AE["RKF_s3"], AE["RKF_s3_c0"], ok & (BC == c), ctx) for c in range(3)]
    s3["predicts_not_reached"] = {r: {"observed": float((To[ok & (ctx["R4"] == r)] >= 49).mean())} |
                                  {nm: float((T[f"{nm}_s3"][ok & (ctx["R4"] == r)] >= 49).mean()) for nm in MSE_ARMS} for r in REGIMES}
    res["seed3"] = s3
    print("rows", res["rows"]); print("MAE weighted h:", {k: round(v, 2) for k, v in res["mae_weighted_h"].items()})
    print("MAE unweighted h:", {k: round(v, 2) for k, v in res["mae_unweighted_h"].items()})
    for k, v in res["seed_mean_e2"].items():
        print(f"seed-mean (1-3) {k}: weighted {fmt(v['weighted'])} | unweighted {fmt(v['unweighted'])}")
    for nm, v in res["between_seeds"].items():
        print(f"{nm} between seeds:", {k: fmt(x) for k, x in v.items()})
    for k, v in pf.items():
        print(f"  {k}: vs host {100 * v['RKF_vs_hostF']:+.0f}%" + (f", vs RKpF {100 * v['RKF_vs_RKpF']:+.0f}%" if "RKF_vs_RKpF" in v else "")
              + f" | RKF kappa_L {v['RKF_kappa_l']:.1f} kappa_b {[round(x, 1) for x in v['RKF_kappa_b']]}")
    print("corr(kappa_b ring 2, fold gain):", {k: round(v, 2) for k, v in res["corr_kappa_b_ring2_vs_gain"].items()})
    for b in ("hostF", "RKpF"):
        print(f"seed 3 RKF vs {b} by class:", "; ".join(fmt(v) for v in s3[f"RKF_vs_{b}"]))
    print("seed 3 ring on vs off by class:", "; ".join(fmt(v) for v in s3["ring_on_vs_off"]))
    print("seed 3 predicts not reached:", {r: {k: round(100 * x) for k, x in v.items()} for r, v in s3["predicts_not_reached"].items()})
    arms = {"hostF": "0123", "BinF": "02", "RKpF": "123", "RKF": "0123"}
    res["within_fold_seed_sd_h"], res["churn_h"] = {}, {}
    for wn, Wt in (("unweighted", np.ones_like(W)), ("weighted", W)):
        res["within_fold_seed_sd_h"][wn] = {a: float(np.sqrt(fold_seed_mae(AE, a, s, ok, fold4, Wt).var(1, ddof=1).mean())) for a, s in arms.items()}
        res["churn_h"][wn] = {a: churn(T, a, s, ok, Wt) for a, s in arms.items()}
        print(f"{wn}: within-fold across-seed SD h", {a: round(v, 2) for a, v in res["within_fold_seed_sd_h"][wn].items()},
              "| churn h", {a: round(v, 2) for a, v in res["churn_h"][wn].items()})
    report(res, "seeddesc")


REL_SEEDS, REL_FCRIT = ("4", "5", "6"), 2.98          # one-sided F(10, 10) at alpha 0.05 (2.978)


def perm_var_ratio(mb, mr, n_perm=10000, seed=20261211):
    """Descriptive check without normality: centre each arm's [fold, seed] MAEs by fold, swap arm labels within fold;
    share of permutations whose variance ratio b / RKF is at least the observed one."""
    cb, cr = mb - mb.mean(1, keepdims=True), mr - mr.mean(1, keepdims=True); k = cb.shape[1]
    obs = (cb ** 2).sum() / (cr ** 2).sum(); X = np.concatenate([cb, cr], 1); rng = np.random.default_rng(seed); hit = 0
    for _ in range(n_perm):
        Y = np.array([rng.permutation(r) for r in X]); hit += (Y[:, :k] ** 2).sum() / (Y[:, k:] ** 2).sum() >= obs
    return float((hit + 1) / (n_perm + 1))


def rel() -> None:
    """REL (registered 2026-12-11 before training seeds 4-6): training randomness of the pooled T90 MAE, new seeds only.
    Within a fold the training and test units are fixed and only the seed changes; V_a = mean over the five folds of the
    across-seed variance (ddof 1; 10 df). Primary (unweighted): F = V_b / V_RKF > 2.98 for b = hostF, RKpF, BinF;
    secondary: the same with design weights. Descriptive: permutation p, E2 per new seed and seed means, churn, kappa."""
    from scipy import stats
    from geo_evidence import fold_of_unit
    ctx = setup(); To, SEL = pooled_obs(ctx); W, n = ctx["W4"], ctx["n"]; ctx_u = dict(ctx, W4=np.ones_like(W))
    fold4 = np.tile(fold_of_unit(n), 4); arms = ("hostF", "BinF", "RKpF", "RKF"); bs = ("hostF", "RKpF", "BinF")
    T = {f"{a}_s{sd}": (binf(ctx, sd) if a == "BinF" else ode(ctx, a, sd)) for sd in REL_SEEDS for a in arms}
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    res = {"rows": int(ok.sum()), "seeds": list(REL_SEEDS), "f_crit": REL_FCRIT}

    def reading(ps):
        if all(ps.values()):
            return "replicated: only the kernel with the real burden is stable across training runs"
        if ps["hostF"] and ps["RKpF"]:
            return ("the kernel with the real burden is more stable than the host and the structure-matched null; "
                    "burden as plain inputs not distinguishable")
        return "reproducibility not confirmed"
    for wn, Wt in (("unweighted", np.ones_like(W)), ("weighted", W)):
        m = {a: fold_seed_mae(AE, a, REL_SEEDS, ok, fold4, Wt) for a in arms}
        V = {a: float(m[a].var(1, ddof=1).mean()) for a in arms}; Fv = {b: V[b] / V["RKF"] for b in bs}
        r = {"fold_seed_mae_h": {a: m[a].tolist() for a in arms}, "within_fold_sd_h": {a: V[a] ** .5 for a in arms}, "F": Fv,
             "p_one_sided": {b: float(stats.f.sf(f, 10, 10)) for b, f in Fv.items()}, "pass": {b: bool(f > REL_FCRIT) for b, f in Fv.items()},
             "perm_p": {b: perm_var_ratio(m[b], m["RKF"]) for b in bs}, "churn_h": {a: churn(T, a, REL_SEEDS, ok, Wt) for a in arms},
             "pooled_mae_h": {f"{a}_s{sd}": mae(AE[f"{a}_s{sd}"], ok, Wt) for a in arms for sd in REL_SEEDS}}
        r["reading"] = reading(r["pass"]); res[wn] = r
        print(f"{wn}: within-fold SD h", {a: round(v, 2) for a, v in r["within_fold_sd_h"].items()}, "| F", {b: round(f, 2) for b, f in Fv.items()},
              "| p", {b: round(p, 4) for b, p in r["p_one_sided"].items()}, "| perm p", r["perm_p"], "|", r["reading"])
        print("   pooled MAE h:", {k: round(v, 2) for k, v in r["pooled_mae_h"].items()})
    res["verdict"] = res["unweighted"]["reading"]
    e2 = {f"s{sd}": {f"RKF_vs_{b}": {"weighted": ci(AE[f"RKF_s{sd}"], AE[f"{b}_s{sd}"], ok, ctx),
                                     "unweighted": ci(AE[f"RKF_s{sd}"], AE[f"{b}_s{sd}"], ok, ctx_u)} for b in bs} for sd in REL_SEEDS}
    M = {a: np.mean([AE[f"{a}_s{sd}"] for sd in REL_SEEDS], 0) for a in arms}
    e2["mean_s456"] = {f"RKF_vs_{b}": {"weighted": ci(M["RKF"], M[b], ok, ctx), "unweighted": ci(M["RKF"], M[b], ok, ctx_u)} for b in bs}
    T13 = {f"{a}_s{sd}": ode(ctx, a, sd) for sd in "123" for a in MSE_ARMS}
    ok16 = ok & np.all([~np.isnan(v) for v in T13.values()], 0); AE16 = AE | {k: np.abs(v - To) for k, v in T13.items()}
    M16 = {a: np.mean([AE16[f"{a}_s{sd}"] for sd in sorted(set("123") | set(REL_SEEDS))], 0) for a in MSE_ARMS}
    e2["mean_s1to6"] = {f"RKF_vs_{b}": {"weighted": ci(M16["RKF"], M16[b], ok16, ctx), "unweighted": ci(M16["RKF"], M16[b], ok16, ctx_u)}
                        for b in ("hostF", "RKpF")}
    res["e2"] = e2
    for k, v in e2.items():
        print(f"E2 {k}:", "; ".join(f"{c} w {fmt(x['weighted'])} u {fmt(x['unweighted'])}" for c, x in v.items()))
    kap = {}
    for sd in REL_SEEDS:
        for k in range(1, 6):
            dj = json.loads((RUNS / f"v1r48_rkf_s{sd}" / f"fold{k:02d}" / "DONE.json").read_text())
            kap[f"s{sd}_f{k}"] = {"kappa_l": dj["rest_kappa_l"], "kappa_b": dj["rest_kappa_b"]}
    res["rkf_kappa"] = kap; res["folds_ring2_below_5"] = int(sum(v["kappa_b"][1] < 5 for v in kap.values()))
    print("RKF kappa_b by fold:", {k: [round(x, 1) for x in v["kappa_b"]] for k, v in kap.items()}, "| ring 2 < 5 in", res["folds_ring2_below_5"], "of 15")
    print("verdict (primary, unweighted):", res["verdict"]); report(res, "rel")


def med(seed: str = "0") -> None:
    """MED (notes/MEDIAN_TRAJECTORY_SCOPE_20261211_ZH.md, registered before training): hostM / RKM / RKpM = hostF / RKF /
    RKpF trained with the L1 loss (conditional median trajectory), seed 0. N1 protocol. R1 RKM vs EMPb (the best table);
    R2 the median objective vs MSE for the same arm; R3 RKM vs hostM (BASE) and vs RKpM (NULL). Descriptive: unweighted,
    bias, not-reached share, per origin, per regime, kappa, 96-h trajectory RMSE / MAE at +48 h."""
    from post_onset import H, collect, panel, ratio_ci
    ctx = setup(); w, n = ctx["w"], ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    T = {"EMP0": [], "EMPb": []}
    for o in ctx["org"]:
        R = np.nan_to_num(zb["rings"][:, c0 + o["d"] - 1, :].astype(float)); bc = np.digitize(R[:, 1], BCUTS)
        T["EMP0"].append(tables(o["To"], o["y0"], o["sel"], None, w)); T["EMPb"].append(tables(o["To"], o["y0"], o["sel"], bc, w))
    T = {k: np.concatenate(v) for k, v in T.items()}
    arms = ["hostM", "RKM", "RKpM", "hostF", "RKF"] + (["RKpF"] if seed != "0" else [])
    for a in arms:
        T[a] = ode(ctx, a, seed)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    U = np.ones_like(W)
    res = {"seed": seed, "rows": int(ok.sum()), "obs_not_reached": {"w": float(np.average(To[ok] >= 49, weights=W[ok])), "u": float(np.mean(To[ok] >= 49))},
           "arms": {k: {"mae_w": mae(AE[k], ok, W), "mae_u": mae(AE[k], ok, U), "bias_w": float(np.average((v - To)[ok], weights=W[ok])),
                        "bias_u": float(np.mean((v - To)[ok])), "not_reached_w": float(np.average(v[ok] >= 49, weights=W[ok])),
                        "not_reached_u": float(np.mean(v[ok] >= 49))} for k, v in T.items()}}
    cmp_ = {"R1_RKM_vs_EMPb": ("RKM", "EMPb"), "R2_hostM_vs_hostF": ("hostM", "hostF"), "R2_RKM_vs_RKF": ("RKM", "RKF"),
            "R3_RKM_vs_hostM": ("RKM", "hostM"), "R3_RKM_vs_RKpM": ("RKM", "RKpM"),
            "RKM_vs_EMP0": ("RKM", "EMP0"), "hostM_vs_EMPb": ("hostM", "EMPb"), "hostM_vs_EMP0": ("hostM", "EMP0"),
            "RKpM_vs_hostM": ("RKpM", "hostM"), "RKF_vs_EMPb": ("RKF", "EMPb")}
    res["compare"] = {k: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)} for k, (a, b) in cmp_.items()}
    r1 = res["compare"]["R1_RKM_vs_EMPb"]["weighted"]
    res["R1"] = "model beats the best table" if r1[1] > 0 else ("table remains better" if r1[2] < 0 else "model ties the best table")
    res["R2"] = {k: bool(res["compare"][k]["weighted"][1] > 0) for k in ("R2_hostM_vs_hostF", "R2_RKM_vs_RKF")}
    r3 = [res["compare"][k]["weighted"][1] > 0 for k in ("R3_RKM_vs_hostM", "R3_RKM_vs_RKpM")]
    res["R3"] = ("single-seed gain on both numbers: train seeds 1-2" if all(r3) else
                 "gain over the host only (the NULL matches)" if r3[0] else "no single-seed gain over the host")
    po = {}
    for j, d in enumerate(ORIGINS):
        sub = ok & (ctx["O4"] == j)
        po[f"+{d}"] = {"mae_w": {k: mae(AE[k], sub, W) for k in T}, "RKM_vs_EMPb": ci(AE["RKM"], AE["EMPb"], sub, ctx),
                       "RKM_vs_hostM": ci(AE["RKM"], AE["hostM"], sub, ctx)}
    res["per_origin"] = po
    res["per_regime"] = {g: {k: {"mae_u": float(np.mean(AE[k][ok & (ctx["R4"] == g)])), "bias_u": float(np.mean((T[k] - To)[ok & (ctx["R4"] == g)])),
                                 "not_reached_u": float(np.mean(T[k][ok & (ctx["R4"] == g)] >= 49))} for k in T}
                         | {"obs_not_reached_u": float(np.mean(To[ok & (ctx["R4"] == g)] >= 49))} for g in REGIMES}
    kap = {}
    for a in ("RKM", "RKpM"):
        for k in range(1, 6):
            dj = json.loads((RUNS / ODE[a][0].format(seed) / f"fold{k:02d}" / "DONE.json").read_text())
            assert dj.get("loss") == "l1", "MED arms must be trained with the L1 loss"
            kap[f"{a}_f{k}"] = {"kappa_l": dj["rest_kappa_l"], "kappa_b": dj["rest_kappa_b"]}
    res["kappa"] = kap
    # 96-h trajectories at the +48 h training origin, all units (as post_onset.n1_rmse48)
    s = load_static(); _, Fs, _ = panel(); y, m = Fs["y"].astype(float), Fs["m"].astype(float); reg, fam = s["regime"].astype(str), s["family"].astype(str)
    keys, g, counts = boot_setup(reg, fam); y0 = Fs["y0"].astype(float)
    P = {a: collect(ODE[a][0].format(seed), n)[0] for a in arms}
    av = np.all([~np.isnan(v[:, :H]).any(1) for v in P.values()], 0) & (m.sum(1) > 0)
    sse = lambda X: (m[:, :H] * (np.nan_to_num(X[:, :H]) - y[:, :H]) ** 2).sum(1)  # noqa: E731
    sae = lambda X: (m[:, :H] * np.abs(np.nan_to_num(X[:, :H]) - y[:, :H])).sum(1)  # noqa: E731
    nobs = (w[av] * m[av, :H].sum(1)).sum()
    tr = {"units": int(av.sum()), "rmse": {a: float(np.sqrt((w[av] * sse(v)[av]).sum() / nobs)) for a, v in P.items()},
          "mae": {a: float((w[av] * sae(v)[av]).sum() / nobs) for a, v in P.items()}}
    for a_, b_ in (("hostM", "hostF"), ("RKM", "RKF"), ("RKM", "hostM")):
        tr[f"{a_}_vs_{b_}"] = {"rmse_all": ratio_ci(sse(P[a_]), sse(P[b_]), av, w, keys, g, counts, sqrt=True),
                               "rmse_out": ratio_ci(sse(P[a_]), sse(P[b_]), av & (y0 >= .01), w, keys, g, counts, sqrt=True),
                               "mae_all": ratio_ci(sae(P[a_]), sae(P[b_]), av, w, keys, g, counts),
                               "mae_out": ratio_ci(sae(P[a_]), sae(P[b_]), av & (y0 >= .01), w, keys, g, counts)}
    res["trajectory_48"] = tr
    print("rows", res["rows"], "| observed not reached w/u", {k: round(v, 3) for k, v in res["obs_not_reached"].items()})
    for k, v in res["arms"].items():
        print(f"  {k:6s} MAE w {v['mae_w']:5.2f} u {v['mae_u']:5.2f} | bias w {v['bias_w']:+5.2f} u {v['bias_u']:+5.2f} | not reached w {v['not_reached_w']:.2f} u {v['not_reached_u']:.2f}")
    for k, v in res["compare"].items():
        print(f"  {k}: w {fmt(v['weighted'])} | u {fmt(v['unweighted'])}")
    print("R1:", res["R1"], "| R2:", res["R2"], "| R3:", res["R3"])
    print("trajectory +48 h RMSE", {k: round(v, 5) for k, v in tr["rmse"].items()}, "MAE", {k: round(v, 5) for k, v in tr["mae"].items()})
    report(res, f"med_s{seed}" if seed != "0" else "med")


MED_SEEDS = ("1", "2")             # MED follow-up: new seeds for E2 (seed 0 was the screen)


def binfm(ctx, seed):
    """Pooled (4n) predicted restoration time of BinFM (BinF trained with the L1 loss) at a seed."""
    lab, F0, n = f"v1r48_binfm_s{seed}", ctx["F0"], ctx["n"]
    return np.concatenate([t90(ctx, lab, j, lambda d: rollout(F0, lab, "W+Cin", d, n, binput="real")) for j in range(4)])


def medfull() -> None:
    """MED follow-up (notes/MEDIAN_TRAJECTORY_SCOPE_20261211_ZH.md, registered after the seed-0 screen): the evidence
    standard on new seeds 1 and 2 for RKM - E2 (vs hostM and vs RKpM), E3b (vs BinFM), E4 (ring term on vs off by burden
    class), E6 (without the two most influential families) - plus RKM vs the burden table per seed and on the seed mean,
    conformal intervals, and the within-fold across-seed spread over seeds 0-2."""
    from geo_evidence import fold_of_unit
    ctx = setup(); To, SEL = pooled_obs(ctx); W, n, w = ctx["W4"], ctx["n"], ctx["w"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    T = {"EMP0": [], "EMPb": []}
    for o in ctx["org"]:
        bc = np.digitize(np.nan_to_num(zb["rings"][:, c0 + o["d"] - 1, 1].astype(float)), BCUTS)
        T["EMP0"].append(tables(o["To"], o["y0"], o["sel"], None, w)); T["EMPb"].append(tables(o["To"], o["y0"], o["sel"], bc, w))
    T = {k: np.concatenate(v) for k, v in T.items()}
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), BCUTS) for d in ORIGINS])
    for sd in ("0",) + MED_SEEDS:
        for a in ("hostM", "RKM", "RKpM"):
            T[f"{a}_s{sd}"] = ode(ctx, a, sd)
    # BinFM is last in the queue and enters only E3b (descriptive); E2 / E4 / E6 can be read before it is done
    have_binfm = all((RUNS / f"v1r48_binfm_s{sd}" / f"fold{k:02d}" / "DONE.json").exists() for sd in MED_SEEDS for k in range(1, 6))
    for sd in MED_SEEDS:
        if have_binfm:
            T[f"BinFM_s{sd}"] = binfm(ctx, sd)
        T[f"RKMoff_s{sd}"] = ode(ctx, "RKM", sd, 0.0)
    for sd in ("0",) + MED_SEEDS:                    # the MSE arms on the same seeds (R2 on the seed mean, descriptive)
        for a in ("hostF", "RKF"):
            T[f"{a}_s{sd}"] = ode(ctx, a, sd)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b, sub=None: {"weighted": ci(AE[a], AE[b], ok if sub is None else sub, ctx),  # noqa: E731
                                   "unweighted": ci(AE[a], AE[b], ok if sub is None else sub, ctx_u)}
    res = {"rows": int(ok.sum()), "seeds": list(MED_SEEDS), "mae_h": {k: {"w": mae(v, ok, W), "u": mae(v, ok, U)} for k, v in AE.items()}}
    e2 = {f"s{sd}": {"RKM_vs_hostM": both(f"RKM_s{sd}", f"hostM_s{sd}"), "RKM_vs_RKpM": both(f"RKM_s{sd}", f"RKpM_s{sd}")} for sd in MED_SEEDS}
    res["E2"] = e2; res["E2_pass"] = all(e2[f"s{sd}"][c]["weighted"][1] > 0 for sd in MED_SEEDS for c in ("RKM_vs_hostM", "RKM_vs_RKpM"))
    if have_binfm:
        e3 = {f"s{sd}": {"RKM_vs_BinFM": both(f"RKM_s{sd}", f"BinFM_s{sd}"), "BinFM_vs_hostM": both(f"BinFM_s{sd}", f"hostM_s{sd}")} for sd in MED_SEEDS}
        res["E3b"] = e3; res["E3b_pass"] = all(e3[f"s{sd}"]["RKM_vs_BinFM"]["weighted"][1] > 0 for sd in MED_SEEDS)
    else:
        e3 = None; res["E3b"] = None; res["E3b_pass"] = None
    e4 = {}
    for sd in MED_SEEDS:
        a, b = AE[f"RKM_s{sd}"], AE[f"RKMoff_s{sd}"]
        e4[f"s{sd}"] = {"units_by_class": [int((ok & (BC == c)).sum()) for c in range(3)],
                        "mae_on_h": [mae(a, ok & (BC == c), W) for c in range(3)], "mae_off_h": [mae(b, ok & (BC == c), W) for c in range(3)],
                        "on_vs_off": [ci(a, b, ok & (BC == c), ctx) for c in range(3)],
                        "mean_shift_h": [float(np.average((T[f"RKM_s{sd}"] - T[f"RKMoff_s{sd}"])[ok & (BC == c)], weights=W[ok & (BC == c)])) for c in range(3)]}
    res["E4"] = e4; res["E4_pass"] = all(e4[f"s{sd}"]["on_vs_off"][2][1] > 0 for sd in MED_SEEDS)
    # E6 against the NULL (as C4) and, tightened for MED because the seed-0 NULL was weaker than the host, against the BASE;
    # consistency() keeps C4's key name "RKF_vs_RKpF" for "a vs b"
    e6 = {f"s{sd}": consistency(AE[f"RKM_s{sd}"], AE[f"RKpM_s{sd}"], ok, ctx) for sd in MED_SEEDS}
    e6b = {f"s{sd}": consistency(AE[f"RKM_s{sd}"], AE[f"hostM_s{sd}"], ok, ctx) for sd in MED_SEEDS}
    Mr, Mp, Mh = (np.mean([AE[f"{a}_s{sd}"] for sd in MED_SEEDS], 0) for a in ("RKM", "RKpM", "hostM"))
    e6["mean"] = consistency(Mr, Mp, ok, ctx); e6b["mean"] = consistency(Mr, Mh, ok, ctx)
    res["E6"] = e6; res["E6_base"] = e6b
    res["E6_pass"] = all(e[f"s{sd}"]["without_top2"]["RKF_vs_RKpF"][1] > 0 for e in (e6, e6b) for sd in MED_SEEDS)
    res["established"] = bool(res["E2_pass"] and res["E4_pass"] and res["E6_pass"])
    res["value_reading"] = ("pending BinFM" if res["E3b_pass"] is None else
                            "the kernel's form brings accuracy" if res["E3b_pass"] else "same information: interpretable and counterfactual")
    # model sufficiency: RKM vs the burden table, per seed (0-2) and on the seed mean (0-2)
    S3 = ("0",) + MED_SEEDS
    M = {a: np.mean([AE[f"{a}_s{sd}"] for sd in S3], 0) for a in ("hostM", "RKM", "RKpM", "hostF", "RKF")}
    AE.update({f"{a}_mean": v for a, v in M.items()})
    res["vs_table"] = {**{f"RKM_s{sd}_vs_EMPb": both(f"RKM_s{sd}", "EMPb") for sd in S3}, "RKM_mean_vs_EMPb": both("RKM_mean", "EMPb"),
                       "hostM_mean_vs_EMP0": both("hostM_mean", "EMP0"), "hostM_mean_vs_EMPb": both("hostM_mean", "EMPb"),
                       "RKM_mean_vs_hostM_mean": both("RKM_mean", "hostM_mean"), "RKM_mean_vs_RKpM_mean": both("RKM_mean", "RKpM_mean"),
                       "R2_hostM_mean_vs_hostF_mean": both("hostM_mean", "hostF_mean"), "R2_RKM_mean_vs_RKF_mean": both("RKM_mean", "RKF_mean")}
    res["R1_replicated"] = all(res["vs_table"][f"RKM_s{sd}_vs_EMPb"]["weighted"][1] > 0 for sd in MED_SEEDS)
    res["per_origin_mean"] = {f"+{d}": {"RKM_vs_EMPb": ci(M["RKM"], AE["EMPb"], ok & (ctx["O4"] == j), ctx),
                                        "RKM_vs_hostM": ci(M["RKM"], M["hostM"], ok & (ctx["O4"] == j), ctx),
                                        "mae_w": {k: mae(v, ok & (ctx["O4"] == j), W) for k, v in (("EMPb", AE["EMPb"]), *M.items())}}
                              for j, d in enumerate(ORIGINS)}
    # conformal 80% intervals (as uq), seed by seed
    fold_u = fold_of_unit(n); fold4 = np.tile(fold_u, 4); y04 = np.concatenate([o["y0"] for o in ctx["org"]])
    sb = np.digitize(y04, [b[1] for b in SIZE_BINS[:-1]]); WD, cov = {}, {}
    for k in ["EMPb"] + [f"{a}_s{sd}" for sd in MED_SEEDS for a in ("hostM", "RKM", "RKpM")]:
        lo, hi = conformal(T[k], To, ok, fold4, sb, .2); WD[k] = hi - lo; cov[k] = float(((To >= lo) & (To <= hi))[ok].mean())
    res["uq80"] = {"coverage_unweighted": cov, "width_h_unweighted": {k: float(v[ok].mean()) for k, v in WD.items()},
                   "width_reduction": {f"RKM_s{sd}_vs_{b}": {"weighted": ci(WD[f"RKM_s{sd}"], WD[bb], ok, ctx), "unweighted": ci(WD[f"RKM_s{sd}"], WD[bb], ok, ctx_u)}
                                       for sd in MED_SEEDS for b, bb in (("hostM", f"hostM_s{sd}"), ("RKpM", f"RKpM_s{sd}"), ("EMPb", "EMPb"))}}
    # within-fold across-seed spread over seeds 0-2 (as REL, descriptive)
    sp = {}
    for wn, Wt in (("unweighted", U), ("weighted", W)):
        sp[wn] = {a: float(np.sqrt(fold_seed_mae(AE, a, S3, ok, fold4, Wt).var(1, ddof=1).mean())) for a in ("hostM", "RKpM", "RKM")}
    res["within_fold_seed_sd_h"] = sp
    kap = {}
    for sd in MED_SEEDS:
        for k in range(1, 6):
            dj = json.loads((RUNS / f"v1r48_rkm_s{sd}" / f"fold{k:02d}" / "DONE.json").read_text())
            kap[f"s{sd}_f{k}"] = {"kappa_l": dj["rest_kappa_l"], "kappa_b": dj["rest_kappa_b"]}
    res["rkm_kappa"] = kap
    print("rows", res["rows"]); print("MAE h (w/u):", {k: f"{v['w']:.2f}/{v['u']:.2f}" for k, v in res["mae_h"].items()})
    for sd in MED_SEEDS:
        print(f"seed {sd}: E2 vs hostM w {fmt(e2[f's{sd}']['RKM_vs_hostM']['weighted'])} u {fmt(e2[f's{sd}']['RKM_vs_hostM']['unweighted'])}; "
              f"vs RKpM w {fmt(e2[f's{sd}']['RKM_vs_RKpM']['weighted'])} u {fmt(e2[f's{sd}']['RKM_vs_RKpM']['unweighted'])}")
        if e3 is not None:
            print(f"   E3b vs BinFM w {fmt(e3[f's{sd}']['RKM_vs_BinFM']['weighted'])}; BinFM vs hostM w {fmt(e3[f's{sd}']['BinFM_vs_hostM']['weighted'])}")
        print("   E4 on vs off by class: " + "; ".join(fmt(v) for v in e4[f"s{sd}"]["on_vs_off"]))
        show(f"   E6 seed {sd} (vs RKpM)", e6[f"s{sd}"]); show(f"   E6 seed {sd} (vs hostM)", e6b[f"s{sd}"])
    show("   E6 seed mean (vs RKpM)", e6["mean"]); show("   E6 seed mean (vs hostM)", e6b["mean"])
    for k, v in res["vs_table"].items():
        print(f"  {k}: w {fmt(v['weighted'])} | u {fmt(v['unweighted'])}")
    print("within-fold seed SD h:", sp)
    print("E2", res["E2_pass"], "E3b", res["E3b_pass"], "E4", res["E4_pass"], "E6", res["E6_pass"], "-> established:", res["established"], "|", res["value_reading"],
          "| R1 replicated:", res["R1_replicated"])
    report(res, "medfull" if have_binfm else "medfull_noBinFM")


def mo(seed: str = "0") -> None:
    """MO (notes/MULTI_ORIGIN_SCOPE_20261211_ZH.md, registered before training): hostMO / RKMO = hostM / RKM trained with
    the out county-events of origins +24/+72/+96 stacked onto the +48 h rows. M1 RKMO vs RKM; M2 RKMO vs the tuned direct
    models (baselines.py, cached predictions) and EMPb; M3 RKMO vs hostMO. Descriptive: per origin, units not restored in
    48 h, bias, not-reached share, kappa, 96-h trajectories at +48 h."""
    from post_onset import H, collect, panel, ratio_ci
    ctx = setup(); w, n = ctx["w"], ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    T = {"EMPb": np.concatenate([tables(o["To"], o["y0"], o["sel"], np.digitize(np.nan_to_num(zb["rings"][:, c0 + o["d"] - 1, 1].astype(float)), BCUTS), w)
                                 for o in ctx["org"]])}
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    arms = ("hostM", "RKM", "hostMO", "RKMO")
    for a in arms:
        T[a] = ode(ctx, a, seed)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b, sub: {"weighted": ci(AE[a], AE[b], sub, ctx), "unweighted": ci(AE[a], AE[b], sub, ctx_u)}  # noqa: E731
    res = {"seed": seed, "rows": int(ok.sum()),
           "arms": {k: {"mae_w": mae(AE[k], ok, W), "mae_u": mae(AE[k], ok, U), "bias_w": float(np.average((v - To)[ok], weights=W[ok])),
                        "not_reached_w": float(np.average(v[ok] >= 49, weights=W[ok])), "not_reached_u": float(np.mean(v[ok] >= 49))} for k, v in T.items()}}
    cmp_ = {"M1_RKMO_vs_RKM": ("RKMO", "RKM"), "M1_hostMO_vs_hostM": ("hostMO", "hostM"),
            "M2_RKMO_vs_AFT_burden": ("RKMO", "AFT_burden"), "M2_RKMO_vs_GBM_burden": ("RKMO", "GBM_burden"), "M2_RKMO_vs_EMPb": ("RKMO", "EMPb"),
            "M3_RKMO_vs_hostMO": ("RKMO", "hostMO"), "hostMO_vs_AFT_burden": ("hostMO", "AFT_burden")}
    res["compare"] = {k: both(a, b, ok) for k, (a, b) in cmp_.items()}
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res["M1"] = bool(res["compare"]["M1_RKMO_vs_RKM"]["weighted"][1] > 0)
    res["M2"] = {b: lab(res["compare"][f"M2_RKMO_vs_{b}"]["weighted"]) for b in ("AFT_burden", "GBM_burden", "EMPb")}
    res["M3"] = bool(res["compare"]["M3_RKMO_vs_hostMO"]["weighted"][1] > 0)
    res["main_model"] = "RKMO" if res["M1"] and all(v != "direct model more accurate" for v in res["M2"].values()) else "RKM"
    res["per_origin"] = {f"+{d}": {"mae_w": {k: mae(AE[k], ok & (ctx["O4"] == j), W) for k in T},
                                   "RKMO_vs_RKM": ci(AE["RKMO"], AE["RKM"], ok & (ctx["O4"] == j), ctx),
                                   "RKMO_vs_AFT_burden": ci(AE["RKMO"], AE["AFT_burden"], ok & (ctx["O4"] == j), ctx)} for j, d in enumerate(ORIGINS)}
    nr = ok & (To >= 49)
    res["not_restored_in_48h"] = {"rows": int(nr.sum()), "mae_w": {k: mae(AE[k], nr, W) for k in T},
                                  "bias_w": {k: float(np.average((v - To)[nr], weights=W[nr])) for k, v in T.items()}}
    kap = {}
    for k in range(1, 6):
        dj = json.loads((RUNS / ODE["RKMO"][0].format(seed) / f"fold{k:02d}" / "DONE.json").read_text())
        assert dj.get("loss") == "l1" and dj.get("stack_origins") == [24, 72, 96], "MO arms: L1 loss with origins 24, 72, 96 stacked"
        kap[f"f{k}"] = {"kappa_l": dj["rest_kappa_l"], "kappa_b": dj["rest_kappa_b"], "stack_rows_train": dj["stack_rows_train"]}
    res["kappa_RKMO"] = kap
    s = load_static(); _, Fs, _ = panel(); y, m = Fs["y"].astype(float), Fs["m"].astype(float); reg, fam = s["regime"].astype(str), s["family"].astype(str)
    keys, g, counts = boot_setup(reg, fam); y0 = Fs["y0"].astype(float)
    P = {a: collect(ODE[a][0].format(seed), n)[0] for a in arms}
    av = np.all([~np.isnan(v[:, :H]).any(1) for v in P.values()], 0) & (m.sum(1) > 0)
    sse = lambda X: (m[:, :H] * (np.nan_to_num(X[:, :H]) - y[:, :H]) ** 2).sum(1)  # noqa: E731
    sae = lambda X: (m[:, :H] * np.abs(np.nan_to_num(X[:, :H]) - y[:, :H])).sum(1)  # noqa: E731
    nobs = (w[av] * m[av, :H].sum(1)).sum()
    tr = {"units": int(av.sum()), "rmse": {a: float(np.sqrt((w[av] * sse(v)[av]).sum() / nobs)) for a, v in P.items()},
          "mae": {a: float((w[av] * sae(v)[av]).sum() / nobs) for a, v in P.items()}}
    for a_, b_ in (("RKMO", "RKM"), ("hostMO", "hostM"), ("RKMO", "hostMO")):
        tr[f"{a_}_vs_{b_}"] = {"rmse_all": ratio_ci(sse(P[a_]), sse(P[b_]), av, w, keys, g, counts, sqrt=True),
                               "rmse_out": ratio_ci(sse(P[a_]), sse(P[b_]), av & (y0 >= .01), w, keys, g, counts, sqrt=True),
                               "mae_all": ratio_ci(sae(P[a_]), sae(P[b_]), av, w, keys, g, counts)}
    res["trajectory_48"] = tr
    print("rows", res["rows"])
    for k, v in res["arms"].items():
        print(f"  {k:10s} MAE w {v['mae_w']:5.2f} u {v['mae_u']:5.2f} | bias w {v['bias_w']:+5.2f} | not reached w {v['not_reached_w']:.2f} u {v['not_reached_u']:.2f}")
    for k, v in res["compare"].items():
        print(f"  {k}: w {fmt(v['weighted'])} | u {fmt(v['unweighted'])}")
    for d, v in res["per_origin"].items():
        print(f"  origin {d}: " + " ".join(f"{k} {x:.2f}" for k, x in v["mae_w"].items()) + f" | RKMO vs RKM {fmt(v['RKMO_vs_RKM'])} | vs AFT {fmt(v['RKMO_vs_AFT_burden'])}")
    print("  not restored in 48 h:", {k: round(x, 2) for k, x in res["not_restored_in_48h"]["mae_w"].items()})
    print("M1:", res["M1"], "| M2:", res["M2"], "| M3:", res["M3"], "| main model:", res["main_model"])
    print("trajectory +48 h RMSE", {k: round(v, 5) for k, v in tr["rmse"].items()}, "MAE", {k: round(v, 5) for k, v in tr["mae"].items()})
    report(res, "mo" if seed == "0" else f"mo_s{seed}")

def meddirect() -> None:
    """Descriptive (MED follow-up, after the registered readings): RKM on seeds 0-2 and on the seed mean (absolute errors
    averaged over seeds first) against the tuned direct models given the same information (LightGBM-L1 and AFT with
    the burden sets; cached predictions, same rows) -> evidence_med_direct.json."""
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {f"RKM_s{s_}": ode(ctx, "RKM", s_) for s_ in "012"}
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    AE["RKM_mean"] = np.mean([AE[f"RKM_s{s_}"] for s_ in "012"], 0)
    res = {"design": "descriptive, MED follow-up (notes/MEDIAN_TRAJECTORY_SCOPE_20261211_ZH.md)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(v, ok, W), "u": mae(v, ok, U)} for k, v in AE.items()}}
    for b in ("GBM_burden", "AFT_burden"):
        for a_ in ("RKM_mean", "RKM_s0", "RKM_s1", "RKM_s2"):
            res[f"{a_}_vs_{b}"] = {"weighted": ci(AE[a_], AE[b], ok, ctx), "unweighted": ci(AE[a_], AE[b], ok, ctx_u)}
            print(f"{a_} vs {b}: w {fmt(res[f'{a_}_vs_{b}']['weighted'])} u {fmt(res[f'{a_}_vs_{b}']['unweighted'])}")
    (RES / "evidence_med_direct.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"c1": c1, "c2": c2, "c3": c3, "c3c": c3c, "c4": c4, "c4b": c4b, "wsens": wsens, "uq": uq, "tropdiag": tropdiag, "stab": stab, "seeddesc": seeddesc, "rel": rel,
     "med": med, "medfull": medfull, "mo": mo, "meddirect": meddirect}[sys.argv[1]](*sys.argv[2:])
