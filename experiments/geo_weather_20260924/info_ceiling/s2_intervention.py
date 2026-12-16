"""S2: intervention prediction on the S1 worlds (notes/S2_INTERVENTION_SCOPE_20261215_ZH.md, registered before any S1 reading).

    python s2_intervention.py truth            true effects of I_R (no regional interference) and I_D (no contagion) on T90
    python s2_intervention.py direct <N|C|D>   AFT_burden / GBM_burden refitted on the world (XB protocol), effect of burden -> 0
    python s2_intervention.py score            readings (after S1's fits and exports and the direct fits)

LightGBM is imported before anything that could import torch (two OpenMP runtimes crash on macOS otherwise).
"""
from __future__ import annotations

import lightgbm  # noqa: F401  (first)
import json
import sys

import numpy as np

import s1_sim as S
from evidence import CACHE, ORIGINS, RES
import screen

J48 = ORIGINS.index(48)
T_ORIGIN = 120                     # window hour of the +48 h origin; the stock at the origin is P[:, 119]
CELLS = [(w, i) for w in "NCD" for i in ("IR", "ID")]


# ---------------------------------------------------------------- true effects (fluid recursion from the simulated origin state)
def fluid_from(I, R, world, P0, no_q=False, no_contagion=False, hours=48):
    """Deterministic recursion of the world's micro-model from the stock P0 (all units, at hour T_ORIGIN - 1)."""
    lam_w = S.C_G * np.maximum(I["gust"] - S.G0, 0) ** 2 + S.CS_RATIO * S.C_G * 100 * I["ice"] + S.LAM_BKG
    a = S.A_CAP / (1 + np.exp(-(S.BETA0 + S.B_CUST * I["zc"][:, None] + S.B_DENS * I["zd"][:, None]
                                - S.B_WIND * np.maximum(I["gust"] - S.G_SLOW, 0) / 5)))
    p = P0.astype(np.float64).copy(); out = np.zeros((len(p), hours))
    for k in range(hours):
        t = T_ORIGIN + k
        b = np.zeros((len(p), 3))
        for loc, W in R:
            b[loc] = np.einsum("kij,j->ik", W, p[loc])
        lam = lam_w[:, t] + (S.GAMMA * (b @ S.OMEGA) if (world == "D" and not no_contagion) else 0.0)
        u = 1 - np.exp(-lam)
        q = b @ S.KAPPA if (world == "C" and not no_q) else 0.0
        rho = a[:, t] / ((1 + a[:, t] * S.KAPPA_L * p) * (1 + q))
        p = p - p * rho + (1 - p) * u
        out[:, k] = p
    return out


def truth():
    from post_onset import etr
    I = S.inputs(); R = S.ring_mats(I); dev, held = S.xb_units("N"); res = {}
    for world in "NCD":
        P = np.load(S.PANEL / f"features_s1{world}.npz")["y_full"].astype(np.float64)
        y0 = P[:, T_ORIGIN - 1]
        T = {k: etr(fluid_from(I, R, world, y0, **kw), y0, .1, 48) for k, kw in
             (("fact", {}), ("IR", dict(no_q=True)), ("ID", dict(no_contagion=True)))}
        for i in ("IR", "ID"):
            e = np.full(len(y0), np.nan); e[held] = (T[i] - T["fact"])[held]; res[f"{world}_{i}"] = e
        print(f"world {world}: true effects computed", flush=True)
    CACHE.mkdir(exist_ok=True); np.savez_compressed(CACHE / "s2_truth.npz", **res)


# ---------------------------------------------------------------- direct models refitted on a world
def world_setup(world):
    from probe import load_static
    ctx = S.world_ctx(world); ctx["s"] = load_static(); ctx["F0"] = screen.load(f"s1{world}")
    return ctx


def features_world(ctx, world):
    """baselines.features with the world's stock (history, origin stock) and burden; weather and statics are the real inputs."""
    from baselines import OUT
    from post_onset import b_block
    s, F0, n = ctx["s"], ctx["F0"], ctx["n"]
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    zb = np.load(S.PANEL / f"burden_s1{world}.npz"); c0 = int(zb["col_origin"])
    cols = list(s["Bcols"].astype(str)); blk = {k: [] for k in "SBHW"}
    for j, d in enumerate(ORIGINS):
        hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool))
        Bn = b_block(s, hist).astype(float); y0 = ctx["org"][j]["y0"]
        oh = np.zeros((n, 4)); oh[:, j] = 1
        blk["S"].append(np.column_stack([y0, np.log(np.clip(y0, 1e-4, None)), Bn[:, [cols.index(c) for c in ("log_cust", "reg_tropical", "reg_winter",
                                         "reg_synoptic_wind", "reg_convective", "reg_heavy_rain", "month_sin", "month_cos")]], oh]))
        blk["B"].append(np.log1p(100.0 * np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float))))
        blk["H"].append(Bn[:, [cols.index(c) for c in ("prefix_p_max_prefix", "prefix_p_mean_66_71", "prefix_p_trend_65_71", "prefix_prefix_active_share")]])
        wl = []
        for L in (24, 48):
            seg = Wh[:, d:d + L]
            wl += [seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1), np.log1p(np.clip(seg[:, :, wc.index("gust_excess_energy")].max(1), 0, None)),
                   np.log1p(np.clip(seg[:, :, wc.index("precip")].sum(1), 0, None)), np.log1p(np.clip(seg[:, :, wc.index("snowfall")].sum(1), 0, None)),
                   seg[:, :, wc.index("t2m_c")].min(1)]
        blk["W"].append(np.column_stack(wl))
    return {k: np.concatenate(v).astype(float) for k, v in blk.items()}


def direct(world):
    """As extrapolation.direct, burden input sets only, on the world's data and the S1 split; predictions with the real
    burden and with the burden block set to its zero-burden value (log1p(0) = 0)."""
    from baselines import AFT_DISTS, AFT_LAMBDAS, GBM_GRID, GBM_ROUNDS, SETS, aft_fit, aft_predict, design, gbm_fit_predict, inner_splits, standardise
    ctx = world_setup(world); n = ctx["n"]; W4 = np.tile(ctx["w"], 4); fam_u = ctx["fam"]
    To = np.concatenate([o["To"] for o in ctx["org"]]); SEL = np.concatenate([o["sel"] for o in ctx["org"]])
    blk = features_world(ctx, world); U4 = np.tile(np.arange(n), 4); dev, held = S.xb_units(world)
    tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
    g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, 0); g4 = g_u[U4]
    blk0 = dict(blk); blk0["B"] = np.zeros_like(blk["B"])
    out, chosen = {}, {}
    sets = SETS["burden"]
    sc = {}
    for si, gs in enumerate(sets):
        X = design(blk, gs)
        for nl, md in GBM_GRID:
            err = {r: [0.0, 0.0] for r in GBM_ROUNDS}
            for gi in range(4):
                a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                P = gbm_fit_predict(X[a], To[a], W4[a], X[b], nl, md)
                for r in GBM_ROUNDS:
                    err[r][0] += float(np.sum(W4[b] * np.abs(P[r] - To[b]))); err[r][1] += float(W4[b].sum())
            for r in GBM_ROUNDS:
                sc[(si, nl, md, r)] = err[r][0] / err[r][1]
    si, nl, md, r = min(sc, key=sc.get); X, X0 = design(blk, sets[si]), design(blk0, sets[si])
    Xte = np.concatenate([X[te], X0[te]]); P = gbm_fit_predict(X[tr_u], To[tr_u], W4[tr_u], Xte, nl, md)[r]
    for k, v in (("GBM_burden", P[:te.sum()]), ("GBM_burden_b0", P[te.sum():])):
        o = np.full(4 * n, np.nan); o[te] = v; out[k] = o
    chosen["GBM_burden"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r}
    sc = {}
    for si, gs in enumerate(sets):
        X = design(blk, gs)
        for dist in AFT_DISTS:
            for lam in AFT_LAMBDAS:
                e0 = e1 = 0.0
                for gi in range(4):
                    a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                    Xa, Xb = standardise(X[a], X[b]); p, ok = aft_fit(Xa, To[a], W4[a], dist, lam)
                    e0 += float(np.sum(W4[b] * np.abs(aft_predict(p, Xb, dist) - To[b]))); e1 += float(W4[b].sum())
                sc[(si, dist, lam)] = e0 / e1
    si, dist, lam = min(sc, key=sc.get); X, X0 = design(blk, sets[si]), design(blk0, sets[si])
    Xa, Xb = standardise(X[tr_u], X[te]); _, Xb0 = standardise(X[tr_u], X0[te]); p, ok = aft_fit(Xa, To[tr_u], W4[tr_u], dist, lam)
    for k, Xv in (("AFT_burden", Xb), ("AFT_burden_b0", Xb0)):
        o = np.full(4 * n, np.nan); o[te] = aft_predict(p, Xv, dist); out[k] = o
    chosen["AFT_burden"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "converged_final": bool(ok)}
    CACHE.mkdir(exist_ok=True); np.savez_compressed(CACHE / f"s2_direct_{world}.npz", **out)
    (CACHE / f"s2_direct_{world}.json").write_text(json.dumps(chosen) + "\n")
    print(f"world {world}: direct fits done {chosen}", flush=True)       # chosen settings only, no error values


# ---------------------------------------------------------------- readings
def score():
    import extrapolation as X
    from evidence import t90_of
    tr = np.load(CACHE / "s2_truth.npz"); dev, held = S.xb_units("N")
    pred, rows, keep = {}, {}, {}
    for world in "NCD":
        ctx = S.world_ctx(world); n = ctx["n"]; y0 = ctx["org"][J48]["y0"]; sel = ctx["org"][J48]["sel"]
        r = np.zeros(n, bool); r[held] = sel[held]; rows[world] = r; keep[world] = ctx
        for arm in ("rkbm", "rkm", "rkum"):
            z = np.load(CACHE / f"s1_{world}_{arm}.npz"); h = z["held"]
            T = {k: np.full(n, np.nan) for k in ("f", "r", "u")}
            T["f"][h] = t90_of(z["P48"].astype(float), y0[h]); T["r"][h] = t90_of(z["P48_off_r"].astype(float), y0[h]); T["u"][h] = t90_of(z["P48_off_u"].astype(float), y0[h])
            pred[(world, arm, "IR")] = T["r"] - T["f"]; pred[(world, arm, "ID")] = T["u"] - T["f"]
        dz = np.load(CACHE / f"s2_direct_{world}.npz")
        for m in ("AFT_burden", "GBM_burden"):
            eff = (dz[f"{m}_b0"] - dz[m])[J48 * n:(J48 + 1) * n]
            pred[(world, m, "IR")] = eff; pred[(world, m, "ID")] = eff
    models = ("rkbm", "rkm", "rkum", "AFT_burden", "GBM_burden")
    n = keep["N"]["n"]; w = keep["N"]["w"]; reg = keep["N"]["reg"]; fam = keep["N"]["fam"]
    E = {m: np.concatenate([np.abs(pred[(wd, m, i)] - tr[f"{wd}_{i}"]) for wd, i in CELLS]) for m in models}
    ok = np.concatenate([rows[wd] for wd, _ in CELLS]) & np.all([np.isfinite(v) for v in E.values()], 0)
    W6, R6, F6 = np.tile(w, 6), np.tile(reg, 6), np.tile(fam, 6)
    keys, g, counts = X.boot(R6, F6, ok)
    G = lambda a, b: X.gain(E[a], E[b], ok, W6, g, counts)  # noqa: E731
    pooled = {m: float(np.average(E[m][ok], weights=W6[ok])) for m in models}
    best = min(("AFT_burden", "GBM_burden"), key=lambda m: pooled[m])
    ga = G("rkbm", best); rd = "PASS" if ga[1] > 0 else "FAIL" if ga[2] < 0 else "TIE"
    cell = {}
    for c, (wd, i) in enumerate(CELLS):
        sub = np.zeros(6 * n, bool); sub[c * n:(c + 1) * n] = ok[c * n:(c + 1) * n]
        cell[f"{wd}_{i}"] = {"rows": int(sub.sum()), "true_mean_h": float(np.average(tr[f"{wd}_{i}"][rows[wd]], weights=w[rows[wd]])),
                             "pred_mean_h": {m: float(np.average(pred[(wd, m, i)][rows[wd]], weights=w[rows[wd]])) for m in models},
                             "err_h": {m: float(np.average(E[m][sub], weights=W6[sub])) for m in models}}
    res = {"design": "registered (notes/S2_INTERVENTION_SCOPE_20261215_ZH.md)", "pooled_err_h": pooled, "best_direct": best,
           "S2a": ga, "S2a_reading": rd, "S2b": {"RKbM_vs_RKM": G("rkbm", "rkm"), "RKbM_vs_RKuM": G("rkbm", "rkum")}, "cells": cell}
    (RES / "s2_intervention.json").write_text(json.dumps(res, indent=1) + "\n")
    print("pooled effect error (h):", {m: round(v, 3) for m, v in pooled.items()}, "| best direct", best)
    print("S2-a RKbM vs best direct: %+.1f%% [%+.1f, %+.1f] -> %s" % (100 * ga[0], 100 * ga[1], 100 * ga[2], rd))
    for k, v in cell.items():
        print(k, "true %.2f h" % v["true_mean_h"], {m: round(x, 2) for m, x in v["pred_mean_h"].items()})


# ---------------------------------------------------------------- S1-L readings (notes/S1L_LOSS_DIAGNOSTIC_SCOPE_20261216_ZH.md)
def score_loss():
    """Channel attribution of RKbF (the two-channel arm trained with MSE; criteria of S1-a), its attribution on the real
    XB split, and its S2 effect error against AFT_burden, the zero-effect predictor and RKbM. Run only after the four
    RKbF fits and exports."""
    import extrapolation as X
    from evidence import t90_of
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    res = {"design": "registered (notes/S1L_LOSS_DIAGNOSTIC_SCOPE_20261216_ZH.md)"}
    D, keep, rows = {}, {}, {}
    dev, held = S.xb_units("N")
    for world in "NCD":
        ctx = S.world_ctx(world); keep[world] = ctx
        D[world] = {a: S.channel_deltas(world, a, ctx, held) for a in ("rkbm", "rkbf")}
    dr = {w: D[w]["rkbf"][0] for w in "NCD"}; du = {w: D[w]["rkbf"][1] for w in "NCD"}
    a_C, a_D = dr["C"] >= 3 * du["C"], du["D"] >= 3 * dr["D"]
    a_N = max(dr["N"], du["N"]) <= 0.25 * min(dr["C"], du["D"])
    res["La"] = {"C_restoration_ge_3x": bool(a_C), "D_damage_ge_3x": bool(a_D), "N_both_small": bool(a_N), "PASS": bool(a_C and a_D and a_N), "dr": dr, "du": du}
    res["Lb"] = {"damage_share_D": {a: D["D"][a][1] / (D["D"][a][0] + D["D"][a][1]) for a in ("rkbm", "rkbf")}}
    ctx_r = S.world_ctx("real"); dev_r, held_r = S.xb_units("real"); rr = S.channel_deltas("real", "rkbf", ctx_r, held_r)
    lab = "restoration" if rr[0] >= 3 * rr[1] else "damage" if rr[1] >= 3 * rr[0] else "mixed"
    res["LR"] = {"restoration": rr[0], "damage": rr[1], "reading": lab,
                 "coefficients": {k: json.loads((S.RUNS / S.label_of("real", "rkbf") / "fold01" / "DONE.json").read_text()).get(k)
                                  for k in ("rest_kappa_l", "rest_kappa_b", "rest_damage_coef")}}
    tr = np.load(CACHE / "s2_truth.npz"); pred = {}
    for world in "NCD":
        ctx = keep[world]; n = ctx["n"]; y0 = ctx["org"][J48]["y0"]; sel = ctx["org"][J48]["sel"]
        r = np.zeros(n, bool); r[held] = sel[held]; rows[world] = r
        for arm in ("rkbm", "rkbf"):
            z = np.load(CACHE / f"s1_{world}_{arm}.npz"); h = z["held"]
            T = {k: np.full(n, np.nan) for k in ("f", "r", "u")}
            T["f"][h] = t90_of(z["P48"].astype(float), y0[h]); T["r"][h] = t90_of(z["P48_off_r"].astype(float), y0[h]); T["u"][h] = t90_of(z["P48_off_u"].astype(float), y0[h])
            pred[(world, arm, "IR")] = T["r"] - T["f"]; pred[(world, arm, "ID")] = T["u"] - T["f"]
        dz = np.load(CACHE / f"s2_direct_{world}.npz"); eff = (dz["AFT_burden_b0"] - dz["AFT_burden"])[J48 * n:(J48 + 1) * n]
        for i in ("IR", "ID"):
            pred[(world, "AFT_burden", i)] = eff; pred[(world, "zero", i)] = np.zeros(n)
    models = ("rkbf", "rkbm", "AFT_burden", "zero")
    n = keep["N"]["n"]; w = keep["N"]["w"]
    E = {m: np.concatenate([np.abs(pred[(wd, m, i)] - tr[f"{wd}_{i}"]) for wd, i in CELLS]) for m in models}
    ok = np.concatenate([rows[wd] for wd, _ in CELLS]) & np.all([np.isfinite(v) for v in E.values()], 0)
    W6, R6, F6 = np.tile(w, 6), np.tile(keep["N"]["reg"], 6), np.tile(keep["N"]["fam"], 6)
    keys, g, counts = X.boot(R6, F6, ok)
    res["LS2"] = {"pooled_err_h": {m: float(np.average(E[m][ok], weights=W6[ok])) for m in models},
                  "RKbF_vs": {b: X.gain(E["rkbf"], E[b], ok, W6, g, counts) for b in ("AFT_burden", "zero", "rkbm")},
                  "cells_pred_mean_h": {f"{wd}_{i}": float(np.average(pred[(wd, "rkbf", i)][rows[wd]], weights=w[rows[wd]])) for wd, i in CELLS}}
    (RES / "s1l_loss_diagnostic.json").write_text(json.dumps(res, indent=1) + "\n")
    print("L-a:", res["La"]); print("L-b:", res["Lb"]); print("L-R:", res["LR"])
    print("L-S2 pooled (h):", {m: round(v, 3) for m, v in res["LS2"]["pooled_err_h"].items()},
          {b: fmt(v) for b, v in res["LS2"]["RKbF_vs"].items()})
    print("L-S2 RKbF mean effect by cell (h):", {k: round(v, 2) for k, v in res["LS2"]["cells_pred_mean_h"].items()})


# ---------------------------------------------------------------- amendment 1: seeds 1-2 of RKbM
def score_seed(seed):
    """S2-a, S2-z (zero-effect predictor) and RKbM's channel attribution (S1-a, S1-R criteria) for one seed. Direct models
    are seed-free (s2_direct_<world>.npz). Run only after that seed's fits and exports."""
    import extrapolation as X
    from evidence import t90_of
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    tr = np.load(CACHE / "s2_truth.npz"); dev, held = S.xb_units("N")
    pred, rows, keep, D = {}, {}, {}, {}
    for world in "NCD":
        ctx = S.world_ctx(world); keep[world] = ctx; n = ctx["n"]; y0 = ctx["org"][J48]["y0"]; sel = ctx["org"][J48]["sel"]
        r = np.zeros(n, bool); r[held] = sel[held]; rows[world] = r
        D[world] = S.channel_deltas(world, "rkbm", ctx, held, seed)
        z = np.load(S.cache_of(world, "rkbm", seed)); h = z["held"]
        T = {k: np.full(n, np.nan) for k in ("f", "r", "u")}
        T["f"][h] = t90_of(z["P48"].astype(float), y0[h]); T["r"][h] = t90_of(z["P48_off_r"].astype(float), y0[h]); T["u"][h] = t90_of(z["P48_off_u"].astype(float), y0[h])
        pred[(world, "rkbm", "IR")] = T["r"] - T["f"]; pred[(world, "rkbm", "ID")] = T["u"] - T["f"]
        dz = np.load(CACHE / f"s2_direct_{world}.npz")
        for m in ("AFT_burden", "GBM_burden"):
            eff = (dz[f"{m}_b0"] - dz[m])[J48 * n:(J48 + 1) * n]
            pred[(world, m, "IR")] = eff; pred[(world, m, "ID")] = eff
        for i in ("IR", "ID"):
            pred[(world, "zero", i)] = np.zeros(n)
    models = ("rkbm", "AFT_burden", "GBM_burden", "zero")
    n = keep["N"]["n"]; w = keep["N"]["w"]
    E = {m: np.concatenate([np.abs(pred[(wd, m, i)] - tr[f"{wd}_{i}"]) for wd, i in CELLS]) for m in models}
    ok = np.concatenate([rows[wd] for wd, _ in CELLS]) & np.all([np.isfinite(v) for v in E.values()], 0)
    W6, R6, F6 = np.tile(w, 6), np.tile(keep["N"]["reg"], 6), np.tile(keep["N"]["fam"], 6)
    keys, g, counts = X.boot(R6, F6, ok)
    G = lambda a, b: X.gain(E[a], E[b], ok, W6, g, counts)  # noqa: E731
    pooled = {m: float(np.average(E[m][ok], weights=W6[ok])) for m in models}
    best = min(("AFT_burden", "GBM_burden"), key=lambda m: pooled[m])
    rd = lambda v: "PASS" if v[1] > 0 else "FAIL" if v[2] < 0 else "TIE"  # noqa: E731
    ga, gz = G("rkbm", best), G("rkbm", "zero")
    dr = {wd: D[wd][0] for wd in "NCD"}; du = {wd: D[wd][1] for wd in "NCD"}
    a_C, a_D = dr["C"] >= 3 * du["C"], du["D"] >= 3 * dr["D"]
    a_N = max(dr["N"], du["N"]) <= 0.25 * min(dr["C"], du["D"])
    ctx_r = S.world_ctx("real"); dev_r, held_r = S.xb_units("real"); rr = S.channel_deltas("real", "rkbm", ctx_r, held_r, seed)
    res = {"design": "registered (notes/S2_INTERVENTION_SCOPE_20261215_ZH.md, amendment 1)", "seed": int(seed),
           "pooled_err_h": pooled, "best_direct": best, "S2a": ga, "S2a_reading": rd(ga), "S2z": gz, "S2z_reading": rd(gz),
           "cells_pred_mean_h": {f"{wd}_{i}": float(np.average(pred[(wd, "rkbm", i)][rows[wd]], weights=w[rows[wd]])) for wd, i in CELLS},
           "S1a": {"C_restoration_ge_3x": bool(a_C), "D_damage_ge_3x": bool(a_D), "N_both_small": bool(a_N), "PASS": bool(a_C and a_D and a_N), "dr": dr, "du": du},
           "S1R": {"restoration": rr[0], "damage": rr[1], "attributed_to_restoration": bool(rr[0] >= 3 * rr[1]),
                   "coefficients": {k: json.loads((S.RUNS / S.label_of("real", "rkbm", seed) / "fold01" / "DONE.json").read_text()).get(k)
                                    for k in ("rest_kappa_l", "rest_kappa_b", "rest_damage_coef")}}}
    (RES / f"s2_seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"seed {seed} pooled effect error (h):", {m: round(v, 3) for m, v in pooled.items()}, "| best direct", best)
    print(f"S2-a: {fmt(ga)} -> {rd(ga)} | S2-z: {fmt(gz)} -> {rd(gz)}")
    print("RKbM mean effect by cell (h):", {k: round(v, 2) for k, v in res["cells_pred_mean_h"].items()})
    print("S1-a:", res["S1a"]); print("S1-R:", res["S1R"])


if __name__ == "__main__":
    {"truth": truth, "direct": direct, "score": score, "score_loss": score_loss, "score_seed": score_seed}[sys.argv[1]](*sys.argv[2:])
