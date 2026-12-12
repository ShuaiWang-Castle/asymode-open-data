"""RF (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): residual-frailty restoration on panel D, N1 protocol.

The WS diagnostic found RKM's T90 error concentrated in stocks that are already partly restored at the origin (58% of
the weight; bias -7 h): what is left restores more slowly than the host predicts. RF slows the residual stock with a
gamma-frailty factor g = (y0 / m0)^theta at the origin, falling as it is worked down (asym_host.stock_path_frailty);
theta_i = 2 (c + v . z_i) from the regional burden rings; theta = 0 is RK exactly.

    python frailty.py smoke    shapes; theta = 0 equals RK; the gamma-frailty curve; paired initialisation; gradients
    python frailty.py screen   F1-F3 + descriptives on the seed-0 designs RFM / RFpM (after training)
    python frailty.py full     seeds 1-2 follow-up (E2 / E4 analogue / E6), only if F1 and F2 pass
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds

RF = {"RFM": ("v1r48_rfm_s{}", "real"), "RFpM": ("v1r48_rfpm_s{}", "perm")}
RFIN = "v1r48_rfinm_s{}"           # control (amendment 1): RF's information as plain recovery inputs of RKM
ARM = "W+Cin+RK+RF"


def rollout_rf(F0, label, d, n, mode, want_theta=False, v_zero=False):
    """Held-out rollout at origin d of an RF model trained at +48 h (real RK burden, frailty features at origin d)."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_rfrail(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d, mode)
    P = np.full((n, 144), np.nan); th = np.full(n, np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        if v_zero:                                  # E4 analogue: the regional part of the frailty off at inference
            with torch.no_grad():
                e.model.rfrail.v.zero_()
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if "theta_frail" in r:
            th[held] = r["theta_frail"].astype(float)
    return (P, th) if want_theta else P


def rollout_rfin(F0, label, d, n):
    """Held-out rollout at origin d of the control RFinM (arm W+Cin+RK, RF's information as plain recovery inputs)."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_rfrail_input(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d)
    P = np.full((n, 144), np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, "W+Cin+RK"); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        P[held] = G.export(e, Fe, held)["P"].astype(float)
    return P


def rfin_t90(ctx, seed):
    lab = RFIN.format(seed); F0, n = ctx["F0"], ctx["n"]
    return np.concatenate([t90(ctx, lab, j, lambda d: rollout_rfin(F0, lab, d, n)) for j in range(4)])


def rf_t90(ctx, name, seed, v_zero=False):
    lab, mode = RF[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    tag = lab + ("_v0" if v_zero else "")
    return np.concatenate([t90(ctx, tag, j, lambda d: rollout_rf(F0, lab, d, n, mode, v_zero=v_zero)) for j in range(4)])


def depletion(ctx):
    """y0 / m0 at each origin (m0 = the 72-h observed maximum before the origin, as attach_wshape), pooled (4n)."""
    F0, out = ctx["F0"], []
    for o in ctx["org"]:
        d = o["d"]; y, ob = F0["y_full"][:, d:d + 72].astype(float), F0["obs_full"][:, d:d + 72].astype(bool)
        with np.errstate(all="ignore"):
            m0 = np.nan_to_num(np.nanmax(np.where(ob, y, np.nan), 1), nan=0.0)
        out.append(np.where(m0 > 0, o["y0"] / np.maximum(m0, o["y0"]), 1.0))
    return np.concatenate(out)


# ---------------------------------------------------------------- smoke
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import stock_path_capacity, stock_path_frailty
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fr, Fp = screen.attach_rfrail(F, 48, "real"), screen.attach_rfrail(F, 48, "perm")
    Fw = screen.attach_wshape(F, 48, "real")
    print("fz", Fr["fz"].shape, "| equals the WS burden features:", bool(np.array_equal(Fr["fz"], Fw["wz"])), "| no wz key:", "wz" not in Fr,
          "| m0 as WS:", bool(np.array_equal(Fr["m0"], Fw["m0"])))
    print("perm differs:", bool((Fp["fz"] != Fr["fz"]).any()), "| same multiset:", bool(np.allclose(np.sort(Fp["fz"], 0), np.sort(Fr["fz"], 0))),
          "| m0 unchanged:", bool(np.array_equal(Fp["m0"], Fr["m0"])), "| RK burden unchanged:", bool(np.array_equal(Fp["burden"], F["burden"])))
    g = torch.Generator().manual_seed(0); B, T = 64, 144
    u, r = 0.05 * torch.rand(B, T, generator=g), 0.5 * torch.rand(B, T, generator=g); y = torch.rand(B, generator=g) * .5 + .01
    kl, kb = torch.tensor(2.0), 3.0 * torch.rand(B, generator=g); mm = y / torch.rand(B, generator=g).clamp(min=.2)
    dd = (stock_path_frailty(u, r, y, kl, kb, torch.zeros(B), mm) - stock_path_capacity(u, r, y, kl, kb)).abs().max()
    print(f"RF (theta = 0) vs capacity path, max abs diff {float(dd):.2e}")
    th = torch.linspace(0.0, 4.0, B); zero = torch.zeros(B, 1440)
    for dx in (0.1, 0.01, 0.001):                    # pure restoration of a residual at y0 / m0: Euler -> gamma-frailty survival
        n_ = int(round(1.44 / dx)) if dx < .1 else T
        pr = stock_path_frailty(zero[:, :n_], dx * torch.ones(B, n_), y, torch.tensor(0.0), torch.zeros(B), th, mm)
        ratio = (y / torch.maximum(mm, y)); e0 = torch.where(th > 0, torch.expm1(-th * torch.log(ratio)) / th.clamp(min=1e-9), -torch.log(ratio))
        E = e0[:, None] + dx * torch.arange(1, n_ + 1)[None, :]
        Sx = torch.where(th[:, None] > 0, (1 + th[:, None] * E) ** (-1 / th[:, None].clamp(min=1e-9)), torch.exp(-E))
        S0 = torch.where(th > 0, (1 + th * e0) ** (-1 / th.clamp(min=1e-9)), torch.exp(-e0))
        exact = y[:, None] * Sx / S0[:, None]
        print(f"pure restoration, step x = {dx}: max abs diff to the gamma-frailty curve {float(((pr - exact) / y[:, None]).abs().max()):.3f} (fraction of y0)")
    pr = stock_path_frailty(zero[:, :T], 0.1 * torch.ones(B, T), y, torch.tensor(0.0), torch.zeros(B), th, y)
    print(f"from the peak (y0 = m0), x = 0.1/h: remaining after 6 h / 24 h, theta = 0: {float(pr[0, 5] / y[0]):.3f} / {float(pr[0, 23] / y[0]):.3f};"
          f" theta = {float(th[-1]):.1f}: {float(pr[-1, 5] / y[-1]):.3f} / {float(pr[-1, 23] / y[-1]):.3f}")
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_rf = G.Engine(Fr, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_rf.model.rest.open = True
    a_, b_ = G.export(e_rk, F, dev[:256])["P"], G.export(e_rf, Fr, dev[:256])["P"]
    print(f"RF vs RK at initialisation (same seed), max abs diff {float(np.nanmax(np.abs(a_ - b_))):.2e}")
    e = G.Engine(Fr, dev[:512], dev[512:640], 0, ARM); e.step = G.DOSE_WARMUP
    for _ in range(5):
        loss = e.train_step()
    e.model.rest.open = True; e.model.train(); e.model.zero_grad(set_to_none=True)
    o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
    rf = e.model.rfrail
    print("gradients of the L1 loss: c", float(rf.c.grad), "| v", rf.v.grad.tolist(), "| loss finite", bool(np.isfinite(loss)),
          "| c, v after 5 steps", float(rf.c.detach()), rf.v.detach().tolist())
    out = G.export(e, Fr, dev[:64])
    print("P finite", bool(np.isfinite(out["P"]).all()), "| theta range", float(out["theta_frail"].min()), float(out["theta_frail"].max()))


# ---------------------------------------------------------------- screen (after training)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "RFM": rf_t90(ctx, "RFM", 0), "RFpM": rf_t90(ctx, "RFpM", 0)}
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (RF, F1-F3, seed 0)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "F1_RFM_vs_RKM": both("RFM", "RKM"), "F2_RFM_vs_RFpM": both("RFM", "RFpM"), "RFpM_vs_RKM": both("RFpM", "RKM"),
           "vs_host": {a: both(a, "hostM") for a in ("RFM", "RFpM", "RKM")}}
    f1, f2 = res["F1_RFM_vs_RKM"]["weighted"], res["F2_RFM_vs_RFpM"]["weighted"]
    res["F1_pass"] = bool(f1[0] >= .05 and f1[1] > 0); res["F2_pass"] = bool(f2[1] > 0)
    res["F3"] = {b: {**both("RFM", b), "reading": lab(ci(AE["RFM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    res["F3_RKM"] = {b: {**both("RKM", b), "reading": lab(ci(AE["RKM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    dc = np.digitize(depletion(ctx), [.5, .9])
    def cls(mask_of, names):
        out = {}
        for c, nm in enumerate(names):
            m = ok & mask_of(c)
            if m.any():
                out[nm] = {"rows": int(m.sum()), "weight_share": float(W[m].sum() / W[ok].sum()),
                           **{k: {"mae_w": mae(AE[k], m, W), "bias_w": float(np.average((T[k] - To)[m], weights=W[m]))} for k in T}}
        return out
    res["by_burden_class"] = cls(lambda c: bc == c, ("<0.5%", "0.5-5%", ">=5%"))
    res["by_depletion"] = cls(lambda c: dc == c, ("y0/m0 < 0.5", "0.5-0.9", ">= 0.9"))
    j48 = ORIGINS.index(48); F0, n = ctx["F0"], ctx["n"]
    _, th = rollout_rf(F0, "v1r48_rfm_s0", 48, n, "real", want_theta=True)
    sel = ctx["org"][j48]["sel"] & np.isfinite(th)
    b48 = np.nan_to_num(zb["rings"][:, c0 + 48 - 1, 1].astype(float)); c48 = np.digitize(b48, [.005, .05])
    dn = {nm: [json.loads((ROOT / "runs" / "geo_weather_20260924" / RF[nm][0].format(0) / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)]
          for nm in RF}
    res["frailty"] = {nm: {"c_by_fold": [d_["rfrail_c"] for d_ in v], "v_by_fold": [d_["rfrail_v"] for d_ in v],
                           "kappa_l_by_fold": [d_["rest_kappa_l"] for d_ in v], "kappa_b_by_fold": [d_["rest_kappa_b"] for d_ in v]}
                      for nm, v in dn.items()}
    res["frailty"]["RFM_theta_out_units_48"] = {"median": float(np.median(th[sel])),
                                                "median_by_burden_class": {nm: (float(np.median(th[sel & (c48 == c)])) if (sel & (c48 == c)).any() else None)
                                                                           for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    print(f"  F1 RFM vs RKM: w {fmt(f1)} u {fmt(res['F1_RFM_vs_RKM']['unweighted'])} | pass {res['F1_pass']}")
    print(f"  F2 RFM vs RFpM: w {fmt(f2)} u {fmt(res['F2_RFM_vs_RFpM']['unweighted'])} | pass {res['F2_pass']}")
    print(f"  RFpM vs RKM: w {fmt(res['RFpM_vs_RKM']['weighted'])} | vs hostM: " + ", ".join(f"{a} {fmt(v['weighted'])}" for a, v in res["vs_host"].items()))
    print("  F3 " + ", ".join(f"RFM vs {b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res["F3"].items())
          + " | RKM: " + ", ".join(f"{b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res["F3_RKM"].items()))
    for key in ("by_depletion", "by_burden_class"):
        for nm, v in res[key].items():
            print(f"  {nm} ({v['rows']}, w {v['weight_share']:.2f}): " + "; ".join(f"{k} {v[k]['mae_w']:.2f} ({v[k]['bias_w']:+.1f})" for k in T))
    print("  frailty:", json.dumps(res["frailty"]))
    (RES / "frailty_screen.json").write_text(json.dumps(res, indent=1) + "\n")



# ---------------------------------------------------------------- follow-up (only if F1 and F2 pass; registered with RF)
def rffull(*seeds: str) -> None:
    """Seeds 1-2 of RF (follow-up registered with RF, 2e02933): E2 (on each new seed, RFM vs RKM and vs RFpM), the E4
    analogue (v = 0 at inference: global frailty only, by burden class; the >= 5% class must gain), E6 (without the two
    most influential families, vs RFpM and vs RKM). `seeds` defaults to 1 2 (a run on seed 0 only tests the code path)."""
    from evidence import consistency, show
    SEEDS = tuple(seeds) or ("1", "2"); X, Xp = "RFM", "RFpM"
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    T = {}
    for sd in sorted(set(("0",) + SEEDS)):
        T[f"RKM_s{sd}"] = ode(ctx, "RKM", sd); T[f"hostM_s{sd}"] = ode(ctx, "hostM", sd)
        T[f"{X}_s{sd}"] = rf_t90(ctx, X, int(sd)); T[f"{Xp}_s{sd}"] = rf_t90(ctx, Xp, int(sd))
    for sd in SEEDS:
        T[f"{X}v0_s{sd}"] = rf_t90(ctx, X, int(sd), v_zero=True)
    for sd in sorted(set(("0",) + SEEDS)):            # amendment 1: plain-input control, every seed
        T[f"RFinM_s{sd}"] = rfin_t90(ctx, int(sd))
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    res = {"design": f"notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (RF follow-up + amendment 1, seeds {list(SEEDS)})", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(v, ok, W), "u": mae(v, ok, U)} for k, v in AE.items()}}
    e2 = {f"s{sd}": {f"{X}_vs_RKM": both(f"{X}_s{sd}", f"RKM_s{sd}"), f"{X}_vs_{Xp}": both(f"{X}_s{sd}", f"{Xp}_s{sd}"),
                     f"{X}_vs_hostM": both(f"{X}_s{sd}", f"hostM_s{sd}")} for sd in SEEDS}
    res["E2"] = e2; res["E2_pass"] = all(e2[f"s{sd}"][c]["weighted"][1] > 0 for sd in SEEDS for c in (f"{X}_vs_RKM", f"{X}_vs_{Xp}"))
    e4 = {}
    for sd in SEEDS:
        a, b = AE[f"{X}_s{sd}"], AE[f"{X}v0_s{sd}"]
        e4[f"s{sd}"] = {"units_by_class": [int((ok & (BC == c)).sum()) for c in range(3)],
                        "mae_on_h": [mae(a, ok & (BC == c), W) for c in range(3)], "mae_v0_h": [mae(b, ok & (BC == c), W) for c in range(3)],
                        "on_vs_v0": [ci(a, b, ok & (BC == c), ctx) for c in range(3)]}
    res["E4"] = e4; res["E4_pass"] = all(e4[f"s{sd}"]["on_vs_v0"][2][1] > 0 for sd in SEEDS)
    e6 = {f"s{sd}": consistency(AE[f"{X}_s{sd}"], AE[f"{Xp}_s{sd}"], ok, ctx) for sd in SEEDS}
    e6b = {f"s{sd}": consistency(AE[f"{X}_s{sd}"], AE[f"RKM_s{sd}"], ok, ctx) for sd in SEEDS}
    res["E6"] = e6; res["E6_base"] = e6b
    res["E6_pass"] = all(e[f"s{sd}"]["without_top2"]["RKF_vs_RKpF"][1] > 0 for e in (e6, e6b) for sd in SEEDS)
    res["established"] = bool(res["E2_pass"] and res["E4_pass"] and res["E6_pass"])
    S3 = sorted(set(("0",) + SEEDS))
    res["E3"] = {f"s{sd}": {f"{X}_vs_RFinM": both(f"{X}_s{sd}", f"RFinM_s{sd}"), "RFinM_vs_RKM": both(f"RFinM_s{sd}", f"RKM_s{sd}")} for sd in S3}
    res["E3_structure"] = all(res["E3"][f"s{sd}"][f"{X}_vs_RFinM"]["weighted"][1] > 0 for sd in SEEDS)
    for a_ in (X, Xp, "RKM", "hostM", "RFinM"):
        AE[f"{a_}_mean"] = np.mean([AE[f"{a_}_s{sd}"] for sd in S3], 0)
    res["seed_mean"] = {"seeds": S3, "mae_h": {a_: {"w": mae(AE[f"{a_}_mean"], ok, W), "u": mae(AE[f"{a_}_mean"], ok, U)} for a_ in (X, Xp, "RKM", "hostM", "RFinM")},
                        f"{X}_vs_RKM": both(f"{X}_mean", "RKM_mean"), f"{X}_vs_hostM": both(f"{X}_mean", "hostM_mean"), f"{X}_vs_RFinM": both(f"{X}_mean", "RFinM_mean"),
                        **{f"{X}_vs_{b}": both(f"{X}_mean", b) for b in ("GBM_burden", "AFT_burden")}}
    dn = {sd: [json.loads((ROOT / "runs" / "geo_weather_20260924" / RF[X][0].format(sd) / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)] for sd in SEEDS}
    res["frailty"] = {f"s{sd}": {"c_by_fold": [d_["rfrail_c"] for d_ in v], "v_by_fold": [d_["rfrail_v"] for d_ in v],
                                 "theta_median_held_by_fold": [d_["rfrail_theta_median_held"] for d_ in v]} for sd, v in dn.items()}
    print("rows", res["rows"]); print("MAE h (w/u):", {k: f"{v['w']:.2f}/{v['u']:.2f}" for k, v in res["mae_h"].items()})
    for sd in SEEDS:
        print(f"seed {sd}: E2 " + "; ".join(f"{c} w {fmt(v['weighted'])} u {fmt(v['unweighted'])}" for c, v in e2[f"s{sd}"].items()))
        print("   E4 on vs v = 0 by class: " + "; ".join(fmt(v) for v in e4[f"s{sd}"]["on_vs_v0"]))
        show(f"   E6 seed {sd} (vs {Xp})", e6[f"s{sd}"]); show(f"   E6 seed {sd} (vs RKM)", e6b[f"s{sd}"])
    print("seed mean:", json.dumps({k: v for k, v in res["seed_mean"].items() if k != "seeds"})[:900])
    for sd in S3:
        print(f"E3 seed {sd}: " + "; ".join(f"{c} w {fmt(v['weighted'])} u {fmt(v['unweighted'])}" for c, v in res["E3"][f"s{sd}"].items()))
    print("E2", res["E2_pass"], "E4", res["E4_pass"], "E6", res["E6_pass"], "-> established:", res["established"], "| E3 structure beyond the information:", res["E3_structure"])
    tag = "" if SEEDS == ("1", "2") else "_codepath_s" + "".join(SEEDS)
    (RES / f"frailty_full{tag}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "screen": screen_eval, "full": rffull}[sys.argv[1]](*sys.argv[2:])
