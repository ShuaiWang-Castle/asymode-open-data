"""DR (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): the residual present at the origin restores at the regional
kernel's rate times a factor fixed at its origin value, g = (y0 / m0)^theta (asym_host.stock_path_frailty with
progressive = False); new outages keep the kernel's rate; a stock at its peak (y0 = m0) follows the kernel exactly.
theta_i = 2 (c + v . z_i) from the burden rings; theta = 0 is RK. Null DRpM: the rows of (y0 / m0, z) permuted jointly.

    python depletion_rate.py smoke    shapes; theta = 0 and stocks at the peak equal RK; static factor; pairing; gradients
    python depletion_rate.py screen   D1-D3 + descriptives on the seed-0 designs DRM / DRpM (after training)
    python depletion_rate.py full     seeds 1-2 follow-up (E2 / E4 with theta = 0 / E6, E3 vs RFinM), only if D1 and D2 pass
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from frailty import depletion
from probe import folds

DR = {"DRM": ("v1r48_drm_s{}", "real"), "DRpM": ("v1r48_drpm_s{}", "perm")}
ARM = "W+Cin+RK+DR"


def rollout_dr(F0, label, d, n, mode, want_theta=False, v_zero=False, off=False):
    """Held-out rollout at origin d of a DR model trained at +48 h (real RK burden; DR features at origin d)."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_drate(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d, mode)
    P = np.full((n, 144), np.nan); th = np.full(n, np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        if v_zero or off:                           # v_zero: regional part of theta off; off: theta = 0 (E4, component off)
            with torch.no_grad():
                e.model.rfrail.v.zero_()
                if off:
                    e.model.rfrail.c.zero_()
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if "theta_frail" in r:
            th[held] = r["theta_frail"].astype(float)
    return (P, th) if want_theta else P


def dr_t90(ctx, name, seed, v_zero=False, off=False):
    lab, mode = DR[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    tag = lab + ("_off" if off else ("_v0" if v_zero else ""))
    return np.concatenate([t90(ctx, tag, j, lambda d: rollout_dr(F0, lab, d, n, mode, v_zero=v_zero, off=off)) for j in range(4)])


# ---------------------------------------------------------------- smoke
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import stock_path_capacity, stock_path_frailty
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fd, Fp, Fr = screen.attach_drate(F, 48, "real"), screen.attach_drate(F, 48, "perm"), screen.attach_rfrail(F, 48, "real")
    fr = Fd["fr"].astype(float)
    print("fz", Fd["fz"].shape, "fr", Fd["fr"].shape, "| fz equals RF's:", bool(np.array_equal(Fd["fz"], Fr["fz"])), "| m0 equals RF's:", bool(np.array_equal(Fd["m0"], Fr["m0"])),
          f"| fr in [{fr.min():.2e}, {fr.max():.2f}], share < 0.9: {(fr < .9).mean():.3f}")
    pi = np.random.default_rng(screen.DRATE_SEED).permutation(len(fr))
    print("perm: (fr, z) permuted jointly:", bool(np.array_equal(Fp["fr"], Fd["fr"][pi]) and np.array_equal(Fp["fz"], Fd["fz"][pi])),
          "| y0, m0, RK burden unchanged:", bool(np.array_equal(Fp["y0"], Fd["y0"]) and np.array_equal(Fp["m0"], Fd["m0"]) and np.array_equal(Fp["burden"], F["burden"])))
    g = torch.Generator().manual_seed(0); B, T = 64, 144
    u, r = 0.05 * torch.rand(B, T, generator=g), 0.5 * torch.rand(B, T, generator=g); y = torch.rand(B, generator=g) * .5 + .01
    kl, kb = torch.tensor(2.0), 3.0 * torch.rand(B, generator=g); mm = y / torch.rand(B, generator=g).clamp(min=.2)
    cap = stock_path_capacity(u, r, y, kl, kb)
    d0 = (stock_path_frailty(u, r, y, kl, kb, torch.zeros(B), mm, progressive=False) - cap).abs().max()
    dpk = (stock_path_frailty(u, r, y, kl, kb, torch.full((B,), 2.0), y, progressive=False) - cap).abs().max()
    print(f"DR theta = 0 vs capacity path {float(d0):.2e} | DR theta = 2 with the stock at its peak (y0 = m0) vs capacity path {float(dpk):.2e}")
    zero = torch.zeros(B, T); th = torch.full((B,), 1.0); ratio = torch.full((B,), 0.25)
    pr = stock_path_frailty(zero, 0.1 * torch.ones(B, T), y, torch.tensor(0.0), torch.zeros(B), th, y, progressive=False, ratio=ratio)
    print(f"pure restoration, x = 0.1/h, ratio 0.25, theta 1: remaining after 10 h {float(pr[0, 9] / y[0]):.3f} (static factor 0.25: (1 - 0.025)^10 = {(1 - .025) ** 10:.3f})")
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_dr = G.Engine(Fd, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_dr.model.rest.open = True
    a_, b_ = G.export(e_rk, F, dev[:256])["P"], G.export(e_dr, Fd, dev[:256])["P"]
    print(f"DR vs RK at initialisation (same seed), max abs diff {float(np.nanmax(np.abs(a_ - b_))):.2e} | progressive flag {e_dr.model.rfrail_progressive}")
    e = G.Engine(Fd, dev[:512], dev[512:640], 0, ARM); e.step = G.DOSE_WARMUP
    for _ in range(5):
        loss = e.train_step()
    e.model.rest.open = True; e.model.train(); e.model.zero_grad(set_to_none=True)
    o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
    rf = e.model.rfrail
    print("gradients of the L1 loss: c", float(rf.c.grad), "| v", rf.v.grad.tolist(), "| loss finite", bool(np.isfinite(loss)),
          "| c, v after 5 steps", float(rf.c.detach()), rf.v.detach().tolist())
    out = G.export(e, Fd, dev[:64])
    print("P finite", bool(np.isfinite(out["P"]).all()), "| theta range", float(out["theta_frail"].min()), float(out["theta_frail"].max()))


# ---------------------------------------------------------------- screen (after training)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "DRM": dr_t90(ctx, "DRM", 0), "DRpM": dr_t90(ctx, "DRpM", 0)}
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DR, D1-D3, seed 0)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "D1_DRM_vs_RKM": both("DRM", "RKM"), "D2_DRM_vs_DRpM": both("DRM", "DRpM"), "DRpM_vs_RKM": both("DRpM", "RKM"),
           "vs_host": {a: both(a, "hostM") for a in ("DRM", "DRpM", "RKM")}}
    d1, d2 = res["D1_DRM_vs_RKM"]["weighted"], res["D2_DRM_vs_DRpM"]["weighted"]
    res["D1_pass"] = bool(d1[0] >= .05 and d1[1] > 0); res["D2_pass"] = bool(d2[1] > 0)
    res["D3"] = {b: {**both("DRM", b), "reading": lab(ci(AE["DRM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    dc = np.digitize(depletion(ctx), [.5, .9])
    def cls(mask_of, names):
        out = {}
        for c, nm in enumerate(names):
            m = ok & mask_of(c)
            if m.any():
                out[nm] = {"rows": int(m.sum()), "weight_share": float(W[m].sum() / W[ok].sum()),
                           **{k: {"mae_w": mae(AE[k], m, W), "bias_w": float(np.average((T[k] - To)[m], weights=W[m]))} for k in T},
                           "DRM_vs_RKM": ci(AE["DRM"], AE["RKM"], m, ctx), "DRM_vs_AFT_burden": ci(AE["DRM"], AE["AFT_burden"], m, ctx)}
        return out
    res["by_depletion"] = cls(lambda c: dc == c, ("y0/m0 < 0.5", "0.5-0.9", ">= 0.9"))
    res["by_burden_class"] = cls(lambda c: bc == c, ("<0.5%", "0.5-5%", ">=5%"))
    j48 = ORIGINS.index(48); F0, n = ctx["F0"], ctx["n"]
    _, th = rollout_dr(F0, "v1r48_drm_s0", 48, n, "real", want_theta=True)
    sel = ctx["org"][j48]["sel"] & np.isfinite(th)
    b48 = np.nan_to_num(zb["rings"][:, c0 + 48 - 1, 1].astype(float)); c48 = np.digitize(b48, [.005, .05])
    dn = {nm: [json.loads((ROOT / "runs" / "geo_weather_20260924" / DR[nm][0].format(0) / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)]
          for nm in DR}
    res["theta"] = {nm: {"c_by_fold": [d_["rfrail_c"] for d_ in v], "v_by_fold": [d_["rfrail_v"] for d_ in v],
                         "kappa_l_by_fold": [d_["rest_kappa_l"] for d_ in v], "kappa_b_by_fold": [d_["rest_kappa_b"] for d_ in v]}
                    for nm, v in dn.items()}
    res["theta"]["DRM_theta_out_units_48"] = {"median": float(np.median(th[sel])),
                                              "median_by_burden_class": {nm: (float(np.median(th[sel & (c48 == c)])) if (sel & (c48 == c)).any() else None)
                                                                         for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    print(f"  D1 DRM vs RKM: w {fmt(d1)} u {fmt(res['D1_DRM_vs_RKM']['unweighted'])} | pass {res['D1_pass']}")
    print(f"  D2 DRM vs DRpM: w {fmt(d2)} u {fmt(res['D2_DRM_vs_DRpM']['unweighted'])} | pass {res['D2_pass']}")
    print(f"  DRpM vs RKM: w {fmt(res['DRpM_vs_RKM']['weighted'])} | vs hostM: " + ", ".join(f"{a} {fmt(v['weighted'])}" for a, v in res["vs_host"].items()))
    print("  D3 " + ", ".join(f"DRM vs {b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res["D3"].items()))
    for key in ("by_depletion", "by_burden_class"):
        for nm, v in res[key].items():
            print(f"  {nm} ({v['rows']}, w {v['weight_share']:.2f}): " + "; ".join(f"{k} {v[k]['mae_w']:.2f} ({v[k]['bias_w']:+.1f})" for k in T)
                  + f" | DRM vs RKM {fmt(v['DRM_vs_RKM'])}, vs AFT {fmt(v['DRM_vs_AFT_burden'])}")
    print("  theta:", json.dumps(res["theta"]))
    (RES / "depletion_rate_screen.json").write_text(json.dumps(res, indent=1) + "\n")



# ---------------------------------------------------------------- follow-up (only if D1 and D2 pass; registered with DR)
def drfull(*seeds: str) -> None:
    """Seeds 1-2 of DR (registered 03faa15): E2 (each new seed, DRM vs RKM and vs DRpM), E4 (theta = 0 at inference: the
    stocks mostly restored at the origin, y0 / m0 < 0.5, must lose on both seeds), E6 (without the two most influential
    families, vs DRpM and vs RKM); E3 vs the plain-input control RFinM (reported separately). `seeds` defaults to 1 2."""
    from evidence import consistency, show
    from frailty import rfin_t90
    SEEDS = tuple(seeds) or ("1", "2"); X, Xp = "DRM", "DRpM"
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    dc = np.digitize(depletion(ctx), [.5, .9])
    T = {}
    S3 = sorted(set(("0",) + SEEDS))
    for sd in S3:
        T[f"RKM_s{sd}"] = ode(ctx, "RKM", sd); T[f"hostM_s{sd}"] = ode(ctx, "hostM", sd)
        T[f"{X}_s{sd}"] = dr_t90(ctx, X, int(sd)); T[f"{Xp}_s{sd}"] = dr_t90(ctx, Xp, int(sd)); T[f"RFinM_s{sd}"] = rfin_t90(ctx, int(sd))
    for sd in SEEDS:
        T[f"{X}off_s{sd}"] = dr_t90(ctx, X, int(sd), off=True)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    res = {"design": f"notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DR follow-up, seeds {list(SEEDS)})", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(v, ok, W), "u": mae(v, ok, U)} for k, v in AE.items()}}
    e2 = {f"s{sd}": {f"{X}_vs_RKM": both(f"{X}_s{sd}", f"RKM_s{sd}"), f"{X}_vs_{Xp}": both(f"{X}_s{sd}", f"{Xp}_s{sd}"),
                     f"{X}_vs_hostM": both(f"{X}_s{sd}", f"hostM_s{sd}")} for sd in SEEDS}
    res["E2"] = e2; res["E2_pass"] = all(e2[f"s{sd}"][c]["weighted"][1] > 0 for sd in SEEDS for c in (f"{X}_vs_RKM", f"{X}_vs_{Xp}"))
    e4 = {}
    for sd in SEEDS:
        a, b = AE[f"{X}_s{sd}"], AE[f"{X}off_s{sd}"]
        e4[f"s{sd}"] = {"units_by_depletion_class": [int((ok & (dc == c)).sum()) for c in range(3)],
                        "mae_on_h": [mae(a, ok & (dc == c), W) for c in range(3)], "mae_off_h": [mae(b, ok & (dc == c), W) for c in range(3)],
                        "on_vs_off": [ci(a, b, ok & (dc == c), ctx) for c in range(3)]}
    res["E4"] = e4; res["E4_pass"] = all(e4[f"s{sd}"]["on_vs_off"][0][1] > 0 for sd in SEEDS)
    e6 = {f"s{sd}": consistency(AE[f"{X}_s{sd}"], AE[f"{Xp}_s{sd}"], ok, ctx) for sd in SEEDS}
    e6b = {f"s{sd}": consistency(AE[f"{X}_s{sd}"], AE[f"RKM_s{sd}"], ok, ctx) for sd in SEEDS}
    res["E6"] = e6; res["E6_base"] = e6b
    res["E6_pass"] = all(e[f"s{sd}"]["without_top2"]["RKF_vs_RKpF"][1] > 0 for e in (e6, e6b) for sd in SEEDS)
    res["established"] = bool(res["E2_pass"] and res["E4_pass"] and res["E6_pass"])
    res["E3"] = {f"s{sd}": {f"{X}_vs_RFinM": both(f"{X}_s{sd}", f"RFinM_s{sd}"), "RFinM_vs_RKM": both(f"RFinM_s{sd}", f"RKM_s{sd}")} for sd in S3}
    res["E3_structure"] = all(res["E3"][f"s{sd}"][f"{X}_vs_RFinM"]["weighted"][1] > 0 for sd in SEEDS)
    for a_ in (X, Xp, "RKM", "hostM", "RFinM"):
        AE[f"{a_}_mean"] = np.mean([AE[f"{a_}_s{sd}"] for sd in S3], 0)
    res["seed_mean"] = {"seeds": S3, "mae_h": {a_: {"w": mae(AE[f"{a_}_mean"], ok, W), "u": mae(AE[f"{a_}_mean"], ok, U)} for a_ in (X, Xp, "RKM", "hostM", "RFinM")},
                        f"{X}_vs_RKM": both(f"{X}_mean", "RKM_mean"), f"{X}_vs_hostM": both(f"{X}_mean", "hostM_mean"), f"{X}_vs_RFinM": both(f"{X}_mean", "RFinM_mean"),
                        **{f"{X}_vs_{b}": both(f"{X}_mean", b) for b in ("GBM_burden", "AFT_burden")},
                        "by_depletion": {nm: {f"{X}_vs_{b}": ci(AE[f"{X}_mean"], AE[b], ok & (dc == c), ctx) for b in ("RKM_mean", "GBM_burden", "AFT_burden")}
                                         for c, nm in enumerate(("y0/m0 < 0.5", "0.5-0.9", ">= 0.9"))}}
    dn = {sd: [json.loads((ROOT / "runs" / "geo_weather_20260924" / DR[X][0].format(sd) / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)] for sd in SEEDS}
    res["theta"] = {f"s{sd}": {"c_by_fold": [d_["rfrail_c"] for d_ in v], "v_by_fold": [d_["rfrail_v"] for d_ in v],
                               "theta_median_held_by_fold": [d_["rfrail_theta_median_held"] for d_ in v]} for sd, v in dn.items()}
    print("rows", res["rows"]); print("MAE h (w/u):", {k: f"{v['w']:.2f}/{v['u']:.2f}" for k, v in res["mae_h"].items()})
    for sd in SEEDS:
        print(f"seed {sd}: E2 " + "; ".join(f"{c} w {fmt(v['weighted'])} u {fmt(v['unweighted'])}" for c, v in e2[f"s{sd}"].items()))
        print("   E4 on vs theta = 0 by depletion class: " + "; ".join(fmt(v) for v in e4[f"s{sd}"]["on_vs_off"]))
        show(f"   E6 seed {sd} (vs {Xp})", e6[f"s{sd}"]); show(f"   E6 seed {sd} (vs RKM)", e6b[f"s{sd}"])
    for sd in S3:
        print(f"E3 seed {sd}: " + "; ".join(f"{c} w {fmt(v['weighted'])}" for c, v in res["E3"][f"s{sd}"].items()))
    print("seed mean:", json.dumps({k: v for k, v in res["seed_mean"].items() if k != "seeds"})[:1200])
    print("E2", res["E2_pass"], "E4", res["E4_pass"], "E6", res["E6_pass"], "-> established:", res["established"], "| E3 structure beyond the information:", res["E3_structure"])
    tag = "" if SEEDS == ("1", "2") else "_codepath_s" + "".join(SEEDS)
    (RES / f"depletion_rate_full{tag}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "screen": screen_eval, "full": drfull}[sys.argv[1]](*sys.argv[2:])
