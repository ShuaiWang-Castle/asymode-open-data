"""WS (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): region-shaped restoration hazard on panel D, N1 protocol.

SHP (sample I) found that a two-parameter Weibull hazard per curve closes two thirds of the free-form models' advantage
and that its shape k is set by the regional burden, not by the county's own size. WS ports this into AsymODE: the
restoration of RK runs in operational time with a Weibull shape k_i = exp(a + w . z_i), z_i the regional burden at the
origin (asym_host.stock_path_weibull); k = 1 is RK.

    python weibull_shape.py smoke    shapes; k = 1 equals RK; the exact Weibull curve; paired initialisation; gradients
    python weibull_shape.py screen   W1-W3 + descriptives on the seed-0 designs WSM / WSpM (after training)
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds

# LightGBM is never imported here (torch and LightGBM in one process crash on this machine); the tuned direct models'
# predictions are read from the cache written by baselines.py
WS = {"WSM": ("v1r48_wsm_s{}", "real"), "WSpM": ("v1r48_wspm_s{}", "perm"),
      "WS2M": ("v1r48_ws2m_s{}", "realc"), "WS2pM": ("v1r48_ws2pm_s{}", "permc")}     # WS2: + county size in the shape
ARM = "W+Cin+RK+WS"


def rollout_ws(F0, label, d, n, mode, want_k=False, w_zero=False):
    """Held-out rollout at origin d of a WS model trained at +48 h (real RK burden, shape features at origin d)."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_wshape(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d, mode)
    P = np.full((n, 144), np.nan); kk = np.full(n, np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        if w_zero:                                  # E4 analogue: the regional (and size) terms of the shape off at inference
            with torch.no_grad():
                e.model.wshape.w.zero_()
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if "kshape" in r:
            kk[held] = r["kshape"].astype(float)
    return (P, kk) if want_k else P


def ws_t90(ctx, name, seed, w_zero=False):
    lab, mode = WS[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    tag = lab + ("_w0" if w_zero else "")
    return np.concatenate([t90(ctx, tag, j, lambda d: rollout_ws(F0, lab, d, n, mode, w_zero=w_zero)) for j in range(4)])


# ---------------------------------------------------------------- smoke
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import stock_path_capacity, stock_path_weibull
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fw = screen.attach_wshape(F, 48, "real"); Fp = screen.attach_wshape(F, 48, "perm")
    z, m0, y0 = Fw["wz"], Fw["m0"], Fw["y0"]
    print("wz", z.shape, "finite", bool(np.isfinite(z).all()), "range", float(z.min()), float(z.max()), "| m0 finite", bool(np.isfinite(m0).all()))
    obs = F["obs_full"][:, 71 + 48].astype(bool)
    print("m0 >= y0 where the origin hour is observed:", bool((m0[obs] >= y0[obs] - 1e-6).all()),
          "| out >= 1% at +48 h:", int((y0 >= .01).sum()), "| median y0/m0 there:", float(np.median(y0[y0 >= .01] / m0[y0 >= .01])))
    print("perm differs:", bool((Fp["wz"] != z).any()), "| same multiset:", bool(np.allclose(np.sort(Fp["wz"], 0), np.sort(z, 0))),
          "| m0 unchanged:", bool(np.array_equal(Fp["m0"], m0)), "| RK burden unchanged:", bool(np.array_equal(Fp["burden"], F["burden"])))
    # the recursion: k = 1 reproduces the capacity path; with no damage and no capacity terms it is the exact Weibull curve
    g = torch.Generator().manual_seed(0); B, T = 64, 144
    u, r = 0.05 * torch.rand(B, T, generator=g), 0.5 * torch.rand(B, T, generator=g); y = torch.rand(B, generator=g) * .5 + .01
    kl, kb = torch.tensor(2.0), 3.0 * torch.rand(B, generator=g); mm = y / torch.rand(B, generator=g).clamp(min=.2)
    dd = (stock_path_weibull(u, r, y, kl, kb, torch.ones(B), mm) - stock_path_capacity(u, r, y, kl, kb)).abs().max()
    print(f"Weibull (k = 1) vs capacity path, max abs diff {float(dd):.2e}")
    kk = torch.exp(torch.linspace(-1.5, 1.5, B)); zero = torch.zeros(B, 1440)
    for dx in (0.1, 0.01, 0.001):                    # pure restoration from the peak: the Euler path converges to the Weibull curve
        n_ = int(round(1.44 / dx)) if dx < .1 else T
        pw = stock_path_weibull(zero[:, :n_], dx * torch.ones(B, n_), y, torch.tensor(0.0), torch.zeros(B), kk, y)
        exact = y[:, None] * torch.exp(-(dx * torch.arange(1, n_ + 1)[None, :]) ** kk[:, None])
        print(f"pure restoration, step x = {dx}: max abs diff to y0 exp(-(sum x)^k) {float(((pw - exact) / y[:, None]).abs().max()):.3f} (as a fraction of y0)")
    pw = stock_path_weibull(zero[:, :T], 0.1 * torch.ones(B, T), y, torch.tensor(0.0), torch.zeros(B), kk, y)
    print(f"remaining fraction 6 h after the peak at x = 0.1 per hour, k = {float(kk[0]):.2f} / 1 / {float(kk[-1]):.2f}:"
          f" {float(pw[0, 5] / y[0]):.3f} / {float(pw[B // 2, 5] / y[B // 2]):.3f} (k = {float(kk[B // 2]):.2f}) / {float(pw[-1, 5] / y[-1]):.3f}")
    # paired initialisation: the WS arm and RK built with the same seed give the same rollout
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_ws = G.Engine(Fw, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_ws.model.rest.open = True
    a, b = G.export(e_rk, F, dev[:256])["P"], G.export(e_ws, Fw, dev[:256])["P"]
    print(f"WS vs RK at initialisation (same seed), max abs diff {float(np.nanmax(np.abs(a - b))):.2e}")
    e = G.Engine(Fw, dev[:512], dev[512:640], 0, ARM)
    e.step = G.DOSE_WARMUP                      # the restoration kernel (and with it WS) opens after the warm-up
    for _ in range(5):
        loss = e.train_step()
    e.model.rest.open = True
    e.model.train(); e.model.zero_grad(set_to_none=True)
    o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
    ws = e.model.wshape
    print("gradients of the L1 loss: a", float(ws.a.grad), "| w", ws.w.grad.tolist(), "| all finite",
          bool(all(torch.isfinite(p_.grad).all() for p_ in e.model.parameters() if p_.grad is not None)))
    out = G.export(e, Fw, dev[:64])
    print("five steps: loss finite", bool(np.isfinite(loss)), "| P finite", bool(np.isfinite(out["P"]).all()),
          "| a", float(ws.a.detach()), "| k range", float(out["kshape"].min()), float(out["kshape"].max()))


# ---------------------------------------------------------------- screen (after training)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "WSM": ws_t90(ctx, "WSM", 0), "WSpM": ws_t90(ctx, "WSpM", 0)}
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    res = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (WS, W1-W3, seed 0)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "W1_WSM_vs_RKM": both("WSM", "RKM"), "W2_WSM_vs_WSpM": both("WSM", "WSpM"),
           "WSpM_vs_RKM": both("WSpM", "RKM"), "vs_host": {a: both(a, "hostM") for a in ("WSM", "WSpM", "RKM")}}
    w1 = res["W1_WSM_vs_RKM"]["weighted"]; w2 = res["W2_WSM_vs_WSpM"]["weighted"]
    res["W1_pass"] = bool(w1[0] >= .05 and w1[1] > 0); res["W2_pass"] = bool(w2[1] > 0)
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res["W3"] = {b: {**both("WSM", b), "reading": lab(ci(AE["WSM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    res["W3_RKM"] = {b: {**both("RKM", b), "reading": lab(ci(AE["RKM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    # descriptives: bias, share predicted not restored in 48 h, by 50-150 km burden class
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    res["by_burden_class"] = {}
    for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%")):
        m = ok & (bc == c)
        res["by_burden_class"][nm] = {"rows": int(m.sum()), "observed_not_restored": float(np.average(To[m] >= 49, weights=W[m])) if m.any() else None,
                                      **({k: {"mae_w": mae(AE[k], m, W), "bias_w": float(np.average((T[k] - To)[m], weights=W[m])),
                                              "pred_not_restored": float(np.average(T[k][m] >= 49, weights=W[m]))} for k in T} if m.any() else {})}
    # the learned shape at +48 h (held-out units out >= 1%) against SHP's k by burden class on sample I
    j48 = ORIGINS.index(48); F0, n = ctx["F0"], ctx["n"]
    P, kk = rollout_ws(F0, "v1r48_wsm_s0", 48, n, "real", want_k=True)
    sel = ctx["org"][j48]["sel"] & np.isfinite(kk)
    from scipy.stats import spearmanr
    b48 = np.nan_to_num(zb["rings"][:, c0 + 48 - 1, 1].astype(float)); c48 = np.digitize(b48, [.005, .05])
    dn = {nm: [json.loads((ROOT / "runs" / "geo_weather_20260924" / WS[nm][0].format(0) / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)]
          for nm in ("WSM", "WSpM")}                   # (WS2's runs are read by screen2_eval)
    res["shape"] = {nm: {"a_by_fold": [d_["wshape_a"] for d_ in v], "w_by_fold": [d_["wshape_w"] for d_ in v],
                         "kappa_l_by_fold": [d_["rest_kappa_l"] for d_ in v], "kappa_b_by_fold": [d_["rest_kappa_b"] for d_ in v],
                         "k_median_held_by_fold": [d_["wshape_k_median_held"] for d_ in v]}
                    for nm, v in dn.items()}
    res["shape"]["WSM_k_out_units_48"] = {"median": float(np.median(kk[sel])), "q10": float(np.quantile(kk[sel], .1)), "q90": float(np.quantile(kk[sel], .9)),
                                          "median_by_burden_class": {nm: (float(np.median(kk[sel & (c48 == c)])) if (sel & (c48 == c)).any() else None)
                                                                     for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))},
                                          "spearman_k_burden_50_150": float(spearmanr(kk[sel], b48[sel])[0]),
                                          "SHP_sample_I_k_median_by_burden_class": {"<0.5%": 2.48, "0.5-5%": 0.94, ">=5%": 0.86}}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    print(f"  W1 WSM vs RKM: w {fmt(res['W1_WSM_vs_RKM']['weighted'])} u {fmt(res['W1_WSM_vs_RKM']['unweighted'])} | pass {res['W1_pass']}")
    print(f"  W2 WSM vs WSpM: w {fmt(res['W2_WSM_vs_WSpM']['weighted'])} u {fmt(res['W2_WSM_vs_WSpM']['unweighted'])} | pass {res['W2_pass']}")
    print(f"  WSpM vs RKM: w {fmt(res['WSpM_vs_RKM']['weighted'])} | vs hostM: " + ", ".join(f"{a} {fmt(v['weighted'])}" for a, v in res["vs_host"].items()))
    print("  W3 " + ", ".join(f"WSM vs {b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res["W3"].items())
          + " | RKM: " + ", ".join(f"{b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res["W3_RKM"].items()))
    print("  by burden class:", json.dumps(res["by_burden_class"])[:1500])
    print("  shape:", json.dumps(res["shape"]))
    (RES / "weibull_shape_screen.json").write_text(json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------- WS2 (county size in the shape)
def smoke2() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fw, Fc, Fp = screen.attach_wshape(F, 48, "real"), screen.attach_wshape(F, 48, "realc"), screen.attach_wshape(F, 48, "permc")
    print("wz real", Fw["wz"].shape, "| realc", Fc["wz"].shape, "| first 3 columns equal:", bool(np.array_equal(Fc["wz"][:, :3], Fw["wz"])),
          "| size column mean / sd", round(float(Fc["wz"][:, 3].mean()), 4), round(float(Fc["wz"][:, 3].std()), 4))
    print("permc: rows permuted together:", bool(np.allclose(np.sort(Fp["wz"].view([("", Fp["wz"].dtype)] * 4), 0).view(Fp["wz"].dtype).reshape(-1, 4),
                                                             np.sort(Fc["wz"].view([("", Fc["wz"].dtype)] * 4), 0).view(Fc["wz"].dtype).reshape(-1, 4))),
          "| differs:", bool((Fp["wz"] != Fc["wz"]).any()), "| m0 unchanged:", bool(np.array_equal(Fp["m0"], Fc["m0"])))
    rk_perm = screen.attach_wshape(F, 48, "perm")
    print("perm (WS) unchanged by the new modes:", bool(np.array_equal(rk_perm["wz"], Fw["wz"][np.random.default_rng(screen.WSHAPE_SEED).permutation(len(F["y0"]))])))
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_c = G.Engine(Fc, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_c.model.rest.open = True
    a_, b_ = G.export(e_rk, F, dev[:256])["P"], G.export(e_c, Fc, dev[:256])["P"]
    print(f"WS2 vs RK at initialisation (same seed), max abs diff {float(np.nanmax(np.abs(a_ - b_))):.2e} | w size", tuple(e_c.model.wshape.w.shape))
    e = G.Engine(Fc, dev[:512], dev[512:640], 0, ARM); e.step = G.DOSE_WARMUP
    for _ in range(5):
        loss = e.train_step()
    e.model.rest.open = True; e.model.train(); e.model.zero_grad(set_to_none=True)
    o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
    print("gradients: a", float(e.model.wshape.a.grad), "| w", e.model.wshape.w.grad.tolist(), "| loss finite", bool(np.isfinite(loss)))


def screen2_eval() -> None:
    """WS2 readings V1-V3 (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md) on seed 0, after its 10 folds."""
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0")}
    for nm in ("WSM", "WSpM", "WS2M", "WS2pM"):
        T[nm] = ws_t90(ctx, nm, 0)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (WS2, V1-V3, seed 0)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "V1_WS2M_vs_WSM": both("WS2M", "WSM"), "V2_WS2M_vs_WS2pM": both("WS2M", "WS2pM"), "V3_WS2M_vs_RKM": both("WS2M", "RKM"),
           "WS2M_vs_hostM": both("WS2M", "hostM"),
           "vs_direct": {b: {**both("WS2M", b), "reading": lab(ci(AE["WS2M"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}}
    v1, v2, v3 = (res[k]["weighted"] for k in ("V1_WS2M_vs_WSM", "V2_WS2M_vs_WS2pM", "V3_WS2M_vs_RKM"))
    res["V1_pass"], res["V2_pass"], res["V3_pass"] = bool(v1[1] > 0), bool(v2[1] > 0), bool(v3[0] >= .05 and v3[1] > 0)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    res["by_burden_class"] = {nm: {"rows": int((ok & (bc == c)).sum()),
                                   **{k: {"mae_w": mae(AE[k], ok & (bc == c), W), "bias_w": float(np.average((T[k] - To)[ok & (bc == c)], weights=W[ok & (bc == c)]))}
                                      for k in T}} for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%")) if (ok & (bc == c)).any()}
    dn = [json.loads((ROOT / "runs" / "geo_weather_20260924" / "v1r48_ws2m_s0" / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)]
    res["shape"] = {"a_by_fold": [d_["wshape_a"] for d_ in dn], "w_by_fold [g0, g1, g2, size]": [d_["wshape_w"] for d_ in dn],
                    "k_median_held_by_fold": [d_["wshape_k_median_held"] for d_ in dn]}
    j48 = ORIGINS.index(48); F0, n = ctx["F0"], ctx["n"]
    _, kk = rollout_ws(F0, "v1r48_ws2m_s0", 48, n, "realc", want_k=True)
    sel = ctx["org"][j48]["sel"] & np.isfinite(kk)
    from scipy.stats import spearmanr
    b48 = np.nan_to_num(zb["rings"][:, c0 + 48 - 1, 1].astype(float))
    res["shape"]["k_out_units_48"] = {"median": float(np.median(kk[sel])), "spearman_burden_50_150": float(spearmanr(kk[sel], b48[sel])[0]),
                                      "spearman_log_customers": float(spearmanr(kk[sel], np.log(F0["cust"][sel]))[0])}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    for k in ("V1_WS2M_vs_WSM", "V2_WS2M_vs_WS2pM", "V3_WS2M_vs_RKM", "WS2M_vs_hostM"):
        print(f"  {k}: w {fmt(res[k]['weighted'])} u {fmt(res[k]['unweighted'])}")
    print("  pass V1 / V2 / V3:", res["V1_pass"], res["V2_pass"], res["V3_pass"], "| vs direct:",
          ", ".join(f"{b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res["vs_direct"].items()))
    print("  shape:", json.dumps(res["shape"]))
    (RES / "weibull_shape2_screen.json").write_text(json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------- follow-up of the screen's winner on new seeds
def wsfull(arm: str = "WS", *seeds: str) -> None:
    """Seeds 1-2 of the winner of WS / WS2 (follow-up registered with WS, 698e993; winner rule d81d0f4): E2 (on each new
    seed, the arm vs RKM and vs its permuted-shape null), the E4 analogue (w = 0 at inference: global shape only, by
    burden class; the >= 5% class must gain), E6 (without the two most influential families, vs the null and vs RKM).
    `seeds` defaults to 1 2 (a run on seed 0 only tests the code path; it is not a reading)."""
    from evidence import consistency, show
    SEEDS = tuple(seeds) or ("1", "2"); X, Xp = f"{arm}M", f"{arm}pM"
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    BC = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    T = {}
    for sd in sorted(set(("0",) + SEEDS)):
        T[f"RKM_s{sd}"] = ode(ctx, "RKM", sd); T[f"hostM_s{sd}"] = ode(ctx, "hostM", sd)
        T[f"{X}_s{sd}"] = ws_t90(ctx, X, int(sd)); T[f"{Xp}_s{sd}"] = ws_t90(ctx, Xp, int(sd))
    for sd in SEEDS:
        T[f"{X}w0_s{sd}"] = ws_t90(ctx, X, int(sd), w_zero=True)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    res = {"design": f"notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (WS follow-up, arm {arm}, seeds {list(SEEDS)})", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(v, ok, W), "u": mae(v, ok, U)} for k, v in AE.items()}}
    e2 = {f"s{sd}": {f"{X}_vs_RKM": both(f"{X}_s{sd}", f"RKM_s{sd}"), f"{X}_vs_{Xp}": both(f"{X}_s{sd}", f"{Xp}_s{sd}"),
                     f"{X}_vs_hostM": both(f"{X}_s{sd}", f"hostM_s{sd}")} for sd in SEEDS}
    res["E2"] = e2; res["E2_pass"] = all(e2[f"s{sd}"][c]["weighted"][1] > 0 for sd in SEEDS for c in (f"{X}_vs_RKM", f"{X}_vs_{Xp}"))
    e4 = {}
    for sd in SEEDS:
        a, b = AE[f"{X}_s{sd}"], AE[f"{X}w0_s{sd}"]
        e4[f"s{sd}"] = {"units_by_class": [int((ok & (BC == c)).sum()) for c in range(3)],
                        "mae_on_h": [mae(a, ok & (BC == c), W) for c in range(3)], "mae_w0_h": [mae(b, ok & (BC == c), W) for c in range(3)],
                        "on_vs_w0": [ci(a, b, ok & (BC == c), ctx) for c in range(3)]}
    res["E4"] = e4; res["E4_pass"] = all(e4[f"s{sd}"]["on_vs_w0"][2][1] > 0 for sd in SEEDS)
    e6 = {f"s{sd}": consistency(AE[f"{X}_s{sd}"], AE[f"{Xp}_s{sd}"], ok, ctx) for sd in SEEDS}
    e6b = {f"s{sd}": consistency(AE[f"{X}_s{sd}"], AE[f"RKM_s{sd}"], ok, ctx) for sd in SEEDS}
    res["E6"] = e6; res["E6_base"] = e6b
    res["E6_pass"] = all(e[f"s{sd}"]["without_top2"]["RKF_vs_RKpF"][1] > 0 for e in (e6, e6b) for sd in SEEDS)
    res["established"] = bool(res["E2_pass"] and res["E4_pass"] and res["E6_pass"])
    S3 = sorted(set(("0",) + SEEDS))                  # the model on the seed mean (main table), descriptive
    for a_ in (X, Xp, "RKM", "hostM"):
        AE[f"{a_}_mean"] = np.mean([AE[f"{a_}_s{sd}"] for sd in S3], 0)
    res["seed_mean"] = {"seeds": S3, "mae_h": {a_: {"w": mae(AE[f"{a_}_mean"], ok, W), "u": mae(AE[f"{a_}_mean"], ok, U)} for a_ in (X, Xp, "RKM", "hostM")},
                        f"{X}_vs_RKM": both(f"{X}_mean", "RKM_mean"), f"{X}_vs_hostM": both(f"{X}_mean", "hostM_mean"),
                        **{f"{X}_vs_{b}": both(f"{X}_mean", b) for b in ("GBM_burden", "AFT_burden")}}
    dn = {sd: [json.loads((ROOT / "runs" / "geo_weather_20260924" / WS[X][0].format(sd) / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)] for sd in SEEDS}
    res["shape"] = {f"s{sd}": {"a_by_fold": [d_["wshape_a"] for d_ in v], "w_by_fold": [d_["wshape_w"] for d_ in v],
                               "k_median_held_by_fold": [d_["wshape_k_median_held"] for d_ in v]} for sd, v in dn.items()}
    print("rows", res["rows"]); print("MAE h (w/u):", {k: f"{v['w']:.2f}/{v['u']:.2f}" for k, v in res["mae_h"].items()})
    for sd in SEEDS:
        print(f"seed {sd}: E2 " + "; ".join(f"{c} w {fmt(v['weighted'])} u {fmt(v['unweighted'])}" for c, v in e2[f"s{sd}"].items()))
        print("   E4 on vs w = 0 by class: " + "; ".join(fmt(v) for v in e4[f"s{sd}"]["on_vs_w0"]))
        show(f"   E6 seed {sd} (vs {Xp})", e6[f"s{sd}"]); show(f"   E6 seed {sd} (vs RKM)", e6b[f"s{sd}"])
    print("seed mean:", json.dumps({k: v for k, v in res["seed_mean"].items() if k != "seeds"})[:900])
    print("E2", res["E2_pass"], "E4", res["E4_pass"], "E6", res["E6_pass"], "-> established:", res["established"])
    tag = "" if SEEDS == ("1", "2") else "_codepath_s" + "".join(SEEDS)
    (RES / f"weibull_shape_full_{arm}{tag}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "screen": screen_eval, "smoke2": smoke2, "screen2": screen2_eval, "full": wsfull}[sys.argv[1]](*sys.argv[2:])
