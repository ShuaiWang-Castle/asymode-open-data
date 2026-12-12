"""NSCK (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): non-stationary congestion kernel. The ring weights of the
restoration kernel become functions of the receiving county's public context, kappa_k(z) = kappa_k exp(m_k(z)) (R2C: the
ring profile changes with county density), on AsymODE + RK (MED, L1 loss, trained at +48 h).
  python nsck.py smoke    -> shapes, the permuted null, paired initialisation, gradients (no target)
  python nsck.py screen   -> results/v1/info_ceiling/nsck_screen.json (seed 0)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds

NS = {"NSM": ("v1r48_nsm_s{}", "real"), "NSpM": ("v1r48_nspm_s{}", "perm")}
ARM = "W+Cin+RK+NS"


def rollout_ns(F0, label, d, n, mode, off=False, want=False):
    """Held-out rollout at origin d of an NSCK model trained at +48 h; want=True also returns the ring weights per unit."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_kctx(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), mode)
    P = np.full((n, 144), np.nan); kw = np.full((n, 3), np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        if off:                                     # E4: the modulation switched off (m = 0, the stationary ring weights)
            with torch.no_grad():
                e.model.rest.mod[2].weight.zero_(); e.model.rest.mod[2].bias.zero_()
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if want:
            with torch.no_grad():
                kw[held] = e.model.rest.ring_weights(torch.from_numpy(np.ascontiguousarray(Fe["kz"][held]))).numpy() * e.model.rest.B_SCALE
    return (P, kw) if want else P


def ns_t90(ctx, name, seed, off=False):
    lab, mode = NS[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    tag = lab + ("_off" if off else "")
    return np.concatenate([t90(ctx, tag, j, lambda d: rollout_ns(F0, lab, d, n, mode, off=off)) for j in range(4)])


# ---------------------------------------------------------------- smoke (no target)
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fk, Fp = screen.attach_kctx(F, "real"), screen.attach_kctx(F, "perm")
    pi = np.random.default_rng(screen.KCTX_SEED).permutation(len(Fk["kz"]))
    print("kz", Fk["kz"].shape, "| rows with all-zero context (no statics match)", int((np.abs(Fk["kz"]).sum(1) == 0).sum()),
          "| perm = rows permuted:", bool(np.array_equal(Fp["kz"], Fk["kz"][pi])), "| burden unchanged:", bool(np.array_equal(Fp["burden"], F["burden"])))
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_ns = G.Engine(Fk, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_ns.model.rest.open = True
    with torch.no_grad():                                         # equal, non-zero ring weights so the burden term is active
        for e_ in (e_rk, e_ns):
            e_.model.rest.theta_b.fill_(0.05); e_.model.rest.theta_l.fill_(0.02)
    a_, b_ = G.export(e_rk, F, dev[:256])["P"], G.export(e_ns, Fk, dev[:256])["P"]
    print(f"NSCK vs RK at initialisation (same seed, same kappa), max abs diff {float(np.nanmax(np.abs(a_ - b_))):.2e}")
    e = G.Engine(Fk, dev[:512], dev[512:640], 0, ARM); e.step = G.DOSE_WARMUP; t1 = time.time()
    for _ in range(5):
        loss = e.train_step()
    rk = e.model.rest
    print(f"after 5 steps: theta_b {rk.theta_b.detach().numpy().round(4).tolist()} | modulation output-layer norm {float(rk.mod[2].weight.norm()):.2e}",
          f"| loss finite {bool(np.isfinite(loss))} | {(time.time() - t1) / 5:.2f} s/step")
    with torch.no_grad():
        rk.theta_b.fill_(0.05)
    e.model.rest.open = True; e.model.train(); e.model.zero_grad(set_to_none=True)
    o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
    print("gradients with theta_b = 0.05:", {n_: (None if p.grad is None else f"{float(p.grad.abs().sum()):.2e}") for n_, p in rk.named_parameters()})
    out = G.export(e, Fk, dev[:64])
    print("P finite", bool(np.isfinite(out["P"]).all()))


# ---------------------------------------------------------------- screen (after training)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "NSM": ns_t90(ctx, "NSM", 0)}
    have_null = (ROOT / "runs" / "geo_weather_20260924" / NS["NSpM"][0].format(0) / "fold05" / "DONE.json").exists()
    if have_null:
        T["NSpM"] = ns_t90(ctx, "NSpM", 0)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b, sub=ok: {"weighted": ci(AE[a], AE[b], sub, ctx), "unweighted": ci(AE[a], AE[b], sub, ctx_u)}  # noqa: E731
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    heavy = ok & (bc == 2)
    res = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (NSCK, seed 0)", "rows": int(ok.sum()), "rows_heavy": int(heavy.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "K1_NSM_vs_RKM": both("NSM", "RKM"), "K1b_NSM_vs_RKM_heavy": both("NSM", "RKM", heavy),
           "vs_host": {a: both(a, "hostM") for a in ("NSM", "RKM")}}
    k1, k1b = res["K1_NSM_vs_RKM"]["weighted"], res["K1b_NSM_vs_RKM_heavy"]["weighted"]
    res["K1_pass"] = bool(k1[0] >= .05 and k1[1] > 0); res["K1b_pass"] = bool(k1b[0] >= .05 and k1b[1] > 0)
    if have_null:
        res["K2_NSM_vs_NSpM"] = both("NSM", "NSpM"); res["K2_pass"] = bool(res["K2_NSM_vs_NSpM"]["weighted"][1] > 0)
    res["K3"] = {b: {**both("NSM", b), "reading": lab(ci(AE["NSM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    res["by_burden_class"] = {nm: {"rows": int((ok & (bc == c)).sum()), **{k: mae(AE[k], ok & (bc == c), W) for k in T},
                                   "NSM_vs_RKM": ci(AE["NSM"], AE["RKM"], ok & (bc == c), ctx)} for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}
    # E5-type: the learned ring profile by county density tercile vs R2C on the independent sample (descriptive)
    import screen
    _, kw = rollout_ns(ctx["F0"], NS["NSM"][0].format(0), 48, ctx["n"], "real", want=True)
    kz = screen.attach_kctx(ctx["F0"], "real")["kz"][:, 1]                 # standardised log customer density
    terc = np.digitize(kz, np.quantile(kz, [1 / 3, 2 / 3]))
    res["learned_ring_weights_by_density_tercile"] = {nm: {"median_kappa": np.nanmedian(kw[terc == t], 0).round(3).tolist(),
                                                           "share_beyond_50km": float(np.nanmedian((kw[terc == t, 1] + kw[terc == t, 2]) / kw[terc == t].sum(1)))}
                                                      for t, nm in enumerate(("low", "mid", "high"))}
    print("rows", res["rows"], "| heavy (50-150 km ring >= 5%)", res["rows_heavy"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    print(f"  K1 NSM vs RKM: w {fmt(k1)} u {fmt(res['K1_NSM_vs_RKM']['unweighted'])} | pass {res['K1_pass']}")
    print(f"  K1b heavy: w {fmt(k1b)} | pass {res['K1b_pass']}")
    if have_null:
        print(f"  K2 NSM vs NSpM: w {fmt(res['K2_NSM_vs_NSpM']['weighted'])} | pass {res['K2_pass']}")
    for b, v in res["K3"].items():
        print(f"  K3 NSM vs {b}: w {fmt(v['weighted'])} -> {v['reading']}")
    for nm, v in res["by_burden_class"].items():
        print(f"  burden {nm}: rows {v['rows']} | NSM vs RKM {fmt(v['NSM_vs_RKM'])}")
    print("  learned ring weights by density tercile:", res["learned_ring_weights_by_density_tercile"])
    (RES / "nsck_screen.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "screen": screen_eval}[sys.argv[1]](*sys.argv[2:])
