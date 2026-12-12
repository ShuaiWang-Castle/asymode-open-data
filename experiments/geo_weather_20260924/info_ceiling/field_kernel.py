"""RRF (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): a latent restoration-speed field with a non-stationary deep
kernel, read by exact Gaussian conditioning from the neighbours' restoration progress before the origin, on the
restoration flow of AsymODE + RK (MED, L1 loss, trained at +48 h). (restoration_field.py is the older RF1 test.)
  python field_kernel.py smoke    -> shapes, the permuted null, exact-posterior check, paired initialisation, gradients
  python field_kernel.py screen   -> results/v1/info_ceiling/field_kernel_screen.json (seed 0)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds

FL = {"FLDM": ("v1r48_fldm_s{}", "real"), "FLDpM": ("v1r48_fldpm_s{}", "perm")}
ARM = "W+Cin+RK+FLD"


def rollout_fl(F0, label, d, n, mode, off=False, want=False):
    """Held-out rollout at origin d of an RRF model trained at +48 h (real RK burden; field observations at origin d)."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_field(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d, mode)
    P = np.full((n, 144), np.nan); mu = np.full(n, np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        if off:                                     # E4: the field switched off (beta = 0), everything else as trained
            with torch.no_grad():
                e.model.field.beta.zero_()
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if "field_mean" in r:
            mu[held] = r["field_mean"].astype(float)
    return (P, mu) if want else P


def fl_t90(ctx, name, seed, off=False):
    lab, mode = FL[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    tag = lab + ("_off" if off else "")
    return np.concatenate([t90(ctx, tag, j, lambda d: rollout_fl(F0, lab, d, n, mode, off=off)) for j in range(4)])


# ---------------------------------------------------------------- smoke (no target)
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import RestorationField
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    t0 = time.time(); Ff = screen.attach_field(F, 48, "real"); Fp = screen.attach_field(F, 48, "perm")
    nn_ = Ff["fm"].sum(1)
    print(f"attach {time.time() - t0:.0f} s | fD {Ff['fD'].shape} fy {Ff['fy'].shape} fzu {Ff['fzu'].shape} fzn {Ff['fzn'].shape}",
          f"| units with >= 1 eligible neighbour {float((nn_ > 0).mean()):.3f}, median count {float(np.median(nn_)):.0f}",
          f"| centroid distance vs stored {screen._FIELD_CACHE['dist_check_km']:.2f} km", flush=True)
    for d in ORIGINS:
        Fd_ = screen.attach_field(F, d, "real"); c = Fd_["fm"].sum(1)
        print(f"  origin +{d} h: covered {float((c > 0).mean()):.3f}, median neighbours {float(np.median(c)):.0f},",
              f"fy sd {float(Fd_['fy'][Fd_['fm'] > 0].std()):.2f}, fw median {float(np.median(Fd_['fw'][Fd_['fm'] > 0])):.2f}", flush=True)
    pi = np.random.default_rng(screen.FIELD_SEED).permutation(len(nn_))
    dc = Ff["fzu"].shape[1] - 3                                   # context columns; the last three = regional state of the county
    print("perm: neighbour blocks permuted:", all(np.array_equal(Fp[k], Ff[k][pi]) for k in ("fD", "fy", "fw", "fm")) and
          bool(np.array_equal(Fp["fzn"][..., :dc], Ff["fzn"][pi][..., :dc])),
          "| own context, own regional state and RK burden unchanged:", bool(np.array_equal(Fp["fzu"], Ff["fzu"]) and
          np.array_equal(Fp["fzn"][..., dc:], Ff["fzn"][..., dc:]) and np.array_equal(Fp["burden"], F["burden"])))
    rf = RestorationField(Ff["fzu"].shape[1])
    with torch.no_grad():
        rf.log_ell.fill_(float(np.log(80.0))); rf.log_s.fill_(-0.5)
        rf.amp[2].weight.normal_(0, 0.5)                          # a non-constant amplitude for the check
    idx = np.where(nn_ >= 5)[0][:6]
    tb = {k: torch.from_numpy(np.ascontiguousarray(Ff[k][idx])) for k in ("fD", "fy", "fw", "fm", "fzu", "fzn")}
    with torch.no_grad():
        mean, var = rf.posterior(tb["fD"], tb["fy"], tb["fw"], tb["fm"], tb["fzu"], tb["fzn"])
        a_all = rf.amplitude(torch.cat([tb["fzu"][:, None], tb["fzn"]], 1)).double().numpy()
    err = 0.0
    for r, i in enumerate(idx):
        L = int(Ff["fm"][i].sum()); D = Ff["fD"][i, :L + 1, :L + 1].astype(float); a = a_all[r, :L + 1]
        K = a[:, None] * a[None, :] * np.exp(-0.5 * (D / 80.0) ** 2)
        S = np.diag(np.exp(-1.0) / np.clip(Ff["fw"][i, :L].astype(float), 1e-3, None))
        A = K[1:, 1:] + S + 1e-6 * np.eye(L); kv = K[0, 1:]
        m_np = kv @ np.linalg.solve(A, Ff["fy"][i, :L].astype(float)); v_np = K[0, 0] - kv @ np.linalg.solve(A, kv)
        err = max(err, abs(m_np - float(mean[r])), abs(v_np - float(var[r])))
    print(f"exact posterior: batched masked Cholesky vs dense numpy, max abs diff {err:.2e} over {len(idx)} units",
          f"| posterior sd / prior sd {np.round(np.sqrt(var.numpy()) / a_all[:, 0], 2).tolist()}", flush=True)
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_fl = G.Engine(Ff, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_fl.model.rest.open = True
    a_, b_ = G.export(e_rk, F, dev[:256])["P"], G.export(e_fl, Ff, dev[:256])["P"]
    print(f"RRF vs RK at initialisation (same seed), max abs diff {float(np.nanmax(np.abs(a_ - b_))):.2e}", flush=True)
    e = G.Engine(Ff, dev[:512], dev[512:640], 0, ARM); e.step = G.DOSE_WARMUP
    t1 = time.time()
    for _ in range(5):
        loss = e.train_step()
    t_fl = (time.time() - t1) / 5
    e2 = G.Engine(F, dev[:512], dev[512:640], 0, "W+Cin+RK"); e2.step = G.DOSE_WARMUP; t1 = time.time()
    for _ in range(5):
        e2.train_step()
    t_rk = (time.time() - t1) / 5
    fl = e.model.field
    print(f"after 5 steps: beta {float(fl.beta.detach()):.4f} ell {float(torch.exp(fl.log_ell.detach())):.1f} km s {float(torch.exp(fl.log_s.detach())):.3f}",
          f"| loss finite {bool(np.isfinite(loss))} | s/step RRF {t_fl:.2f} vs RK {t_rk:.2f} (512 units)", flush=True)
    with torch.no_grad():
        fl.beta.fill_(0.5)
    e.model.rest.open = True; e.model.train(); e.model.zero_grad(set_to_none=True)
    o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
    g = {n_: (None if p.grad is None else float(p.grad.abs().sum())) for n_, p in fl.named_parameters()}
    print("gradients with beta = 0.5:", {k: (None if v is None else f"{v:.2e}") for k, v in g.items()})
    out = G.export(e, Ff, dev[:64])
    print("P finite", bool(np.isfinite(out["P"]).all()), "| field mean q10/50/90", np.round(np.quantile(out["field_mean"], [.1, .5, .9]), 3).tolist())


# ---------------------------------------------------------------- screen (after training)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "FLDM": fl_t90(ctx, "FLDM", 0)}
    have_null = (ROOT / "runs" / "geo_weather_20260924" / FL["FLDpM"][0].format(0) / "fold05" / "DONE.json").exists()
    if have_null:
        T["FLDpM"] = fl_t90(ctx, "FLDpM", 0)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    af = CACHE / "base_GBM_field_AF.npy"                      # R2N-F's direct model given the same field information
    if af.exists():
        T["GBM_field"] = np.load(af)
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    res = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (RRF, seed 0)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "F1_FLDM_vs_RKM": both("FLDM", "RKM"), "vs_host": {a: both(a, "hostM") for a in ("FLDM", "RKM")}}
    f1 = res["F1_FLDM_vs_RKM"]["weighted"]; res["F1_pass"] = bool(f1[0] >= .05 and f1[1] > 0)
    zb0 = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c00 = int(zb0["col_origin"])
    heavy = ok & np.concatenate([np.nan_to_num(zb0["rings"][:, c00 + d - 1, 1].astype(float)) >= .05 for d in ORIGINS])
    res["rows_heavy"] = int(heavy.sum())
    res["F1b_FLDM_vs_RKM_heavy"] = {"weighted": ci(AE["FLDM"], AE["RKM"], heavy, ctx), "unweighted": ci(AE["FLDM"], AE["RKM"], heavy, ctx_u)}
    f1b = res["F1b_FLDM_vs_RKM_heavy"]["weighted"]; res["F1b_pass"] = bool(f1b[0] >= .05 and f1b[1] > 0)
    if have_null:
        res["F2_FLDM_vs_FLDpM"] = both("FLDM", "FLDpM"); res["FLDpM_vs_RKM"] = both("FLDpM", "RKM")
        res["F2_pass"] = bool(res["F2_FLDM_vs_FLDpM"]["weighted"][1] > 0)
    res["F3"] = {b: {**both("FLDM", b), "reading": lab(ci(AE["FLDM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden", "GBM_field") if b in T}
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    from frailty import depletion
    dc = np.digitize(depletion(ctx), [.5, .9])

    def cls(mask_of, names):
        out = {}
        for c, nm in enumerate(names):
            m = ok & mask_of(c)
            if m.any():
                out[nm] = {"rows": int(m.sum()), "weight_share": float(W[m].sum() / W[ok].sum()),
                           **{k: {"mae_w": mae(AE[k], m, W)} for k in T}, "FLDM_vs_RKM": ci(AE["FLDM"], AE["RKM"], m, ctx)}
        return out
    res["by_depletion"] = cls(lambda c: dc == c, ("y0/m0 < 0.5", "0.5-0.9", ">= 0.9"))
    res["by_burden_class"] = cls(lambda c: bc == c, ("<0.5%", "0.5-5%", ">=5%"))
    og = np.repeat(np.arange(4), ctx["n"])
    res["by_origin"] = {f"+{d}h": {"rows": int((ok & (og == j)).sum()), "FLDM_vs_RKM": ci(AE["FLDM"], AE["RKM"], ok & (og == j), ctx)}
                        for j, d in enumerate(ORIGINS)}
    runs = {nm: ROOT / "runs" / "geo_weather_20260924" / FL[nm][0].format(0) for nm in FL}
    res["kernel"] = {nm: {kk: [json.loads((p / f"fold{k:02d}" / "DONE.json").read_text()).get(kk) for k in range(1, 6)]
                          for kk in ("field_beta", "field_ell_km", "field_s", "field_mean_held_q", "rest_kappa_l", "rest_kappa_b")}
                     for nm, p in runs.items() if (p / "fold05" / "DONE.json").exists()}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    print(f"  F1 FLDM vs RKM: w {fmt(f1)} u {fmt(res['F1_FLDM_vs_RKM']['unweighted'])} | pass {res['F1_pass']}")
    print(f"  F1b heavy ({res['rows_heavy']} rows): w {fmt(f1b)} u {fmt(res['F1b_FLDM_vs_RKM_heavy']['unweighted'])} | pass {res['F1b_pass']}")
    if have_null:
        print(f"  F2 FLDM vs FLDpM: w {fmt(res['F2_FLDM_vs_FLDpM']['weighted'])} | pass {res['F2_pass']}")
    for b, v in res["F3"].items():
        print(f"  F3 FLDM vs {b}: w {fmt(v['weighted'])} u {fmt(v['unweighted'])} -> {v['reading']}")
    for grp in ("by_depletion", "by_burden_class"):
        for nm, v in res[grp].items():
            print(f"  {grp} {nm}: rows {v['rows']} | FLDM vs RKM {fmt(v['FLDM_vs_RKM'])}")
    for nm, v in res["by_origin"].items():
        print(f"  origin {nm}: FLDM vs RKM {fmt(v['FLDM_vs_RKM'])}")
    for nm, v in res["kernel"].items():
        print(f"  {nm}: beta {np.round(v['field_beta'], 3).tolist()} ell {np.round(v['field_ell_km'], 0).tolist()} s {np.round(v['field_s'], 2).tolist()}")
    (RES / "field_kernel_screen.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "screen": screen_eval}[sys.argv[1]](*sys.argv[2:])
