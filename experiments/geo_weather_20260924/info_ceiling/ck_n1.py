"""CKN1 (notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md) -- NOT RUN: prepared for the case that HZK66 passed Q2 at
+12 h; it failed (d56a783), so this test was never registered or trained. Kept as the record of the N1 realisation
(smoke check passed: equal to RK at initialisation, 5.2e-8). Age-structured restoration on N1. Every outage cohort keeps
its own operational age; the cohort kernel is a 3-phase Coxian law in operational time whose restoration rates start at
the host's (mu = 1), on AsymODE + RK (MED, L1 loss, trained at +48 h). Pre-origin arrivals come from the 72 observed hours
before each origin (screen.attach_cohorts).
  python ck_n1.py smoke    -> shapes, the restart null, paired initialisation, gradients, timing (no target)
  python ck_n1.py screen   -> results/v1/info_ceiling/ck_n1_screen.json (seed 0)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds

MODE = "real"                     # HZK66 failed Q2 at +12 h (d56a783): this N1 test was never registered or trained
CK = {"CKM": ("v1r48_ckm_s{}", MODE), "CKoM": ("v1r48_ckom_s{}", "restartz" if MODE == "realz" else "restart"),
      "CKpM": ("v1r48_ckpm_s{}", "permz")}  # the clock null keeps the same context as CKM (structurally identical)
ARM = "W+Cin+RK+CK"


def rollout_ck(F0, label, d, n, mode, want=False):
    """Held-out rollout at origin d of a CK model trained at +48 h (arrivals rebuilt at d); want=True also returns the phase
    restoration rates mu (relative to the host's) per unit."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_cohorts(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d, mode)
    P = np.full((n, 144), np.nan); hz = np.full((n, 3), np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if want:
            with torch.no_grad():
                zc = torch.from_numpy(np.ascontiguousarray(Fe["cz"][held])) if "cz" in Fe else None
                mu, _ = e.model.cohort(zc); hz[held] = mu.expand(len(held), -1).numpy()
    return (P, hz) if want else P


def ck_t90(ctx, name, seed):
    lab, mode = CK[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    return np.concatenate([t90(ctx, lab, j, lambda d: rollout_ck(F0, lab, d, n, mode)) for j in range(4)])


def depletion_class(F0):
    """y0 / m0 at each evaluation origin (m0 the 72-h observed maximum before it), pooled over ORIGINS as t90's rows."""
    y, obs = F0["y_full"].astype(float), F0["obs_full"].astype(bool); out = []
    for d in ORIGINS:
        v = np.where(obs[:, d:d + 72], y[:, d:d + 72], np.nan)
        with np.errstate(all="ignore"):
            m0 = np.nan_to_num(np.nanmax(v, 1), nan=0.0)
        y0 = np.where(obs[:, 71 + d], y[:, 71 + d], 0.0)
        out.append(np.where(m0 > 0, y0 / np.maximum(m0, y0), 1.0))
    return np.digitize(np.concatenate(out), [.5, .9])


# ---------------------------------------------------------------- smoke (no target)
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fr, Fo, Fz, Fp = (screen.attach_cohorts(F, 48, m) for m in ("real", "restart", "realz", "permz"))
    pi = np.random.default_rng(screen.COHORT_SEED).permutation(len(Fz["cz"]))
    y0 = F["y0"].astype(float); out = y0 >= .01
    tot = Fr["pre_inc"].sum(1); age = (Fr["pre_inc"] * (np.arange(72)[::-1] + 0.5)).sum(1) / np.maximum(tot, 1e-12)
    print("pre_inc", Fr["pre_inc"].shape, "| restart keeps the totals, all in the last hour:",
          bool(np.allclose(Fo["pre_inc"].sum(1), tot) and (Fo["pre_inc"][:, :-1] == 0).all()),
          "| permz = rows permuted:", bool(np.array_equal(Fp["cz"], Fz["cz"][pi])), "| burden unchanged:", bool(np.array_equal(Fz["burden"], F["burden"])))
    print("units out at the origin (y0 >= 1%):", int(out.sum()), "| median arrival-weighted clock age of their outage (h):",
          round(float(np.median(age[out])), 1))
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    G.LOSS = "l1"
    e_rk = G.Engine(F, dev[:256], None, 0, "W+Cin+RK"); e_ck = G.Engine(Fr, dev[:256], None, 0, ARM)
    e_rk.model.rest.open = True; e_ck.model.rest.open = True
    with torch.no_grad():                                         # equal, non-zero kernel so the capacity terms are active
        for e_ in (e_rk, e_ck):
            e_.model.rest.theta_b.fill_(0.05); e_.model.rest.theta_l.fill_(0.02)
    a_, b_ = G.export(e_rk, F, dev[:256])["P"], G.export(e_ck, Fr, dev[:256])["P"]
    print(f"CK vs RK at initialisation (same seed, same kappa), max abs diff {float(np.nanmax(np.abs(a_ - b_))):.2e}")
    for Fm, nm in ((Fr, "real"), (Fz, "realz")):
        e = G.Engine(Fm, dev[:512], dev[512:640], 0, ARM); e.step = G.DOSE_WARMUP; t1 = time.time()
        for _ in range(3):
            loss = e.train_step()
        print(f"{nm}: 3 steps, {(time.time() - t1) / 3:.2f} s/step, loss finite {bool(np.isfinite(loss))} | a {e.model.cohort.a.detach().numpy().round(4).tolist()}")
        with torch.no_grad():
            e.model.cohort.a.copy_(torch.tensor([-1.0, 0.5, -1.5]))
        e.model.rest.open = True; e.model.train(); e.model.zero_grad(set_to_none=True)
        o = e.model(e.fit); G.trajectory_l1(o["P"], e.fit["y"], e.fit["m"]).backward()
        print("   gradients with mu = (0.37, 1.65, 0.22):", {n_: (None if p.grad is None else f"{float(p.grad.abs().sum()):.2e}") for n_, p in e.model.cohort.named_parameters()})
        print("   export finite:", bool(np.isfinite(G.export(e, Fm, dev[:64])["P"]).all()))


# ---------------------------------------------------------------- screen (after training)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "CKM": ck_t90(ctx, "CKM", 0), "CKoM": ck_t90(ctx, "CKoM", 0)}
    have_p = MODE == "realz" and (ROOT / "runs" / "geo_weather_20260924" / CK["CKpM"][0].format(0) / "fold05" / "DONE.json").exists()
    if have_p:
        T["CKpM"] = ck_t90(ctx, "CKpM", 0)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b, sub=ok: {"weighted": ci(AE[a], AE[b], sub, ctx), "unweighted": ci(AE[a], AE[b], sub, ctx_u)}  # noqa: E731
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    dc = depletion_class(ctx["F0"])
    res = {"design": "notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md (CKN1, seed 0)", "kernel_mode": MODE, "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "C1_CKM_vs_RKM": both("CKM", "RKM"), "C2_CKM_vs_CKoM": both("CKM", "CKoM"),
           "vs_host": {a: both(a, "hostM") for a in ("CKM", "CKoM", "RKM")}}
    c1, c2 = res["C1_CKM_vs_RKM"]["weighted"], res["C2_CKM_vs_CKoM"]["weighted"]
    res["C1_pass"] = bool(c1[1] > 0); res["C2_pass"] = bool(c2[1] > 0)
    if have_p:
        res["C2b_CKM_vs_CKpM"] = both("CKM", "CKpM")
    res["C3"] = {b: {**both("CKM", b), "reading": lab(ci(AE["CKM"], AE[b], ok, ctx))} for b in ("GBM_burden", "AFT_burden")}
    res["by_burden_class"] = {nm: {"rows": int((ok & (bc == c)).sum()), **{k: mae(AE[k], ok & (bc == c), W) for k in T},
                                   "CKM_vs_RKM": ci(AE["CKM"], AE["RKM"], ok & (bc == c), ctx)} for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}
    res["by_depletion_class"] = {nm: {"rows": int((ok & (dc == c)).sum()), **{k: mae(AE[k], ok & (dc == c), W) for k in T},
                                      "CKM_vs_RKM": ci(AE["CKM"], AE["RKM"], ok & (dc == c), ctx)} for c, nm in enumerate(("y0/m0<0.5", "0.5-0.9", ">=0.9"))}
    _, hz = rollout_ck(ctx["F0"], CK["CKM"][0].format(0), 48, ctx["n"], MODE, want=True)
    res["learned_phase_mu_q"] = [[float(np.nanquantile(hz[:, j], q)) for q in (.1, .5, .9)] for j in range(hz.shape[1])]
    print("rows", res["rows"], "| kernel mode", MODE)
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    print(f"  C1 CKM vs RKM: w {fmt(c1)} u {fmt(res['C1_CKM_vs_RKM']['unweighted'])} | pass {res['C1_pass']}")
    print(f"  C2 CKM vs CKoM (restart clock): w {fmt(c2)} | pass {res['C2_pass']}")
    if have_p:
        print(f"  C2b CKM vs CKpM (context permuted): w {fmt(res['C2b_CKM_vs_CKpM']['weighted'])}")
    for b, v in res["C3"].items():
        print(f"  C3 CKM vs {b}: w {fmt(v['weighted'])} -> {v['reading']}")
    for key in ("by_burden_class", "by_depletion_class"):
        for nm, v in res[key].items():
            print(f"  {nm}: rows {v['rows']} | CKM vs RKM {fmt(v['CKM_vs_RKM'])}")
    print("  learned phase restoration rates mu (q10/50/90 by phase):", res["learned_phase_mu_q"])
    (RES / "ck_n1_screen.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "screen": screen_eval}[sys.argv[1]](*sys.argv[2:])
