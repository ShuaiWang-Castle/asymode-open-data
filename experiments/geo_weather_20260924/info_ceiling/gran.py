"""GRAN (notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md): granular out-stock on panel D, N1 protocol.

    python gran.py smoke    shapes; the granular arm equals RK at initialisation (rho = 1); five training steps finite
    python gran.py direct   I1: LightGBM-L1 / AFT with the arrival and restoration-step block O vs permuted O vs the burden sets
    python gran.py screen   S1-S3 + descriptives on the seed-0 designs GSM / GinM (after training)
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds

# LightGBM is imported only in direct() (torch and LightGBM in one process crash on this machine: two OpenMP runtimes)
BURDEN_SETS = (("S", "B"), ("S", "B", "H"), ("S", "B", "H", "W"))          # = baselines.SETS["burden"]
SETS_O = {"onset": tuple(gs + ("O",) for gs in BURDEN_SETS), "onsetp": tuple(gs + ("Op",) for gs in BURDEN_SETS)}
GRAN = {"GSM": ("v1r48_gsm_s{}", "W+Cin+RK+GS", "real", None), "GinM": ("v1r48_ginm_s{}", "W+Cin+RK", None, "real"),
        "GSpM": ("v1r48_gspm_s{}", "W+Cin+RK+GS", "perm", None), "GinpM": ("v1r48_ginpm_s{}", "W+Cin+RK", None, "perm")}


def onset_pooled(ctx, mode):
    import screen
    return np.concatenate([screen.onset_block(ctx["F0"], "v1D", d, mode) for d in ORIGINS]).astype(float)


def rollout_gran(F0, label, arm, d, n, onset=None, onset_input=None, want_phi=False):
    """Held-out rollout at origin d of a GRAN model trained at +48 h (real burden, the onset block at origin d)."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real")
    if onset:
        Fe = screen.attach_onset(Fe, "v1D", d, onset)
    if onset_input:
        Fe = screen.attach_onset_input(Fe, "v1D", d, onset_input)
    P = np.full((n, 144), np.nan); phi = np.full(n, np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        r = G.export(e, Fe, held); P[held] = r["P"].astype(float)
        if "phi" in r:
            phi[held] = r["phi"].astype(float)
    return (P, phi) if want_phi else P


def gran_t90(ctx, name, seed):
    lab, arm, on, oi = GRAN[name]; lab = lab.format(seed); F0, n = ctx["F0"], ctx["n"]
    return np.concatenate([t90(ctx, lab, j, lambda d: rollout_gran(F0, lab, arm, d, n, on, oi)) for j in range(4)])


# ---------------------------------------------------------------- smoke
def smoke() -> None:
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import stock_path_capacity, stock_path_granular
    torch.set_num_threads(2)
    F = screen.attach_burden(screen.shift_origin(screen.load("v1D"), 48), "v1D", 48, "real")
    Fg = screen.attach_onset(F, "v1D", 48, "real"); Fi = screen.attach_onset_input(F, "v1D", 48, "real")
    z = Fg["onset"]; print("onset block", z.shape, "| finite", bool(np.isfinite(z).all()), "| range", float(z.min()), float(z.max()))
    act = Fg["y0"] >= .01; print("out >= 1% at +48 h:", int(act.sum()), "| with arrival features (J1 > 0 or D1 > 0):", int((act & ((z[:, 0] > 0) | (z[:, 6] > 0))).sum()))
    zp = screen.onset_block(F, "v1D", 48, "perm"); print("perm differs:", bool((zp != z).any()), "| same multiset:", bool(np.allclose(np.sort(zp, 0), np.sort(z, 0))))
    # the recursion: rho = 1 reproduces the capacity path for any phi
    g = torch.Generator().manual_seed(0); B, T = 64, 144
    u, r = 0.05 * torch.rand(B, T, generator=g), 0.5 * torch.rand(B, T, generator=g); y0 = torch.rand(B, generator=g)
    kl, kb = torch.tensor(2.0), 3.0 * torch.rand(B, generator=g); phi = torch.rand(B, generator=g)
    one = torch.tensor(1.0)
    d = (stock_path_granular(u, r, y0, kl, kb, phi, one, one) - stock_path_capacity(u, r, y0, kl, kb)).abs().max()
    print(f"granular (rho_c = rho_f = 1) vs capacity path, max abs diff {float(d):.2e}")
    dev = np.array(json.loads((ROOT / "experiments" / "geo_weather_20260924" / "splits_v1D.json").read_text())["event"]["1"]["dev"])
    eg, er, ei = (G.Engine(Fg, dev, None, 0, "W+Cin+RK+GS"), G.Engine(F, dev, None, 0, "W+Cin+RK"), G.Engine(Fi, dev, None, 0, "W+Cin+RK"))
    for e in (eg, er, ei):
        e.model.rest.open = True
    with torch.no_grad():
        pg, pr, pi = eg.model(eg.fit)["P"], er.model(er.fit)["P"], ei.model(ei.fit)["P"]
    print(f"at initialisation: GS vs RK max abs diff {float((pg - pr).abs().max()):.2e} | plain inputs vs RK {float((pi - pr).abs().max()):.2e}")
    G.LOSS = "l1"
    for name, e in (("GS", eg), ("GinM", ei)):
        e.step = 100                                     # past the warm-up: the kernel and the granular stock are open
        ls = [e.train_step() for _ in range(5)]
        print(name, "5 steps, losses finite:", bool(np.isfinite(ls).all()), [round(x, 6) for x in ls])
    gs = eg.model.gran
    rc, rf = gs.rates()
    print("after 5 steps: rho_c", float(rc), "| rho_f", float(rf), "| a", float(gs.a), "| |w|", float(gs.w.abs().sum()))


# ---------------------------------------------------------------- I1: direct models with the block O
def direct() -> None:
    import lightgbm  # noqa: F401
    from baselines import AFT_DISTS, AFT_LAMBDAS, GBM_GRID, GBM_ROUNDS, SETS, aft_fit, aft_predict, design, features, gbm_fit_predict, inner_splits, standardise
    assert tuple(SETS["burden"]) == BURDEN_SETS
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W4 = ctx["W4"]; fam_u = ctx["fam"]
    blk = features(ctx); blk["O"] = onset_pooled(ctx, "real"); blk["Op"] = onset_pooled(ctx, "perm"); U4 = np.tile(np.arange(n), 4)
    out = {f"{m}_{c}": np.full(4 * n, np.nan) for m in ("GBM", "AFT") for c in SETS_O}; chosen = {k: {} for k in out}
    for k, dev, held in folds():
        tr_u = np.isin(U4, dev) & SEL; te = np.isin(U4, held) & SEL
        g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, k); g4 = g_u[U4]
        for c, sets in SETS_O.items():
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
            best = min(sc, key=sc.get); si, nl, md, r = best; X = design(blk, sets[si])
            out[f"GBM_{c}"][te] = gbm_fit_predict(X[tr_u], To[tr_u], W4[tr_u], X[te], nl, md)[r]
            chosen[f"GBM_{c}"][f"fold{k}"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r, "inner_mae_w": sc[best]}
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
            best = min(sc, key=sc.get); si, dist, lam = best; X = design(blk, sets[si])
            Xa, Xb = standardise(X[tr_u], X[te]); p, ok = aft_fit(Xa, To[tr_u], W4[tr_u], dist, lam)
            out[f"AFT_{c}"][te] = aft_predict(p, Xb, dist)
            chosen[f"AFT_{c}"][f"fold{k}"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "inner_mae_w": sc[best], "converged_final": ok}
            print(f"fold {k} {c}: GBM {chosen[f'GBM_{c}'][f'fold{k}']['inputs']} | AFT {chosen[f'AFT_{c}'][f'fold{k}']['inputs']}", flush=True)
    for m, v in out.items():
        np.save(CACHE / f"base_{m}.npy", v)
    T = dict(out)
    for m in ("GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    ctx_u = dict(ctx, W4=np.ones_like(W4)); U = np.ones_like(W4)
    res = {"design": "notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md (GRAN, I1)", "rows": int(ok.sum()), "chosen": chosen,
           "mae_h": {k: {"w": mae(AE[k], ok, W4), "u": mae(AE[k], ok, U)} for k in AE}}
    for m in ("GBM", "AFT"):
        res[f"{m}_onset_vs_permuted"] = {"weighted": ci(AE[f"{m}_onset"], AE[f"{m}_onsetp"], ok, ctx), "unweighted": ci(AE[f"{m}_onset"], AE[f"{m}_onsetp"], ok, ctx_u)}
        res[f"{m}_onset_vs_burden"] = {"weighted": ci(AE[f"{m}_onset"], AE[f"{m}_burden"], ok, ctx), "unweighted": ci(AE[f"{m}_onset"], AE[f"{m}_burden"], ok, ctx_u)}
        res[f"I1_{m}"] = bool(res[f"{m}_onset_vs_permuted"]["weighted"][1] > 0)
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:12s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    for m in ("GBM", "AFT"):
        print(f"  {m}: with O vs permuted O w {fmt(res[f'{m}_onset_vs_permuted']['weighted'])} u {fmt(res[f'{m}_onset_vs_permuted']['unweighted'])}"
              f" | vs burden sets w {fmt(res[f'{m}_onset_vs_burden']['weighted'])} | I1: {res[f'I1_{m}']}")
    (RES / "gran_direct.json").write_text(json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------- S1-S3 (seed 0)
def screen_eval() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; ctx_u = dict(ctx, W4=np.ones_like(W)); U = np.ones_like(W)
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "GSM": gran_t90(ctx, "GSM", 0), "GinM": gran_t90(ctx, "GinM", 0)}
    for m in ("GBM_onset", "AFT_onset", "GBM_burden", "AFT_burden"):
        T[m] = np.load(CACHE / f"base_{m}.npy")
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    both = lambda a, b: {"weighted": ci(AE[a], AE[b], ok, ctx), "unweighted": ci(AE[a], AE[b], ok, ctx_u)}  # noqa: E731
    res = {"design": "notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md (GRAN, S1-S3, seed 0)", "rows": int(ok.sum()),
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE},
           "S1": {a: both(a, "RKM") for a in ("GSM", "GinM")}, "vs_host": {a: both(a, "hostM") for a in ("GSM", "GinM", "RKM")},
           "S2_GSM_vs_GinM": both("GSM", "GinM")}
    passed = {a: bool(v["weighted"][0] >= .05 and v["weighted"][1] > 0) for a, v in res["S1"].items()}
    res["S1_pass"] = passed
    surv = max((a for a in passed if passed[a]), key=lambda a: res["S1"][a]["weighted"][0], default=None)
    res["survivor"] = surv
    lab = lambda v: "model more accurate" if v[1] > 0 else ("direct model more accurate" if v[2] < 0 else "tie")  # noqa: E731
    for a in ("GSM", "GinM"):
        res[f"S3_{a}"] = {b: {**both(a, b), "reading": lab(ci(AE[a], AE[b], ok, ctx))} for b in ("GBM_onset", "AFT_onset")}
    # descriptives: bias, share predicted not restored in 48 h, by 50-150 km burden class
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.concatenate([np.digitize(np.nan_to_num(zb["rings"][:, c0 + d - 1, 1].astype(float)), [.005, .05]) for d in ORIGINS])
    res["by_burden_class"] = {}
    for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%")):
        m = ok & (bc == c)
        res["by_burden_class"][nm] = {"rows": int(m.sum()), "observed_not_restored": float(np.average(To[m] >= 49, weights=W[m])) if m.any() else None,
                                      **({k: {"mae_w": mae(AE[k], m, W), "bias_w": float(np.average((T[k] - To)[m], weights=W[m])),
                                              "pred_not_restored": float(np.average(T[k][m] >= 49, weights=W[m]))} for k in ("RKM", "GSM", "GinM", "AFT_onset", "GBM_onset")} if m.any() else {})}
    # the learned granular stock
    j48 = ORIGINS.index(48); F0, n = ctx["F0"], ctx["n"]
    P, phi = rollout_gran(F0, "v1r48_gsm_s0", "W+Cin+RK+GS", 48, n, "real", None, want_phi=True)
    import screen
    z = screen.onset_block(F0, "v1D", 48, "real"); sel = ctx["org"][j48]["sel"] & np.isfinite(phi)
    from scipy.stats import spearmanr
    b48 = np.nan_to_num(zb["rings"][:, c0 + 48 - 1, 1].astype(float))
    dn = [json.loads((ROOT / "runs" / "geo_weather_20260924" / "v1r48_gsm_s0" / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)]
    res["granular"] = {"rho_c_by_fold": [d_["gran_rho_c"] for d_ in dn], "rho_f_by_fold": [d_["gran_rho_f"] for d_ in dn], "a_by_fold": [d_["gran_a"] for d_ in dn],
                       "w_mean_over_folds": dict(zip(json.loads('["J1","J3","Ninc5","rise_h","rise_cens","start","D1","Ndec5","tpk_h","now","upd","J1_cty","J1_cty_missing"]'),
                                                     np.mean([d_["gran_w"] for d_ in dn], 0).tolist())),
                       "phi_mean_out_units_48": float(np.mean(phi[sel])), "spearman_phi_J1": float(spearmanr(phi[sel], z[sel, 0])[0]),
                       "spearman_phi_burden_50_150": float(spearmanr(phi[sel], b48[sel])[0])}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    for a in ("GSM", "GinM"):
        print(f"  S1 {a} vs RKM: w {fmt(res['S1'][a]['weighted'])} u {fmt(res['S1'][a]['unweighted'])} | pass {passed[a]}"
              f" | vs hostM w {fmt(res['vs_host'][a]['weighted'])} | S3 " + ", ".join(f"{b}: {v['reading']} {fmt(v['weighted'])}" for b, v in res[f"S3_{a}"].items()))
    print(f"  S2 GSM vs GinM: w {fmt(res['S2_GSM_vs_GinM']['weighted'])} | survivor: {surv}")
    print("  by burden class:", json.dumps(res["by_burden_class"])[:1500])
    print("  granular:", json.dumps(res["granular"]))
    (RES / "gran_screen.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "direct": direct, "screen": screen_eval}[sys.argv[1]]()
