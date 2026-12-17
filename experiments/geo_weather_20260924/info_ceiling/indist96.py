"""ID96 (notes/INDIST96_SCOPE_20261217_ZH.md, registered before any 96 h in-distribution prediction): the in-distribution
comparison (five event folds, storm-family cross-fitting) read with the 96 h window at +24 / +48 h.

    python indist96.py roll              RKM / RKpM / hostM seeds 0-2 (MED fold checkpoints) -> evidence_cache/id96_<arm>_s<seed>.npy
    python indist96.py direct [smoke]    AFT / LightGBM / LightGBM linear-tree, nested CV in each event fold -> evidence_cache/id96_<model>.npy
    python indist96.py dh [smoke]        DH / DHb (own process; LightGBM is imported, never trained)
    python indist96.py score             readings I1-I2 -> results/v1/info_ceiling/indist96.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from evidence import CACHE, ORIGINS, RES, ci, setup, t90_of
from window96 import (DH_HIDDEN, DH_STEPS, DH_WD, H, ORIG96, aft_fit_h, aft_predict_h, describe, dh_fit_h, dh_predict_h, features96,
                      gbm_h, obs96, t90_96)

ODE_ARMS = ("RKM", "RKpM", "hostM")
SEEDS = (0, 1, 2)
DIRECT = ("AFT_burden", "AFT_none", "GBM_burden", "GBM_none", "GBMlt_burden", "DH", "DHb")
MAIN = ("AFT_burden", "GBM_burden", "GBMlt_burden", "DHb")


def roll() -> None:
    from evidence import ODE
    from post_onset import transfer
    ctx = setup(); F0 = ctx["F0"]; n = ctx["n"]; CACHE.mkdir(exist_ok=True)
    for name in ODE_ARMS:
        lab, arm, bur, mode = ODE[name]
        for sd in SEEDS:
            f = CACHE / f"id96_{name}_s{sd}.npy"
            if f.exists():
                continue
            T = []
            for j, d in enumerate(ORIGINS):
                if d not in ORIG96:
                    T.append(np.full(n, np.nan)); continue
                P = transfer(F0, lab.format(sd), arm, bur, d, n, mode); y0 = ctx["org"][j]["y0"]
                ref = CACHE / f"{lab.format(sd)}_d{d}.npy"
                if ref.exists():
                    assert np.allclose(np.nan_to_num(t90_of(P, y0), nan=-1.0), np.nan_to_num(np.load(ref), nan=-1.0)), f"{name} s{sd} +{d}: 48 h not reproduced"
                    chk = "48 h reproduces the registered cache"
                else:
                    chk = "no 48 h cache to check"
                T.append(t90_96(P, y0)); print(f"{name} s{sd} +{d} h: 96 h rollout ({chk})", flush=True)
            np.save(f, np.concatenate(T))


def _loop(smoke, models):
    """Nested CV over the five event folds (outer) and four storm-family folds (inner), 96 h target."""
    from baselines import AFT_DISTS, AFT_LAMBDAS, GBM_GRID, GBM_ROUNDS, SETS, design, inner_splits, standardise
    from probe import folds
    ctx = setup(); n = ctx["n"]; W4 = ctx["W4"]; fam_u = ctx["fam"]
    To, SEL = obs96(ctx); blk = features96(ctx); U4 = np.tile(np.arange(n), 4)
    out = {m: np.full(4 * n, np.nan) for m in models}; chosen = {m: {} for m in models}
    for k, dev, held in (folds()[:1] if smoke else folds()):
        tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
        g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, k); g4 = g_u[U4]

        def inner(fn, X_):
            e0 = e1 = 0.0
            for gi in range(4):
                a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                pr = fn(X_[a], To[a], W4[a], X_[b])
                e0 += float(np.sum(W4[b] * np.abs(pr - To[b]))); e1 += float(W4[b].sum())
            return e0 / e1

        for c, sets in SETS.items():
            sets = sets[:1] if smoke else sets
            for tag, lin in (("GBM", False), ("GBMlt", True)):
                m = f"{tag}_{c}"
                if m not in models:
                    continue
                sc = {}
                for si, gs in enumerate(sets):
                    X_ = design(blk, gs)
                    for nl, md in (GBM_GRID[:1] if smoke else GBM_GRID):
                        err = {r: [0.0, 0.0] for r in GBM_ROUNDS}
                        for gi in range(4):
                            a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                            P = gbm_h(X_[a], To[a], W4[a], X_[b], nl, md, lin)
                            for r in GBM_ROUNDS:
                                err[r][0] += float(np.sum(W4[b] * np.abs(P[r] - To[b]))); err[r][1] += float(W4[b].sum())
                        for r in GBM_ROUNDS:
                            sc[(si, nl, md, r)] = err[r][0] / err[r][1]
                si, nl, md, r = min(sc, key=sc.get); X_ = design(blk, sets[si])
                out[m][te] = gbm_h(X_[tr_u], To[tr_u], W4[tr_u], X_[te], nl, md, lin)[r]
                chosen[m][f"fold{k}"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r}
            m = f"AFT_{c}"
            if m in models:
                sc = {}
                for si, gs in enumerate(sets):
                    X_ = design(blk, gs)
                    for dist in (AFT_DISTS[:1] if smoke else AFT_DISTS):
                        for lam in (AFT_LAMBDAS[:1] if smoke else AFT_LAMBDAS):
                            def fn(Xa_, Ta_, wa_, Xb_, dist=dist, lam=lam):
                                Xa2, Xb2 = standardise(Xa_, Xb_); p, _ = aft_fit_h(Xa2, Ta_, wa_, dist, lam)
                                return aft_predict_h(p, Xb2, dist)
                            sc[(si, dist, lam)] = inner(fn, X_)
                si, dist, lam = min(sc, key=sc.get); X_ = design(blk, sets[si])
                Xa, Xb = standardise(X_[tr_u], X_[te]); p, ok = aft_fit_h(Xa, To[tr_u], W4[tr_u], dist, lam)
                out[m][te] = aft_predict_h(p, Xb, dist)
                chosen[m][f"fold{k}"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "converged_final": ok}
            m = "DHb" if c == "burden" else "DH"
            if m in models:
                sc = {}
                for si, gs in enumerate(sets):
                    X_ = design(blk, gs)
                    for hd in (DH_HIDDEN[:1] if smoke else DH_HIDDEN):
                        for wd in (DH_WD[:1] if smoke else DH_WD):
                            def fn(Xa_, Ta_, wa_, Xb_, hd=hd, wd=wd):
                                Xa2, Xb2 = standardise(Xa_, Xb_)
                                return dh_predict_h(dh_fit_h(Xa2, Ta_, wa_, hd, wd, steps=5 if smoke else DH_STEPS), Xb2)
                            sc[(si, hd, wd)] = inner(fn, X_)
                si, hd, wd = min(sc, key=sc.get); X_ = design(blk, sets[si]); Xa, Xb = standardise(X_[tr_u], X_[te])
                out[m][te] = dh_predict_h(dh_fit_h(Xa, To[tr_u], W4[tr_u], hd, wd, steps=5 if smoke else DH_STEPS), Xb)
                chosen[m][f"fold{k}"] = {"inputs": "+".join(sets[si]), "hidden": hd, "weight_decay": wd}
        print(f"fold {k} done: " + "; ".join(f"{m} {chosen[m][f'fold{k}']}" for m in models), flush=True)
    return out, chosen


def direct(smoke: str = "") -> None:
    import lightgbm  # noqa: F401  (LightGBM before anything else; no torch in this process)
    smoke = smoke == "smoke"
    out, chosen = _loop(smoke, ("AFT_burden", "AFT_none", "GBM_burden", "GBM_none", "GBMlt_burden"))
    if smoke:
        print("smoke done (nothing saved)", flush=True); return
    for m, v in out.items():
        np.save(CACHE / f"id96_{m}.npy", v)
    (RES / "indist96_direct.json").write_text(json.dumps({"chosen": chosen}, indent=1) + "\n")
    print("direct done", flush=True)


def dh(smoke: str = "") -> None:
    import lightgbm  # noqa: F401  (import only, before torch, as ml_family_dh)
    import torch
    torch.set_num_threads(1)
    smoke = smoke == "smoke"
    out, chosen = _loop(smoke, ("DH", "DHb"))
    if smoke:
        print("smoke done (nothing saved)", flush=True); return
    for m, v in out.items():
        np.save(CACHE / f"id96_{m}.npy", v)
    (RES / "indist96_dh.json").write_text(json.dumps({"chosen": chosen}, indent=1) + "\n")
    print("dh done", flush=True)


def score() -> None:
    import extrapolation as X
    ctx = setup(); n = ctx["n"]; W = ctx["W4"]; To, SEL = obs96(ctx); ctx_u = dict(ctx, W4=np.ones_like(W))
    T = {f"{a}_s{sd}": np.load(CACHE / f"id96_{a}_s{sd}.npy") for a in ODE_ARMS for sd in SEEDS}
    for m in DIRECT:
        T[m] = np.load(CACHE / f"id96_{m}.npy")
    T["CAP97"] = np.full(4 * n, float(H + 1))
    ok = SEL & np.isfinite(To) & np.all([np.isfinite(v) for v in T.values()], 0)
    AE = {k: np.abs(v - To) for k, v in T.items()}
    for a in ODE_ARMS:
        AE[a] = np.mean([AE[f"{a}_s{sd}"] for sd in SEEDS], 0)
    i1 = {b: ci(AE["RKM"], AE[b], ok, ctx) for b in MAIN}
    i1_seed = {str(sd): {b: ci(AE[f"RKM_s{sd}"], AE[b], ok, ctx) for b in MAIN} for sd in SEEDS}
    stable = all(i1_seed[str(sd)][b][0] > 0 for sd in SEEDS for b in MAIN)
    better = [b for b in MAIN if i1[b][2] < 0]
    if all(i1[b][1] > 0 for b in MAIN) and stable:
        verdict = "ESTABLISHED: at 96 h in distribution RKM beats every tuned direct model with the same information"
    elif better:
        verdict = f"direct model more accurate: {better}"
    else:
        verdict = "tie" + ("" if stable or not all(i1[b][1] > 0 for b in MAIN) else " (intervals pass but a seed's point gain is not positive)")
    b4 = np.concatenate([X.rings(d)[:, 1] for d in ORIGINS]); bcl = np.digitize(b4, [0.05, 0.2178347110748291])
    subs = {"b<0.05": ok & (bcl == 0), "mid": ok & (bcl == 1), "above_xb_max": ok & (bcl == 2), "all": ok}
    cens = To >= H + 1
    wavg = lambda v, q: float(np.average(v[q], weights=W[q])) if q.any() else float("nan")  # noqa: E731
    P_mean = {a: np.mean([T[f"{a}_s{sd}"] for sd in SEEDS], 0) for a in ODE_ARMS}     # descriptive only (C-index, shares)
    arms = {**{a: P_mean[a] for a in ODE_ARMS}, **{m: T[m] for m in DIRECT}, "CAP97": T["CAP97"]}
    out = {"design": "registered ID96 (notes/INDIST96_SCOPE_20261217_ZH.md)", "rows": int(ok.sum()), "restored_rows": int((ok & ~cens).sum()),
           "I1": {"RKM_vs": i1, "per_seed": i1_seed, "seeds_all_positive": stable, "verdict": verdict,
                  "unweighted": {b: ci(AE["RKM"], AE[b], ok, ctx_u) for b in MAIN}},
           "I2": {"RKM_vs_RKpM": ci(AE["RKM"], AE["RKpM"], ok, ctx), "RKM_vs_hostM": ci(AE["RKM"], AE["hostM"], ok, ctx)},
           "mae_h": {k: {"w": wavg(AE[k], ok), "u": float(AE[k][ok].mean())} for k in list(ODE_ARMS) + list(DIRECT) + ["CAP97"]},
           "bins": {nm: {"rows": int(s.sum()), "observed_not_restored_96_w": wavg(cens.astype(float), s),
                         "mae_w": {k: wavg(AE[k], s) for k in list(ODE_ARMS) + list(DIRECT) + ["CAP97"]}} for nm, s in subs.items()},
           "describe_all": {k: describe(v, To, W, ok) for k, v in arms.items()},
           "restored_rows_gain": {b: ci(AE["RKM"], AE[b], ok & ~cens, ctx) for b in MAIN}}
    (RES / "indist96.json").write_text(json.dumps(out, indent=1) + "\n")
    f_ = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print(f"rows {out['rows']} ({out['restored_rows']} restored in 96 h)")
    for k, v in out["mae_h"].items():
        print(f"  {k:12s} MAE w {v['w']:6.2f} u {v['u']:6.2f}")
    print("I1:", {b: f_(v) for b, v in i1.items()}, "->", verdict)
    print("I1 per seed:", {sd: {b: f_(v) for b, v in r.items()} for sd, r in i1_seed.items()})
    print("I1 unweighted:", {b: f_(v) for b, v in out["I1"]["unweighted"].items()})
    print("I2:", {k: f_(v) for k, v in out["I2"].items()})
    print("restored rows:", {b: f_(v) for b, v in out["restored_rows_gain"].items()})
    for nm, d in out["bins"].items():
        print(f"  bin {nm}: {d['rows']} rows, not restored 96 h {d['observed_not_restored_96_w']:.2f} | " +
              ", ".join(f"{k} {v:.2f}" for k, v in d["mae_w"].items()))
    for k, m in out["describe_all"].items():
        print(f"  {k:12s} C {m['c_index']:.3f} | bal.acc 48 {m['bal_acc_48']:.2f} 96 {m['bal_acc_96']:.2f} | restored MAE {m['mae_restored_w']:.2f}")


if __name__ == "__main__":
    {"roll": lambda: roll(), "direct": lambda: direct(*_ARGS[1:]), "dh": lambda: dh(*_ARGS[1:]), "score": lambda: score()}[_ARGS[0]]()
