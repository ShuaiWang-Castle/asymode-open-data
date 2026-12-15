"""XB: storms whose regional burden lies beyond the training range (notes/EXTREME_EXTRAPOLATION_SCOPE_20261215_ZH.md,
registered before any model was trained on the split). Public panel D, N1 protocol: models trained at +48 h and
transferred to +24/+48/+72/+96 h; county-events out (>= 1%) at the origin with an observation in the first 48 h; 90%
restoration time within the first 48 h (49 = not reached); pooled over the four origins.

    python extrapolation.py split     hold-out rule on inputs only -> ../splits_v1D_xb.json
    python extrapolation.py direct    tuned LightGBM-L1 and AFT, nested CV inside the training families -> evidence_cache/xb_<model>.npy
    python extrapolation.py roll      held-out rollouts of the ODE arms at the four origins -> evidence_cache/xb_<arm>_d<origin>.npz
    python extrapolation.py score     readings X1-X3 and the descriptive tables -> results/v1/info_ceiling/extrapolation_xb.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evidence import BCUTS, CACHE, ORIGINS, RUNS, fmt, mae, pooled_obs, setup, t90_of, tables
from post_onset import SIZE_BINS
from probe import B, BOOT_SEED, EXP, REGIMES, RES, ROOT

RULE = 0.25                        # a family is held out if its 50-150 km burden exceeds this at any county-event and origin
SPLIT = "splits_v1D_xb.json"
ARMS = {"hostM": ("v1xb_hostm_s0", "W+Cin", None), "RKM": ("v1xb_rkm_s0", "W+Cin+RK", "real"),
        "RKpM": ("v1xb_rkpm_s0", "W+Cin+RK", "perm"), "RKuM": ("v1xb_rkum_s0", "W+Cin+RKu", "real")}
CV = {"hostM": "v1r48_hostm_s0", "RKM": "v1r48_rkm_s0"}      # the same arms from the five event folds (extrapolation penalty)
DIRECT = ("GBM_burden", "AFT_burden", "GBM_none", "AFT_none")
MAIN = ("GBM_burden", "AFT_burden", "EMPb")
INNER_K = 0                        # seed offset of the inner family folds (baselines.inner_splits)


def rings(d):
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz")
    return np.nan_to_num(zb["rings"][:, int(zb["col_origin"]) + d - 1, :].astype(float))


def split() -> None:
    from probe import load_static
    fam = load_static()["family"].astype(str); n = len(fam)
    bmax = np.max([rings(d)[:, 1] for d in ORIGINS], 0)
    fmax = {f: float(bmax[fam == f].max()) for f in np.unique(fam)}
    ho = sorted(f for f, v in fmax.items() if v > RULE)
    outer, dev = np.where(np.isin(fam, ho))[0], np.where(~np.isin(fam, ho))[0]
    sp = {"n_units": n, "rule": f"family held out if its 50-150 km burden in the hour before the origin exceeds {RULE} at any "
                                f"county-event and any of the origins {list(ORIGINS)} (inputs only)",
          "held_out_families": ho, "family_max": {f: fmax[f] for f in ho}, "next_family_max": max(v for v in fmax.values() if v <= RULE),
          "xb": {"1": {"dev": dev.tolist(), "outer": outer.tolist()}}}
    (EXP / SPLIT).write_text(json.dumps(sp) + "\n")
    print(f"held out {len(ho)} families, {len(outer)} county-events; training {len(dev)}; next family max {sp['next_family_max']:.3f}")


def xb_split():
    sp = json.loads((EXP / SPLIT).read_text())
    return np.array(sp["xb"]["1"]["dev"]), np.array(sp["xb"]["1"]["outer"])


# ---------------------------------------------------------------- tuned direct models (as baselines.fit, one outer split)
def direct() -> None:
    import lightgbm  # noqa: F401  (must load before torch, as baselines.py)
    from baselines import (AFT_DISTS, AFT_LAMBDAS, GBM_GRID, GBM_ROUNDS, SETS, aft_fit, aft_predict, design, features,
                           gbm_fit_predict, inner_splits, standardise)
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W4 = ctx["W4"]; fam_u = ctx["fam"]
    blk = features(ctx); U4 = np.tile(np.arange(n), 4); dev, held = xb_split()
    tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
    g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, INNER_K); g4 = g_u[U4]
    print(f"training rows {int(tr_u.sum())}, held-out rows {int(te.sum())}", flush=True)
    out, chosen = {}, {}
    for c, sets in SETS.items():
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
        si, nl, md, r = min(sc, key=sc.get); X = design(blk, sets[si])
        o = np.full(4 * n, np.nan); o[te] = gbm_fit_predict(X[tr_u], To[tr_u], W4[tr_u], X[te], nl, md)[r]; out[f"GBM_{c}"] = o
        chosen[f"GBM_{c}"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r, "inner_mae_w": sc[(si, nl, md, r)]}
        sc = {}; conv = tot = 0
        for si, gs in enumerate(sets):
            X = design(blk, gs)
            for dist in AFT_DISTS:
                for lam in AFT_LAMBDAS:
                    e0 = e1 = 0.0
                    for gi in range(4):
                        a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                        Xa, Xb = standardise(X[a], X[b]); p, ok = aft_fit(Xa, To[a], W4[a], dist, lam); conv += ok; tot += 1
                        e0 += float(np.sum(W4[b] * np.abs(aft_predict(p, Xb, dist) - To[b]))); e1 += float(W4[b].sum())
                    sc[(si, dist, lam)] = e0 / e1
        si, dist, lam = min(sc, key=sc.get); X = design(blk, sets[si])
        Xa, Xb = standardise(X[tr_u], X[te]); p, ok = aft_fit(Xa, To[tr_u], W4[tr_u], dist, lam)
        o = np.full(4 * n, np.nan); o[te] = aft_predict(p, Xb, dist); out[f"AFT_{c}"] = o
        chosen[f"AFT_{c}"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "inner_mae_w": sc[(si, dist, lam)],
                              "converged_inner": f"{conv}/{tot}", "converged_final": ok}
        print(f"{c}: GBM {chosen[f'GBM_{c}']} | AFT {chosen[f'AFT_{c}']}", flush=True)
    CACHE.mkdir(exist_ok=True)
    for m, v in out.items():
        np.save(CACHE / f"xb_{m}.npy", v)
    (RES / "extrapolation_xb_direct.json").write_text(json.dumps({"chosen": chosen, "training_rows": int(tr_u.sum()), "held_out_rows": int(te.sum()),
                                                                  "rows_predicted": {m: int(np.isfinite(v).sum()) for m, v in out.items()}}, indent=1) + "\n")


# ---------------------------------------------------------------- ODE rollouts on the held-out families
def roll_one(F0, label, arm, mode, dev, held, d):
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    ck = torch.load(RUNS / label / "fold01" / "final.pt", weights_only=False)
    assert ck["arm"] == arm, (ck["arm"], arm)
    Fe = screen.shift_origin(F0, d)
    if mode:
        Fe = screen.attach_burden(Fe, "v1D", d, mode)
    e = G.Engine(Fe, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
    if e.model.rest is not None:
        e.model.rest.open = True
    return G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]


def roll(*names) -> None:
    import screen
    F0 = screen.load("v1D"); dev, held = xb_split(); CACHE.mkdir(exist_ok=True)
    for name in names or tuple(ARMS):
        label, arm, mode = ARMS[name]
        for d in ORIGINS:
            f = CACHE / f"xb_{name}_d{d}.npz"
            if not f.exists():
                np.savez_compressed(f, P=roll_one(F0, label, arm, mode, dev, held, d), held=held)
                print(f"{name} +{d} h written", flush=True)


# ---------------------------------------------------------------- readings
def boot(R4, F4, ok):
    """Family-cluster bootstrap within regime over the held-out families (B draws, BOOT_SEED)."""
    keys = sorted(set(zip(R4[ok], F4[ok]))); gid = {k: j for j, k in enumerate(keys)}
    g = np.full(len(ok), -1); g[ok] = [gid[k] for k in zip(R4[ok], F4[ok])]
    rng = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in REGIMES:
        js = np.array([gid[k] for k in keys if k[0] == r], int)
        if len(js):
            counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    return keys, g, counts


def gain(a, b, sub, W, g, counts):
    """1 - sum W a / sum W b over sub (rows of the held-out families) with the percentile interval."""
    K = counts.shape[1]; oa, ob = np.zeros(K), np.zeros(K)
    np.add.at(oa, g[sub], (W * a)[sub]); np.add.at(ob, g[sub], (W * b)[sub])
    qa, qb = counts @ oa, counts @ ob; dd = np.where(qb > 0, 1 - qa / np.where(qb > 0, qb, 1.0), np.nan)
    return [float(1 - (W * a)[sub].sum() / (W * b)[sub].sum()), float(np.nanquantile(dd, .025)), float(np.nanquantile(dd, .975))]


def xb_table(v, y0, sel_tr, sel_te, cls, w, ncls=3):
    """Design-weighted median of v over training-family rows in the same size bin (x burden class), falling back to the
    size bin when a cell has < 5 rows (as evidence.tables, one split)."""
    out = np.full(len(v), np.nan)
    for lo, hi in SIZE_BINS:
        cell = (y0 >= lo) & (y0 < hi)
        for c in ((None,) if cls is None else range(ncls)):
            inc = np.ones(len(v), bool) if c is None else (cls == c)
            tr, te = sel_tr & cell & inc, sel_te & cell & inc
            if not te.any():
                continue
            if tr.sum() < 5:
                tr = sel_tr & cell
            if tr.sum() == 0:
                tr = sel_tr.copy()
            o = np.argsort(v[tr]); cw = np.cumsum(w[tr][o]) / w[tr].sum(); out[te] = v[tr][o][min(np.searchsorted(cw, .5), tr.sum() - 1)]
    return out


def score() -> None:
    ctx = setup(); n = ctx["n"]; w = ctx["w"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]; U = np.ones_like(W)
    dev, held = xb_split(); ar = np.arange(n); U4 = np.tile(ar, 4); HO = np.isin(U4, held) & SEL
    b4 = np.concatenate([rings(d)[:, 1] for d in ORIGINS]); trmax = float(b4[np.isin(U4, dev) & SEL].max())
    T, R24, R48, O24, O48 = {}, {}, {}, [], []
    for j, d in enumerate(ORIGINS):           # observed remaining fraction at hours 24 and 48 after the origin
        import screen
        Fs = screen.shift_origin(ctx["F0"], d); y, m = Fs["y"].astype(float), Fs["m"].astype(float); y0 = ctx["org"][j]["y0"]
        q = np.where(y0 > 0, 1 / np.maximum(y0, 1e-12), 0)
        O24.append(np.where(m[:, 23] > 0, np.clip(y[:, 23] * q, 0, 2), np.nan)); O48.append(np.where(m[:, 47] > 0, np.clip(y[:, 47] * q, 0, 2), np.nan))
    O24, O48 = np.concatenate(O24), np.concatenate(O48)
    have = [a for a in ARMS if all((CACHE / f"xb_{a}_d{d}.npz").exists() for d in ORIGINS)]
    for a in have:
        t, r24, r48 = [], [], []
        for j, d in enumerate(ORIGINS):
            z = np.load(CACHE / f"xb_{a}_d{d}.npz"); h = z["held"]; y0 = ctx["org"][j]["y0"]
            P = np.full((n, 48), np.nan); P[h] = z["P"]; tt = np.full(n, np.nan); tt[h] = t90_of(P[h], y0[h]); t.append(tt)
            q = np.where(y0 > 0, 1 / np.maximum(y0, 1e-12), 0)
            r24.append(np.clip(P[:, 23] * q, 0, 2)); r48.append(np.clip(P[:, 47] * q, 0, 2))
        T[a], R24[a], R48[a] = np.concatenate(t), np.concatenate(r24), np.concatenate(r48)
    for m_ in DIRECT:
        T[m_] = np.load(CACHE / f"xb_{m_}.npy")
    tb, t0, e24, e48 = [], [], [], []
    for j, d in enumerate(ORIGINS):
        o = ctx["org"][j]; bc = np.digitize(rings(d)[:, 1], BCUTS); trs, tes = np.isin(ar, dev) & o["sel"], np.isin(ar, held) & o["sel"]
        tb.append(xb_table(o["To"], o["y0"], trs, tes, bc, w)); t0.append(xb_table(o["To"], o["y0"], trs, tes, None, w))
        o24, o48 = O24[j * n:(j + 1) * n], O48[j * n:(j + 1) * n]
        e24.append(xb_table(np.nan_to_num(o24), o["y0"], trs & ~np.isnan(o24), tes, bc, w))
        e48.append(xb_table(np.nan_to_num(o48), o["y0"], trs & ~np.isnan(o48), tes, bc, w))
    T["EMPb"], T["EMP0"] = np.concatenate(tb), np.concatenate(t0); R24["EMPb"], R48["EMPb"] = np.concatenate(e24), np.concatenate(e48)
    ok = HO & np.all([np.isfinite(v) for v in T.values()], 0)
    AE = {k: np.abs(v - To) for k, v in T.items()}
    R4, F4 = ctx["R4"], ctx["F4"]; keys, g, counts = boot(R4, F4, ok)
    G = lambda a, b, sub, Wt=W: gain(AE[a], AE[b], sub, Wt, g, counts)  # noqa: E731
    bcl = np.digitize(b4, [0.05, trmax]); bins = {"b<0.05": ok & (bcl == 0), f"0.05<=b<={trmax:.3f}": ok & (bcl == 1), f"b>{trmax:.3f}": ok & (bcl == 2)}
    res = {"design": "registered (notes/EXTREME_EXTRAPOLATION_SCOPE_20261215_ZH.md)", "held_out_families": json.loads((EXP / SPLIT).read_text())["held_out_families"],
           "rows": int(ok.sum()), "training_max_b50_150_eval_rows": trmax, "bins_rows": {k: int(v.sum()) for k, v in bins.items()},
           "mae_h": {k: {"w": mae(AE[k], ok, W), "u": mae(AE[k], ok, U)} for k in AE}}
    res["X1"] = {b: {"weighted": G("RKM", b, ok), "unweighted": G("RKM", b, ok, U)} for b in MAIN}
    x1 = [res["X1"][b]["weighted"] for b in MAIN]
    res["X1_reading"] = ("PASS: RKM beats every tuned direct baseline beyond the training range" if all(v[1] > 0 for v in x1) else
                         "FAIL: a direct model extrapolates better" if any(v[2] < 0 for v in x1) else "TIE")
    strongest = min(MAIN, key=lambda b: res["mae_h"][b]["w"]); res["strongest_direct"] = strongest
    res["X1b_by_bin_vs_strongest"] = {k: G("RKM", strongest, sub) for k, sub in bins.items() if sub.sum()}
    xb_ = res["X1b_by_bin_vs_strongest"]; lo_, hi_ = xb_.get("b<0.05"), xb_.get(f"b>{trmax:.3f}")
    res["X1b_wording"] = ("extrapolation along burden" if lo_ and hi_ and hi_[0] > 0 and hi_[0] >= lo_[0] else
                          "generalisation to extreme storms, not along burden")
    res["X2"] = {f"RKM_vs_{b}": {"weighted": G("RKM", b, ok), "unweighted": G("RKM", b, ok, U)} for b in ("hostM", "RKpM") if b in AE}
    if "hostM" in AE and "RKpM" in AE:
        base_, null_ = res["X2"]["RKM_vs_hostM"]["weighted"], res["X2"]["RKM_vs_RKpM"]["weighted"]
        res["X2_reading"] = ("gain carried by the regional burden in the congestion term" if base_[1] > 0 and null_[1] > 0 else
                             "gain from the kernel's flexibility, not the burden" if base_[1] > 0 else "no gain over the host")
    if "RKuM" in AE:
        res["X3"] = {"weighted": G("RKM", "RKuM", ok), "unweighted": G("RKM", "RKuM", ok, U)}
        res["X3_reading"] = "restoration-side placement extrapolates better" if res["X3"]["weighted"][1] > 0 else \
            ("damage-side placement better" if res["X3"]["weighted"][2] < 0 else "placement not distinguishable")
    # descriptive (no reading)
    others = [k for k in AE if k != "RKM"]
    res["by_bin"] = {k: {"mae_w": {a: mae(AE[a], sub, W) for a in AE}, "RKM_vs": {b: G("RKM", b, sub) for b in others}} for k, sub in bins.items() if sub.sum()}
    O4 = ctx["O4"]; res["by_origin"] = {f"+{d}": {"rows": int((ok & (O4 == j)).sum()), "mae_w": {a: mae(AE[a], ok & (O4 == j), W) for a in AE}}
                                         for j, d in enumerate(ORIGINS)}
    res["by_family"] = {f: {"rows": int((ok & (F4 == f)).sum()), "mae_w": {a: mae(AE[a], ok & (F4 == f), W) for a in AE}} for f in res["held_out_families"]}
    res["bias_h"] = {a: float(np.average((T[a] - To)[ok], weights=W[ok])) for a in T}
    res["not_reached_share_w"] = {a: float(np.average(T[a][ok] >= 49, weights=W[ok])) for a in T} | {"observed": float(np.average(To[ok] >= 49, weights=W[ok]))}
    rem = {}
    for lab_, Rv, Ov in (("R24", R24, O24), ("R48", R48, O48)):
        okr = ok & np.isfinite(Ov) & np.all([np.isfinite(v) for v in Rv.values()], 0)
        rem[lab_] = {"rows": int(okr.sum()), "mae_w": {a: float(np.average(np.abs(Rv[a] - Ov)[okr], weights=W[okr])) for a in Rv}}
    res["remaining_fraction"] = rem
    cvT = {a: np.concatenate([np.load(CACHE / f"{lab}_d{d}.npy") for d in ORIGINS]) for a, lab in CV.items()}
    for m_ in ("GBM_burden", "AFT_burden"):
        cvT[m_] = np.load(CACHE / f"base_{m_}.npy")
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    cvT["EMPb"] = np.concatenate([tables(o["To"], o["y0"], o["sel"], np.digitize(np.nan_to_num(zb["rings"][:, c0 + o["d"] - 1, 1].astype(float)), BCUTS), w)
                                  for o in ctx["org"]])
    okc = ok & np.all([np.isfinite(v) for v in cvT.values()], 0)
    res["extrapolation_penalty_h"] = {"rows": int(okc.sum()), **{a: {"xb": mae(AE[a], okc, W), "cv": mae(np.abs(cvT[a] - To), okc, W)} for a in cvT}}
    res["kappa"] = {}
    for a, (lab, arm, mode) in ARMS.items():
        f = RUNS / lab / "fold01" / "DONE.json"
        if f.exists() and mode:
            dj = json.loads(f.read_text()); res["kappa"][a] = {k: dj.get(k) for k in ("rest_kappa_l", "rest_kappa_b")}
    res["kappa"]["RKM_cv_folds"] = [{k: json.loads((RUNS / "v1r48_rkm_s0" / f"fold{k_:02d}" / "DONE.json").read_text()).get(k)
                                     for k in ("rest_kappa_l", "rest_kappa_b")} for k_ in range(1, 6)]
    print(f"rows {res['rows']} | training max b50-150 {trmax:.3f} | bins {res['bins_rows']}")
    for k, v in res["mae_h"].items():
        print(f"  {k:11s} MAE w {v['w']:5.2f} u {v['u']:5.2f}")
    for b in MAIN:
        print(f"  X1 RKM vs {b}: w {fmt(res['X1'][b]['weighted'])} u {fmt(res['X1'][b]['unweighted'])}")
    print("X1:", res["X1_reading"], "| strongest direct:", strongest, "| by bin:", {k: fmt(v) for k, v in xb_.items()}, "|", res["X1b_wording"])
    for k, v in res["X2"].items():
        print(f"  X2 {k}: w {fmt(v['weighted'])} u {fmt(v['unweighted'])}")
    print("X2:", res.get("X2_reading"), "| X3:", fmt(res["X3"]["weighted"]) if "X3" in res else "-", res.get("X3_reading", ""))
    (RES / "extrapolation_xb.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"split": split, "direct": direct, "roll": roll, "score": score}[sys.argv[1]](*sys.argv[2:])
