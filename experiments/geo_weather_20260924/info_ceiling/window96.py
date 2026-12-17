"""W96 (notes/WINDOW96_SCOPE_20261217_ZH.md, registered before any 96 h prediction or fit): the XB extreme split read
with a 96 h window at the two origins that observe 96 h after the origin (+24, +48); 90% restoration time within 96 h
(97 = not reached).

    python window96.py roll                         ODE arms (XB checkpoints) rolled out 96 h -> evidence_cache/w96_<arm>_d<origin>.npz
    python window96.py direct [smoke]               AFT / LightGBM / LightGBM linear-tree, 96 h target -> evidence_cache/w96_<model>.npy
    python window96.py dh [smoke]                   DH / DHb, 96 h target (own process: LightGBM training followed by torch's
                                                    OpenMP deadlocks on macOS; torch single-threaded as ml_family_dh)
    python window96.py fit <arm> [smoke] [seed=N]   G1/T6 trajectory hosts, early stopping on the 96 h error -> evidence_cache/w96_<arm>.npz
    python window96.py score [partial]              readings W1-W3 (partial: before the learned hosts finish) and W4 -> results/v1/info_ceiling/window96.json
LightGBM and torch are imported inside the functions; `direct` never imports torch, `dh` never trains LightGBM.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from evidence import CACHE, ORIGINS, RES, RUNS, pooled_obs, setup
from post_onset import etr

H = 96
ORIG96 = (24, 48)
TRMAX_REG = 0.2178347110748291          # registered XB training maximum of the 50-150 km burden (censor_audit.json)
ODE = ("RKM", "RKpM", "hostM")
DIRECT = ("AFT_burden", "AFT_none", "GBM_burden", "GBM_none", "GBMlt_burden", "DH", "DHb")
LEARNED = ("GRU", "GRUb", "GRUt", "GRUtp", "GNN", "GNNb", "GNNt", "GNNtp")
DH_HIDDEN, DH_WD, DH_STEPS, DH_LR, DH_SEED = (16, 64), (1e-4, 1e-2), 300, 1e-2, 0


def obs96(ctx):
    """Observed 90% restoration time within 96 h (97 = not reached) and the row selection, pooled 4n like pooled_obs;
    rows of the origins +72 / +96 (fewer than 96 observed hours) are NaN / not selected."""
    import screen
    n = ctx["n"]; To, S = [], []
    for d in ORIGINS:
        if d not in ORIG96:
            To.append(np.full(n, np.nan)); S.append(np.zeros(n, bool)); continue
        Fs = screen.shift_origin(ctx["F0"], d)
        y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        S.append((y0 >= .01) & (m[:, :H].sum(1) > 0))
        To.append(etr(np.where(m > 0, y, np.inf), y0, .1, H))
    return np.concatenate(To), np.concatenate(S)


def t90_96(P, y0):
    T = np.clip(etr(np.nan_to_num(P), y0, .1, H), 1, H + 1)
    T[np.isnan(P[:, :H]).any(1)] = np.nan
    return T


# ---------------------------------------------------------------- ODE arms: XB checkpoints rolled out 96 h
def roll() -> None:
    import screen
    import torch
    import extrapolation as X
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    F0 = screen.load("v1D"); dev, held = X.xb_split(); CACHE.mkdir(exist_ok=True)
    for name in ODE:
        label, arm, mode = X.ARMS[name]
        ck = torch.load(RUNS / label / "fold01" / "final.pt", weights_only=False)
        assert ck["arm"] == arm, (ck["arm"], arm)
        for d in ORIG96:
            f = CACHE / f"w96_{name}_d{d}.npz"
            if f.exists():
                continue
            Fe = screen.shift_origin(F0, d)
            if mode:
                Fe = screen.attach_burden(Fe, "v1D", d, mode)
            e = G.Engine(Fe, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
            if e.model.rest is not None:
                e.model.rest.open = True
            P = G.export(e, Fe, held)["P"].astype(np.float32)[:, :H]
            ref = np.load(CACHE / f"xb_{name}_d{d}.npz")
            assert np.array_equal(ref["held"], held) and np.allclose(ref["P"], P[:, :48], atol=1e-5), f"{name} +{d}: 48 h rollout not reproduced"
            np.savez_compressed(f, P=P, held=held)
            print(f"{name} +{d} h: 96 h rollout written (first 48 h reproduce the registered XB rollout)", flush=True)


# ---------------------------------------------------------------- direct models with the 96 h target
def features96(ctx):
    """baselines.features + the same six weather summaries over the first 96 h after the origin (W block)."""
    from baselines import features
    from probe import OUT
    blk = features(ctx); s = ctx["s"]
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str)); ex = []
    for d in ORIGINS:
        seg = Wh[:, d:d + H]
        ex.append(np.column_stack([seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1),
                                   np.log1p(np.clip(seg[:, :, wc.index("gust_excess_energy")].max(1), 0, None)),
                                   np.log1p(np.clip(seg[:, :, wc.index("precip")].sum(1), 0, None)),
                                   np.log1p(np.clip(seg[:, :, wc.index("snowfall")].sum(1), 0, None)), seg[:, :, wc.index("t2m_c")].min(1)]))
    blk["W"] = np.column_stack([blk["W"], np.concatenate(ex)]).astype(float)
    return blk


def gbm_h(Xtr, Ttr, wtr, Xte, nl, md, linear=False):
    import lightgbm as lgb
    from baselines import GBM_ROUNDS, SEED, standardise
    p = dict(objective="l1", learning_rate=0.05, num_leaves=nl, min_data_in_leaf=md, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=1.0, seed=SEED, num_threads=2, verbose=-1)
    if linear:                                           # LightGBM's linear leaves do not support L1 (registered: L2 on standardised inputs)
        p.update(objective="regression", linear_tree=True); Xtr, Xte = standardise(Xtr, Xte)
    bst = lgb.train(p, lgb.Dataset(Xtr, Ttr, weight=wtr), max(GBM_ROUNDS))
    return {r: np.clip(np.rint(bst.predict(Xte, num_iteration=r)), 1, H + 1) for r in GBM_ROUNDS}


def aft_nll_h(p, X, T, wn, dist, lam):
    """baselines.aft_nll with the window H: T in 1..H observed in (T-1, T]; T = H + 1 means T* > H."""
    from baselines import _log1mexp, _logS_logh
    mu = p[0] + X @ p[1:-1]; sg = np.exp(p[-1]); cen = T >= H + 1; first = T <= 1
    zb = (np.log(np.minimum(T, float(H))) - mu) / sg; za = (np.log(np.clip(T - 1.0, 1e-12, None)) - mu) / sg
    lSb, lhb = _logS_logh(zb, dist); lSa, lha = _logS_logh(za, dist)
    lSa = np.where(first, 0.0, lSa); lfa = np.where(first, -np.inf, lSa + lha); lfb = lSb + lhb
    lL = lSa + _log1mexp(lSb - lSa)
    ll = np.where(cen, lSb, lL)
    ra, rb = np.exp(lfa - lL), np.exp(lfb - lL)
    hb = np.exp(lhb)
    dmu = np.where(cen, hb / sg, (ra - rb) / sg)
    ds = np.where(cen, hb * zb, np.where(first, 0.0, ra * np.where(first, 0.0, za)) - rb * zb)
    beta = p[1:-1]
    f = -float(np.sum(wn * ll)) + 0.01 * lam * float(beta @ beta)
    g = np.concatenate([[-np.sum(wn * dmu)], -(X.T @ (wn * dmu)) + 0.02 * lam * beta, [-np.sum(wn * ds)]])
    return f, g


def aft_fit_h(X, T, w, dist, lam):
    from scipy.optimize import minimize
    p0 = np.zeros(X.shape[1] + 2); p0[0] = float(np.average(np.log(np.minimum(T, float(H))), weights=w))
    r = minimize(aft_nll_h, p0, args=(X, T, w / w.sum(), dist, lam), jac=True, method="L-BFGS-B", options=dict(maxiter=2000))
    return r.x, bool(r.success)


def aft_predict_h(p, X, dist):
    mu = p[0] + X @ p[1:-1]; sg = np.exp(p[-1])
    med = mu + (sg * np.log(np.log(2.0)) if dist == "weibull" else 0.0)
    return np.clip(np.ceil(np.exp(np.minimum(med, 10.0)) - 1e-9), 1, H + 1)


def dh_fit_h(X, T, w, hidden, wd, steps=DH_STEPS):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    torch.manual_seed(DH_SEED)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, H))
    Xt = torch.as_tensor(X, dtype=torch.float32); Tt = torch.as_tensor(T.astype(np.int64))
    wt = torch.as_tensor(w / w.mean(), dtype=torch.float32)
    ev = Tt <= H; idx = (Tt.clamp(max=H) - 1)
    opt = torch.optim.Adam(net.parameters(), lr=DH_LR, weight_decay=wd)
    for _ in range(steps):
        lg = net(Xt); cum = torch.cumsum(Fn.logsigmoid(-lg), 1)
        prev = torch.where(idx > 0, cum.gather(1, (idx - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(cum[:, 0]))
        ll = torch.where(ev, Fn.logsigmoid(lg).gather(1, idx[:, None])[:, 0] + prev, cum[:, -1])
        loss = -(wt * ll).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def dh_predict_h(net, X):
    import torch
    import torch.nn.functional as Fn
    with torch.no_grad():
        S = torch.exp(torch.cumsum(Fn.logsigmoid(-net(torch.as_tensor(X, dtype=torch.float32))), 1)).numpy()
    T = (np.argmax(S <= 0.5, 1) + 1).astype(float); T[S[:, -1] > 0.5] = H + 1.0
    return T


def direct(smoke: str = "") -> None:
    import lightgbm  # noqa: F401  (must load before torch)
    import extrapolation as X
    from baselines import AFT_DISTS, AFT_LAMBDAS, GBM_GRID, GBM_ROUNDS, SETS, design, inner_splits, standardise
    smoke = smoke == "smoke"
    ctx = setup(); n = ctx["n"]; W4 = ctx["W4"]; fam_u = ctx["fam"]
    To, SEL = obs96(ctx); blk = features96(ctx); U4 = np.tile(np.arange(n), 4); dev, held = X.xb_split()
    tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
    g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, X.INNER_K); g4 = g_u[U4]
    print(f"training rows {int(tr_u.sum())}, held-out rows {int(te.sum())} (origins {ORIG96}, 96 h window)", flush=True)
    grid = GBM_GRID[:1] if smoke else GBM_GRID
    out, chosen = {}, {}

    def inner(fn, X_):
        e0 = e1 = 0.0
        for gi in range(4):
            a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
            pr = fn(X_[a], To[a], W4[a], X_[b])
            e0 += float(np.sum(W4[b] * np.abs(pr - To[b]))); e1 += float(W4[b].sum())
        return e0 / e1

    for c, sets in SETS.items():
        sets = sets[:1] if smoke else sets
        lin_arms = (("GBM", False), ("GBMlt", True)) if c == "burden" else (("GBM", False),)
        for tag, lin in lin_arms:
            sc = {}
            for si, gs in enumerate(sets):
                X_ = design(blk, gs)
                for nl, md in grid:
                    err = {r: [0.0, 0.0] for r in GBM_ROUNDS}
                    for gi in range(4):
                        a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                        P = gbm_h(X_[a], To[a], W4[a], X_[b], nl, md, lin)
                        for r in GBM_ROUNDS:
                            err[r][0] += float(np.sum(W4[b] * np.abs(P[r] - To[b]))); err[r][1] += float(W4[b].sum())
                    for r in GBM_ROUNDS:
                        sc[(si, nl, md, r)] = err[r][0] / err[r][1]
            si, nl, md, r = min(sc, key=sc.get); X_ = design(blk, sets[si])
            o = np.full(4 * n, np.nan); o[te] = gbm_h(X_[tr_u], To[tr_u], W4[tr_u], X_[te], nl, md, lin)[r]; out[f"{tag}_{c}"] = o
            chosen[f"{tag}_{c}"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r,
                                    "objective": "regression (L2), linear leaves" if lin else "l1"}
            print(f"  {tag}_{c}: chosen {chosen[f'{tag}_{c}']}", flush=True)
        sc = {}; conv = tot = 0
        for si, gs in enumerate(sets):
            X_ = design(blk, gs)
            for dist in (AFT_DISTS[:1] if smoke else AFT_DISTS):
                for lam in (AFT_LAMBDAS[:1] if smoke else AFT_LAMBDAS):
                    e0 = e1 = 0.0
                    for gi in range(4):
                        a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                        Xa, Xb = standardise(X_[a], X_[b]); p, ok = aft_fit_h(Xa, To[a], W4[a], dist, lam); conv += ok; tot += 1
                        e0 += float(np.sum(W4[b] * np.abs(aft_predict_h(p, Xb, dist) - To[b]))); e1 += float(W4[b].sum())
                    sc[(si, dist, lam)] = e0 / e1
        si, dist, lam = min(sc, key=sc.get); X_ = design(blk, sets[si])
        Xa, Xb = standardise(X_[tr_u], X_[te]); p, ok = aft_fit_h(Xa, To[tr_u], W4[tr_u], dist, lam)
        o = np.full(4 * n, np.nan); o[te] = aft_predict_h(p, Xb, dist); out[f"AFT_{c}"] = o
        chosen[f"AFT_{c}"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "converged_inner": f"{conv}/{tot}", "converged_final": ok}
        print(f"  AFT_{c}: chosen {chosen[f'AFT_{c}']}", flush=True)
    if smoke:
        print("smoke done (nothing saved)", flush=True); return
    CACHE.mkdir(exist_ok=True)
    for k, v in out.items():
        np.save(CACHE / f"w96_{k}.npy", v)
    (RES / "window96_direct.json").write_text(json.dumps({"chosen": chosen, "training_rows": int(tr_u.sum()), "held_out_rows": int(te.sum())}, indent=1) + "\n")
    print("direct done", flush=True)


def dh(smoke: str = "") -> None:
    """DH / DHb with the 96 h target (registered with the direct models; a separate process, see the module docstring)."""
    import lightgbm  # noqa: F401  (import only, before torch, as ml_family_dh; never trained in this process)
    import extrapolation as X
    from baselines import SETS, design, inner_splits, standardise
    import torch
    torch.set_num_threads(1)
    smoke = smoke == "smoke"
    ctx = setup(); n = ctx["n"]; W4 = ctx["W4"]; fam_u = ctx["fam"]
    To, SEL = obs96(ctx); blk = features96(ctx); U4 = np.tile(np.arange(n), 4); dev, held = X.xb_split()
    tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
    g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, X.INNER_K); g4 = g_u[U4]
    out, chosen = {}, {}

    def inner(fn, X_):
        e0 = e1 = 0.0
        for gi in range(4):
            a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
            pr = fn(X_[a], To[a], W4[a], X_[b])
            e0 += float(np.sum(W4[b] * np.abs(pr - To[b]))); e1 += float(W4[b].sum())
        return e0 / e1

    for c, sets in SETS.items():
        sets = sets[:1] if smoke else sets
        m = "DHb" if c == "burden" else "DH"; sc = {}
        for si, gs in enumerate(sets):
            X_ = design(blk, gs)
            for hd in (DH_HIDDEN[:1] if smoke else DH_HIDDEN):
                for wd in (DH_WD[:1] if smoke else DH_WD):
                    def fn(Xa_, Ta_, wa_, Xb_, hd=hd, wd=wd):
                        Xa2, Xb2 = standardise(Xa_, Xb_)
                        return dh_predict_h(dh_fit_h(Xa2, Ta_, wa_, hd, wd, steps=5 if smoke else DH_STEPS), Xb2)
                    sc[(si, hd, wd)] = inner(fn, X_)
        si, hd, wd = min(sc, key=sc.get); X_ = design(blk, sets[si])
        Xa, Xb = standardise(X_[tr_u], X_[te])
        o = np.full(4 * n, np.nan); o[te] = dh_predict_h(dh_fit_h(Xa, To[tr_u], W4[tr_u], hd, wd, steps=5 if smoke else DH_STEPS), Xb); out[m] = o
        chosen[m] = {"inputs": "+".join(sets[si]), "hidden": hd, "weight_decay": wd}
        print(f"  {m}: chosen {chosen[m]}", flush=True)
    if smoke:
        print("smoke done (nothing saved)", flush=True); return
    CACHE.mkdir(exist_ok=True)
    for k, v in out.items():
        np.save(CACHE / f"w96_{k}.npy", v)
    (RES / "window96_dh.json").write_text(json.dumps({"chosen": chosen, "training_rows": int(tr_u.sum()), "held_out_rows": int(te.sum())}, indent=1) + "\n")
    print("dh done", flush=True)


# ---------------------------------------------------------------- learned trajectory hosts (G1 / T6), 96 h early stopping
def fit(arm: str, *opts: str) -> None:
    """ml_family.fit with one change (registered): the inner early stopping reads the 96 h restoration time at +48 h, and
    the export reads 96 h at +24 / +48. Training itself (data, loss, steps, seeds) is G1's."""
    import screen
    import torch
    import extrapolation as X
    import ml_family as M
    from asymode import gcrk_train as G
    assert arm in LEARNED, arm
    t0 = time.time(); smoke = "smoke" in opts
    sd = int(next((o.split("=")[1] for o in opts if o.startswith("seed=")), M.SEED))
    ctx = setup(); F0 = ctx["F0"]; n = ctx["n"]; fam_u = ctx["fam"]
    To96, SEL96 = obs96(ctx)
    dev, held = X.xb_split(); ll = M.centroids(F0["fips"]); ev = np.asarray(F0["event"]).astype(str)
    graph, use_b = arm.startswith("GNN"), arm.endswith("b")
    clock, perm = arm in M.CLOCK, arm.endswith("tp")
    g_u = M.inner_splits(dev, fam_u, 0)
    fit_u, val_u = dev[g_u != 0], dev[g_u == 0]
    Fs = screen.shift_origin(F0, M.D_TRAIN); B48 = M.burden_at(M.D_TRAIN) if use_b else None
    C48 = M.clock_burden(M.D_TRAIN, perm) if clock else None
    max_steps = 4 if smoke else M.MAX_STEPS; every = 2 if smoke else M.EVAL_EVERY
    j48 = ORIGINS.index(M.D_TRAIN); To48 = To96[j48 * n:(j48 + 1) * n]; S48 = SEL96[j48 * n:(j48 + 1) * n]

    def train(units, steps, val=None):
        Ff = screen.design_weighted(Fs, units, l1=True); st = G.fit_stats(Ff, units)
        D = M.tensors(Ff, units, st, B48, C48); gr = M.Graph(units, ev, ll)
        torch.manual_seed(sd); rng = np.random.default_rng(sd)
        model = M.Traj(D["xt"].shape[-1], D["xs"].shape[-1], graph)
        if clock:
            model = M.Clock(model)
            opt = torch.optim.Adam([{"params": model.host.parameters(), "lr": M.LR}, {"params": [model.theta], "lr": M.LR_CLOCK}])
        else:
            opt = torch.optim.Adam(model.parameters(), lr=M.LR)
        best, trace = (np.inf, 0), []
        if val is not None:
            Dv = M.tensors(Ff, val, st, B48, C48); gv = M.Graph(val, ev, ll)
        for step in range(1, steps + 1):
            which = rng.choice(len(gr.storms), size=min(M.STORMS_PER_STEP, len(gr.storms)), replace=False)
            rows, edges = gr.batch(which)
            extra = (D["bc"][rows],) if clock else ()
            P = model(D["xs"][rows], D["xt"][rows], D["y0"][rows], edges, M.T_ROLL, *extra)
            mt = D["mt"][rows]; loss = ((P - D["y"][rows]).abs() * mt).sum() / mt.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
            if clock:
                with torch.no_grad():
                    model.theta.clamp_(min=0.0)
            if val is not None and step % every == 0:
                Pv = M.predict(model, Dv, gv, H); Tv = t90_96(Pv.astype(float), Dv["y0"].numpy().astype(float))
                sel = S48[val] & np.isfinite(Tv) & np.isfinite(To48[val])
                e = float(np.average(np.abs(Tv - To48[val])[sel], weights=ctx["w"][val][sel])) if sel.any() else np.inf
                trace.append((step, e))
                if e < best[0]:
                    best = (e, step)
                print(f"  [{arm} w96] step {step} train L1 {float(loss.detach()):.5f}", flush=True)   # validation value not printed
        return model, st, best, trace

    _, _, best, trace = train(fit_u, max_steps, val_u)
    steps_star = max(best[1], every)
    model, st, _, _ = train(dev, steps_star)
    out = {}
    for d in ORIG96:
        Fe = screen.shift_origin(F0, d); Bd = M.burden_at(d) if use_b else None
        D = M.tensors(Fe, held, st, Bd, M.clock_burden(d, perm) if clock else None); gh = M.Graph(held, ev, ll)
        P = M.predict(model, D, gh, H).astype(float); y0h = Fe["y0"][held].astype(float)
        T = np.full(n, np.nan); T[held] = t90_96(P, y0h); out[f"T{d}"] = T
        T = np.full(n, np.nan); T[held] = np.clip(etr(np.nan_to_num(P), y0h, .1, 48), 1, 49); out[f"T{d}_48"] = T   # check against G1 when the selected steps agree
    tag = f"w96_{arm}{f'_s{sd}' if sd != M.SEED else ''}{'_smoke' if smoke else ''}"
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE / f"{tag}.npz", held=held, **out)
    meta = dict(arm=arm, steps_selected=int(steps_star), inner_trace=[(int(s), float(e)) for s, e in trace], fit_units=int(len(fit_u)),
                val_units=int(len(val_u)), dev_units=int(len(dev)), held_units=int(len(held)), params=int(sum(p.numel() for p in model.parameters())),
                seconds=round(time.time() - t0, 1), smoke=smoke, seed=sd, **({"kappa": model.kappa().detach().tolist()} if clock else {}))
    (CACHE / f"{tag}.json").write_text(json.dumps(meta) + "\n")
    print(f"[{arm} w96] done: selected {steps_star} steps, {meta['params']} parameters, {meta['seconds']} s", flush=True)


# ---------------------------------------------------------------- readings
def cindex(p, t, e):
    """Harrell's C: pairs with t_i < t_j and i restored within the window; concordant if p_i < p_j, prediction ties 1/2."""
    num = den = 0.0
    for i in np.where(e)[0]:
        j = t > t[i]
        k = int(j.sum())
        if k:
            den += k; num += float((p[j] > p[i]).sum()) + 0.5 * float((p[j] == p[i]).sum())
    return num / den if den else float("nan")


def describe(pred, To, W, s):
    cens = To >= H + 1
    wavg = lambda v, q: float(np.average(v[q], weights=W[q])) if q.any() else float("nan")  # noqa: E731
    ae = np.abs(pred - To)
    m = {"mae_w": wavg(ae, s), "mae_restored_w": wavg(ae, s & ~cens), "mae_not_restored_w": wavg(ae, s & cens),
         "pred_not_restored_w": wavg((pred >= H + 1).astype(float), s), "c_index": cindex(pred[s], To[s], ~cens[s])}
    for thr in (48, H):
        o, p_ = To > thr, pred > thr
        sens, spec = wavg(p_.astype(float), s & o), wavg((~p_).astype(float), s & ~o)
        m.update({f"sens_{thr}": sens, f"spec_{thr}": spec, f"bal_acc_{thr}": float(np.nanmean([sens, spec]))})
    return m


def score(*opts: str) -> None:
    import extrapolation as X
    partial = "partial" in opts
    ctx = setup(); n = ctx["n"]; W = ctx["W4"]; To, SEL = obs96(ctx)
    To48, SEL48 = pooled_obs(ctx); dev, held = X.xb_split(); U4 = np.tile(np.arange(n), 4)
    b4 = np.concatenate([X.rings(d)[:, 1] for d in ORIGINS]); trmax = float(b4[np.isin(U4, dev) & SEL48].max())
    assert abs(trmax - TRMAX_REG) < 1e-9, trmax
    HO = np.isin(U4, held) & SEL
    P = {}
    for a in ODE:
        T = []
        for j, d in enumerate(ORIGINS):
            tt = np.full(n, np.nan)
            if d in ORIG96:
                z = np.load(CACHE / f"w96_{a}_d{d}.npz"); h = z["held"]; tt[h] = t90_96(z["P"].astype(float), ctx["org"][j]["y0"][h])
            T.append(tt)
        P[a] = np.concatenate(T)
    for a in DIRECT:
        P[a] = np.load(CACHE / f"w96_{a}.npy")
    P["CAP97"] = np.full(4 * n, float(H + 1))
    step_a = list(P)
    for a in LEARNED:
        f = CACHE / f"w96_{a}.npz"
        if f.exists():
            z = np.load(f); P[a] = np.concatenate([z[f"T{d}"] if d in ORIG96 else np.full(n, np.nan) for d in ORIGINS])
    missing = [a for a in LEARNED if a not in P]
    if missing and not partial:
        raise SystemExit(f"learned hosts missing: {missing} (use `score partial` for W1-W3)")
    ok = HO & np.isfinite(To) & np.all([np.isfinite(P[a]) for a in step_a], 0)
    bcl = np.digitize(b4, [0.05, trmax])
    subs = {"b<0.05": ok & (bcl == 0), "mid": ok & (bcl == 1), "beyond": ok & (bcl == 2), "all": ok}
    cens = To >= H + 1
    wavg = lambda v, q: float(np.average(v[q], weights=W[q])) if q.any() else float("nan")  # noqa: E731
    out = {"design": "registered W96 (notes/WINDOW96_SCOPE_20261217_ZH.md)", "window_h": H, "origins": list(ORIG96), "training_max": trmax,
           "rows": int(ok.sum()), "learned_missing": missing, "learned_nan_rows": {a: int((ok & ~np.isfinite(P[a])).sum()) for a in LEARNED if a in P},
           "bins": {}}
    for nm, s in subs.items():
        d = {"rows": int(s.sum()), "restored_rows": int((s & ~cens).sum()), "families": sorted(set(ctx["F4"][s].tolist())),
             "observed_not_restored_96_w": wavg(cens.astype(float), s), "observed_not_restored_48_w": wavg((To > 48).astype(float), s),
             "observed_t90_mean_w": wavg(To, s), "arms": {a: describe(P[a], To, W, s) for a in P}}
        out["bins"][nm] = d
    keys, g, counts = X.boot(ctx["R4"], ctx["F4"], ok)
    AE = {a: np.abs(P[a] - To) for a in P}
    G_ = lambda a, b, s: X.gain(AE[a], AE[b], s, W, g, counts)  # noqa: E731
    fams = sorted(set(ctx["F4"][ok].tolist()))

    def by_family(a, b, s):
        r = {}
        for f in fams:
            q = s & (ctx["F4"] == f)
            if q.any():
                r[f] = {"rows": int(q.sum()), "gain": float(1 - (W * AE[a])[q].sum() / (W * AE[b])[q].sum())}
        r["families_better"] = int(sum(v["gain"] > 0 for k, v in r.items() if isinstance(v, dict)))
        r["families"] = int(sum(isinstance(v, dict) for v in r.values()))
        return r

    bey, alls = subs["beyond"], subs["all"]
    w1_aft, w1_cap = G_("RKM", "AFT_burden", bey), G_("RKM", "CAP97", bey)
    aft_part = ("better than AFT" if w1_aft[1] > 0 else "worse than AFT" if w1_aft[2] < 0 else "tie with AFT")
    cap_part = "beats the cap rule" if w1_cap[1] > 0 else "still decided by the window (cap rule not beaten)"
    out["W1"] = {"RKM_vs_AFT_burden": w1_aft, "RKM_vs_CAP97": w1_cap, "aft_part": aft_part, "cap_part": cap_part,
                 "verdict": ("ESTABLISHED: the time change extrapolates restoration durations beyond the training burden (96 h), tuned AFT does not"
                             if (w1_aft[1] > 0 and w1_cap[1] > 0) else f"NOT established: {aft_part}; {cap_part}"),
                 "descriptive": {f"RKM_vs_{b}": G_("RKM", b, bey) for b in ("GBM_burden", "GBMlt_burden", "DHb", "AFT_none", "GBM_none")},
                 "by_family": {"RKM_vs_AFT_burden": by_family("RKM", "AFT_burden", bey), "RKM_vs_CAP97": by_family("RKM", "CAP97", bey)}}
    w2 = G_("RKM", "AFT_burden", alls)
    out["W2"] = {"RKM_vs_AFT_burden": w2, "reading": "better" if w2[1] > 0 else "worse" if w2[2] < 0 else "tie",
                 "by_family": by_family("RKM", "AFT_burden", alls), "descriptive": {f"RKM_vs_{b}": G_("RKM", b, alls) for b in ("GBM_burden", "GBMlt_burden", "DHb")}}
    out["W3"] = {"RKM_vs_RKpM_beyond": G_("RKM", "RKpM", bey), "RKM_vs_hostM_beyond": G_("RKM", "hostM", bey),
                 "RKM_vs_RKpM_all": G_("RKM", "RKpM", alls), "RKM_vs_hostM_all": G_("RKM", "hostM", alls)}
    out["restored_rows"] = {f"RKM_vs_{b}": G_("RKM", b, ok & ~cens) for b in ("AFT_burden", "GBM_burden", "CAP97")}
    if not missing:
        w4 = {}
        for Hh in ("GRU", "GNN"):
            okH = ok & np.isfinite(P[f"{Hh}t"]) & np.isfinite(P[f"{Hh}b"]) & np.isfinite(P[f"{Hh}tp"])
            b_, a_ = okH & (bcl == 2), okH
            c1, c2, c3 = G_(f"{Hh}t", f"{Hh}b", b_), G_(f"{Hh}t", "CAP97", b_), G_(f"{Hh}t", f"{Hh}b", a_)
            w4[Hh] = {"t_vs_b_beyond": c1, "t_vs_CAP97_beyond": c2, "t_vs_b_all": c3, "t_vs_tp_beyond": G_(f"{Hh}t", f"{Hh}tp", b_),
                      "t_vs_tp_all": G_(f"{Hh}t", f"{Hh}tp", a_), "b_vs_plain_beyond": G_(f"{Hh}b", Hh, b_),
                      "passes": bool(c1[1] > 0 and c2[1] > 0 and c3[1] > -0.10),
                      "by_family_t_vs_b_beyond": by_family(f"{Hh}t", f"{Hh}b", b_)}
            w4[Hh]["verdict"] = ("module holds on seed 0 (replication on seeds 1-2 required)" if w4[Hh]["passes"]
                                 else "module not established at 96 h")
        out["W4"] = w4
    (RES / "window96.json").write_text(json.dumps(out, indent=1) + "\n")
    f_ = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for nm, d in out["bins"].items():
        print(f"== {nm}: {d['rows']} rows ({d['restored_rows']} restored in 96 h), not restored 48 h {d['observed_not_restored_48_w']:.2f} / 96 h "
              f"{d['observed_not_restored_96_w']:.2f}, mean T {d['observed_t90_mean_w']:.1f}, families {d['families']}", flush=True)
        for a, m in d["arms"].items():
            print(f"   {a:12s} MAE {m['mae_w']:5.2f} | restored {m['mae_restored_w']:5.2f} | C {m['c_index']:.3f} | bal.acc 48 {m['bal_acc_48']:.2f} "
                  f"96 {m['bal_acc_96']:.2f} | pred not restored {m['pred_not_restored_w']:.2f}", flush=True)
    print("W1:", f_(w1_aft), f_(w1_cap), "->", out["W1"]["verdict"], flush=True)
    print("W1 descriptive:", {k: f_(v) for k, v in out["W1"]["descriptive"].items()}, flush=True)
    print("W1 by family:", json.dumps(out["W1"]["by_family"]), flush=True)
    print("W2:", f_(w2), out["W2"]["reading"], "| by family", json.dumps(out["W2"]["by_family"]), flush=True)
    print("W3:", {k: f_(v) for k, v in out["W3"].items()}, flush=True)
    print("restored rows:", {k: f_(v) for k, v in out["restored_rows"].items()}, flush=True)
    if "W4" in out:
        for Hh, v in out["W4"].items():
            print(f"W4 {Hh}:", {k: (f_(x) if isinstance(x, list) else x) for k, x in v.items() if k != "by_family_t_vs_b_beyond"}, flush=True)
            print(f"W4 {Hh} by family:", json.dumps(v["by_family_t_vs_b_beyond"]), flush=True)


if __name__ == "__main__":
    cmd = _ARGS[0]
    {"roll": lambda: roll(), "direct": lambda: direct(*_ARGS[1:]), "dh": lambda: dh(*_ARGS[1:]), "fit": lambda: fit(*_ARGS[1:]),
     "score": lambda: score(*_ARGS[1:])}[cmd]()
