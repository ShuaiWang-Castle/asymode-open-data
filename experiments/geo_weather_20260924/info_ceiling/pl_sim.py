"""PL: plasmode test at real signal strength (notes/PLASMODE_SCOPE_20261216_ZH.md, registered before any build or fit).

S1's micro-model for the focal county (Proposition 15), but the regional burden is the real ring burden (burden_v1D),
exogenous: neither the simulation nor the interventions change it. Worlds N / C / D as in S1; real XB split.

    python pl_sim.py gamma                             effect-matched contagion strength under the real burden (simulations only)
    python pl_sim.py build                             features_pl{N,C,D}.npz and burden_pl{N,C,D}.npz (the real rings, copied)
    python pl_sim.py roll <N|C|D> <rkbm|rkbf> [seed]   held-out exports; at +48 h also the counterfactuals off_r / off_u
    python pl_sim.py truth                             true effects of I_R and I_D on T90 (fluid recursion, real burden path)
    python pl_sim.py direct <N|C|D>                    AFT_burden / GBM_burden refitted on the world; effect of burden -> 0
    python pl_sim.py score [seed]                      readings (only after that seed's fits, exports, direct fits and truth)
    python pl_sim.py build_u | truth_u | score_u [seed]  amendment PL-U (hidden shock): sigma_U + NU/CU worlds, true effects, readings

LightGBM is imported first, and only for `direct` (two OpenMP runtimes crash on macOS otherwise; `roll` segfaulted with it loaded).
"""
from __future__ import annotations

import json
import sys

if len(sys.argv) > 1 and sys.argv[1] == "direct":
    import lightgbm  # noqa: F401  (direct fits only, loaded before torch; with LightGBM loaded, torch's threaded forward pass segfaults)

import numpy as np

import s1_sim as S
from evidence import CACHE, ORIGINS, RES
import screen

SPLIT = "splits_v1D_xb.json"
GAMMA_PL = 0.0258                  # effect-matched contagion strength from `gamma`, recorded in the note before any fit
T_ORIGIN = 120                     # window hour of the +48 h origin; the stock at the origin is P[:, 119]
FIRST_HOUR = 48                    # hour of column 0 of the real ring burden (col_origin 24 = hour 72)
J48 = ORIGINS.index(48)
CELLS = [(w, i) for w in "NCD" for i in ("IR", "ID")]
RHO_U, SHOCK_SEED = 0.6, 20261218  # PL-U (amendment): hidden restoration shock correlated with the burden
CELLS_U = [(w, i) for w in ("NU", "CU") for i in ("IR", "ID")]
META_U = CACHE / "pl_u_meta.json"  # sigma_U from build_u (recorded in the note before any PL-U fit)
ARMS = {"rkbm": "W+Cin+RKb", "rkbf": "W+Cin+RKb"}        # rkbf: the same arm trained with MSE (diagnostic PL-L)


# ---------------------------------------------------------------- the real burden as an exogenous input
def real_burden(hours=216):
    """Bx [n, hours, 3]: the burden used at step t is the real ring burden of hour t - 1 (S1's convention
    B[:, t] = b(P_{t-1})); zero for t <= FIRST_HOUR, where the real file has no column."""
    z = np.load(S.PANEL / "burden_v1D.npz"); r = z["rings"].astype(np.float64)
    assert int(z["col_origin"]) == 72 - FIRST_HOUR and r.shape[1] == hours - FIRST_HOUR
    Bx = np.zeros((r.shape[0], hours, 3))
    Bx[:, FIRST_HOUR + 1:] = r[:, :hours - FIRST_HOUR - 1]
    return Bx


def rates(I):
    lam_w = S.C_G * np.maximum(I["gust"] - S.G0, 0) ** 2 + S.CS_RATIO * S.C_G * 100 * I["ice"] + S.LAM_BKG
    a = S.A_CAP / (1 + np.exp(-(S.BETA0 + S.B_CUST * I["zc"][:, None] + S.B_DENS * I["zd"][:, None]
                                - S.B_WIND * np.maximum(I["gust"] - S.G_SLOW, 0) / 5)))
    return lam_w, a


def shock(Bx):
    """PL-U: eps_i = rho z_i + sqrt(1 - rho^2) xi_i; z = normal score of the rank of the mean real burden b_t . OMEGA over
    hours 49-215; xi iid N(0, 1) (seed SHOCK_SEED)."""
    from scipy.special import ndtri
    from scipy.stats import rankdata
    mb = (Bx[:, FIRST_HOUR + 1:216] @ S.OMEGA).mean(1); n = len(mb)
    z = ndtri((rankdata(mb) - 0.5) / n); xi = np.random.default_rng(SHOCK_SEED).standard_normal(n)
    return RHO_U * z + np.sqrt(1 - RHO_U ** 2) * xi


def sigma_u():
    return float(json.loads(META_U.read_text())["sigma_u"])


def rates_w(I, Bx, world, sig=None):
    """rates(); in the PL-U worlds (NU, CU) the search rate of every hour is multiplied by exp(-sigma_U eps_i)."""
    lam_w, a = rates(I)
    if world.endswith("U"):
        a = a * np.exp(-(sigma_u() if sig is None else sig) * shock(Bx))[:, None]
    return lam_w, a


def simulate(I, Bx, world, gamma=0.0, seed=S.SIM_SEED, sig=None):
    """S1's stochastic micro-model with the exogenous burden Bx; returns the stock P [n, 216]. world: N, C, D, NU, CU."""
    n, H = len(I["N"]), I["gust"].shape[1]
    lam_w, a = rates_w(I, Bx, world, sig); rng = np.random.default_rng(seed); world = world[0]
    P = np.zeros((n, H)); Nn = I["N"]
    X = np.round(Nn * S.LAM_BKG / (S.LAM_BKG + a[:, 0]))
    for t in range(H):
        p = X / Nn; b = Bx[:, t]
        lam = lam_w[:, t] + (gamma * (b @ S.OMEGA) if world == "D" else 0.0)
        u = 1 - np.exp(-lam)
        q = b @ S.KAPPA if world == "C" else 0.0
        rho = a[:, t] / ((1 + a[:, t] * S.KAPPA_L * p) * (1 + q))
        X = X - rng.binomial(X.astype(np.int64), np.clip(rho, 0, 1)) + rng.binomial((Nn - X).astype(np.int64), np.clip(u, 0, 1))
        P[:, t] = X / Nn
    return P


def gamma():
    """Bisection (common random numbers) for the contagion strength whose effect equals the congestion effect (S1's
    `gamma` with the real burden). Prints the matched value; no model, no reading."""
    I = S.inputs(); Bx = real_burden()
    PN = simulate(I, Bx, "N"); PC = simulate(I, Bx, "C")
    target = S.effect(I, PC, PN); lo, hi = np.log(1e-3), np.log(100.0)
    for _ in range(25):
        mid = 0.5 * (lo + hi); e = S.effect(I, simulate(I, Bx, "D", gamma=float(np.exp(mid))), PN)
        lo, hi = (mid, hi) if e < target else (lo, mid)
    g = float(np.exp(0.5 * (lo + hi)))
    eD = S.effect(I, simulate(I, Bx, "D", gamma=g), PN)
    print(f"congestion effect {target:.6f}; matched gamma {g:.4f} gives contagion effect {eD:.6f}", flush=True)


def build():
    assert GAMMA_PL is not None, "run `gamma` and record it in the note first"
    I = S.inputs(); F = I["F"]; Bx = real_burden(); zb = np.load(S.PANEL / "burden_v1D.npz")
    for world in "NCD":
        P = simulate(I, Bx, world, gamma=GAMMA_PL if world == "D" else 0.0)
        np.savez_compressed(S.PANEL / f"features_pl{world}.npz", **S.with_outcome(F, P))
        np.savez_compressed(S.PANEL / f"burden_pl{world}.npz", **{k: zb[k] for k in zb.files})
        print(f"world {world} written; calibration summaries {S.summaries(I, P)}", flush=True)


def build_u():
    """PL-U: bisection (common random numbers) for sigma_U so that the NU-vs-N effect equals the congestion effect (C vs N,
    real burden), then the NU and CU worlds. Prints sigma_U and calibration summaries; no model, no reading."""
    I = S.inputs(); F = I["F"]; Bx = real_burden(); zb = np.load(S.PANEL / "burden_v1D.npz")
    PN = simulate(I, Bx, "N"); target = S.effect(I, simulate(I, Bx, "C"), PN); lo, hi = np.log(1e-3), np.log(10.0)
    for _ in range(25):
        mid = 0.5 * (lo + hi); e = S.effect(I, simulate(I, Bx, "NU", sig=float(np.exp(mid))), PN)
        lo, hi = (mid, hi) if e < target else (lo, mid)
    sig = float(np.exp(0.5 * (lo + hi))); eps = shock(Bx); mb = (Bx[:, FIRST_HOUR + 1:216] @ S.OMEGA).mean(1)
    CACHE.mkdir(exist_ok=True)
    META_U.write_text(json.dumps({"sigma_u": sig, "rho": RHO_U, "shock_seed": SHOCK_SEED, "target_effect": target,
                                  "corr_eps_rank_burden": float(np.corrcoef(eps, np.argsort(np.argsort(mb)))[0, 1])}) + "\n")
    print(f"congestion effect {target:.6f}; matched sigma_U {sig:.4f} gives NU effect {S.effect(I, simulate(I, Bx, 'NU'), PN):.6f}", flush=True)
    for world in ("NU", "CU"):
        P = simulate(I, Bx, world)
        np.savez_compressed(S.PANEL / f"features_pl{world}.npz", **S.with_outcome(F, P))
        np.savez_compressed(S.PANEL / f"burden_pl{world}.npz", **{k: zb[k] for k in zb.files})
        print(f"world {world} written; calibration summaries {S.summaries(I, P)}", flush=True)


# ---------------------------------------------------------------- exports (after the fits)
def units():
    sp = json.loads((S.HERE / SPLIT).read_text())
    return np.array(sp["xb"]["1"]["dev"]), np.array(sp["xb"]["1"]["outer"])


def label_of(world, arm, seed="0"):
    return f"pl{world}_{arm}_s{seed}"


def cache_of(world, arm, seed="0"):
    return CACHE / f"pl_{world}_{arm}_s{seed}.npz"


def roll(world, arm, seed="0"):
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    data = f"pl{world}"; F0 = screen.load(data); dev, held = units()
    ck = torch.load(S.RUNS / label_of(world, arm, seed) / "fold01" / "final.pt", weights_only=False); assert ck["arm"] == ARMS[arm]
    out = {}
    for d in ORIGINS:
        Fe = screen.attach_burden(screen.shift_origin(F0, d), data, d, "real")
        e = G.Engine(Fe, dev[:64], None, 0, ARMS[arm]); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        rk = e.model.rest; rk.open = True
        out[f"P{d}"] = G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]
        if d == 48:
            rk.off_r = True; out["P48_off_r"] = G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]; rk.off_r = False
            rk.off_u = True; out["P48_off_u"] = G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]; rk.off_u = False
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cache_of(world, arm, seed), held=held, **out)
    print(f"pl {world} {arm} seed {seed} exported", flush=True)


# ---------------------------------------------------------------- true effects
def fluid_from(I, Bx, world, P0, no_q=False, no_contagion=False, hours=48):
    """Deterministic recursion of the world's micro-model from P0 (hour T_ORIGIN - 1), the real burden path. In NU / CU the
    hidden shock stays under both interventions (it is neither congestion nor contagion)."""
    lam_w, a = rates_w(I, Bx, world); world = world[0]
    p = P0.astype(np.float64).copy(); out = np.zeros((len(p), hours))
    for k in range(hours):
        t = T_ORIGIN + k; b = Bx[:, t]
        lam = lam_w[:, t] + (GAMMA_PL * (b @ S.OMEGA) if (world == "D" and not no_contagion) else 0.0)
        u = 1 - np.exp(-lam)
        q = b @ S.KAPPA if (world == "C" and not no_q) else 0.0
        rho = a[:, t] / ((1 + a[:, t] * S.KAPPA_L * p) * (1 + q))
        p = p - p * rho + (1 - p) * u
        out[:, k] = p
    return out


def truth():
    """True T90 effects of I_R (q = 0) and I_D (no contagion) and the true channel deltas mean_t |fact - off| per unit."""
    from post_onset import etr
    assert GAMMA_PL is not None
    I = S.inputs(); Bx = real_burden(); dev, held = units(); res = {}
    for world in "NCD":
        P = np.load(S.PANEL / f"features_pl{world}.npz")["y_full"].astype(np.float64); y0 = P[:, T_ORIGIN - 1]
        paths = {k: fluid_from(I, Bx, world, y0, **kw) for k, kw in (("fact", {}), ("IR", dict(no_q=True)), ("ID", dict(no_contagion=True)))}
        T = {k: etr(v, y0, .1, 48) for k, v in paths.items()}
        for i in ("IR", "ID"):
            e = np.full(len(y0), np.nan); e[held] = (T[i] - T["fact"])[held]; res[f"{world}_{i}"] = e
        res[f"{world}_dr"] = np.abs(paths["fact"] - paths["IR"]).mean(1); res[f"{world}_du"] = np.abs(paths["fact"] - paths["ID"]).mean(1)
        print(f"world {world}: true effects computed", flush=True)
    CACHE.mkdir(exist_ok=True); np.savez_compressed(CACHE / "pl_truth.npz", **res)


def truth_u():
    """PL-U: as truth() for NU and CU; the hidden shock stays on in the factual and both intervention paths."""
    from post_onset import etr
    I = S.inputs(); Bx = real_burden(); dev, held = units(); res = {}
    for world in ("NU", "CU"):
        P = np.load(S.PANEL / f"features_pl{world}.npz")["y_full"].astype(np.float64); y0 = P[:, T_ORIGIN - 1]
        paths = {k: fluid_from(I, Bx, world, y0, **kw) for k, kw in (("fact", {}), ("IR", dict(no_q=True)), ("ID", dict(no_contagion=True)))}
        T = {k: etr(v, y0, .1, 48) for k, v in paths.items()}
        for i in ("IR", "ID"):
            e = np.full(len(y0), np.nan); e[held] = (T[i] - T["fact"])[held]; res[f"{world}_{i}"] = e
        res[f"{world}_dr"] = np.abs(paths["fact"] - paths["IR"]).mean(1); res[f"{world}_du"] = np.abs(paths["fact"] - paths["ID"]).mean(1)
        print(f"world {world}: true effects computed", flush=True)
    CACHE.mkdir(exist_ok=True); np.savez_compressed(CACHE / "pl_truth_u.npz", **res)


# ---------------------------------------------------------------- direct models refitted on a world (as S2)
def ctx_of(world):
    from post_onset import etr
    F0 = screen.load(f"pl{world}"); org = []
    for d in ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        org.append(dict(y0=y0, sel=(y0 >= .01) & (m[:, :48].sum(1) > 0), To=etr(np.where(m > 0, y, np.inf), y0, .1, 48)))
    return dict(n=len(F0["w"]), w=F0["w"].astype(float), reg=F0["regime"].astype(str), fam=F0["family"].astype(str), org=org, F0=F0)


def features_of(ctx, world):
    """s2_intervention.features_world with the world's stock and the (real) burden of burden_pl<world>."""
    from baselines import OUT
    from post_onset import b_block
    from probe import load_static
    s, F0, n = load_static(), ctx["F0"], ctx["n"]
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    zb = np.load(S.PANEL / f"burden_pl{world}.npz"); c0 = int(zb["col_origin"])
    cols = list(s["Bcols"].astype(str)); blk = {k: [] for k in "SBHW"}
    for j, d in enumerate(ORIGINS):
        hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool))
        Bn = b_block(s, hist).astype(float); y0 = ctx["org"][j]["y0"]
        oh = np.zeros((n, 4)); oh[:, j] = 1
        blk["S"].append(np.column_stack([y0, np.log(np.clip(y0, 1e-4, None)), Bn[:, [cols.index(c) for c in ("log_cust", "reg_tropical", "reg_winter",
                                         "reg_synoptic_wind", "reg_convective", "reg_heavy_rain", "month_sin", "month_cos")]], oh]))
        blk["B"].append(np.log1p(100.0 * np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float))))
        blk["H"].append(Bn[:, [cols.index(c) for c in ("prefix_p_max_prefix", "prefix_p_mean_66_71", "prefix_p_trend_65_71", "prefix_prefix_active_share")]])
        wl = []
        for L in (24, 48):
            seg = Wh[:, d:d + L]
            wl += [seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1), np.log1p(np.clip(seg[:, :, wc.index("gust_excess_energy")].max(1), 0, None)),
                   np.log1p(np.clip(seg[:, :, wc.index("precip")].sum(1), 0, None)), np.log1p(np.clip(seg[:, :, wc.index("snowfall")].sum(1), 0, None)),
                   seg[:, :, wc.index("t2m_c")].min(1)]
        blk["W"].append(np.column_stack(wl))
    return {k: np.concatenate(v).astype(float) for k, v in blk.items()}


def direct(world):
    """As s2_intervention.direct (nested family CV, burden input sets, same grids) on the PL world and the real XB split."""
    from baselines import AFT_DISTS, AFT_LAMBDAS, GBM_GRID, GBM_ROUNDS, SETS, aft_fit, aft_predict, design, gbm_fit_predict, inner_splits, standardise
    ctx = ctx_of(world); n = ctx["n"]; W4 = np.tile(ctx["w"], 4); fam_u = ctx["fam"]
    To = np.concatenate([o["To"] for o in ctx["org"]]); SEL = np.concatenate([o["sel"] for o in ctx["org"]])
    blk = features_of(ctx, world); U4 = np.tile(np.arange(n), 4); dev, held = units()
    tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
    g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, 0); g4 = g_u[U4]
    blk0 = dict(blk); blk0["B"] = np.zeros_like(blk["B"])
    out, chosen, sets = {}, {}, SETS["burden"]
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
    si, nl, md, r = min(sc, key=sc.get); X, X0 = design(blk, sets[si]), design(blk0, sets[si])
    Xte = np.concatenate([X[te], X0[te]]); P = gbm_fit_predict(X[tr_u], To[tr_u], W4[tr_u], Xte, nl, md)[r]
    for k, v in (("GBM_burden", P[:te.sum()]), ("GBM_burden_b0", P[te.sum():])):
        o = np.full(4 * n, np.nan); o[te] = v; out[k] = o
    chosen["GBM_burden"] = {"inputs": "+".join(sets[si]), "num_leaves": nl, "min_data_in_leaf": md, "rounds": r}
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
    si, dist, lam = min(sc, key=sc.get); X, X0 = design(blk, sets[si]), design(blk0, sets[si])
    Xa, Xb = standardise(X[tr_u], X[te]); _, Xb0 = standardise(X[tr_u], X0[te]); p, ok = aft_fit(Xa, To[tr_u], W4[tr_u], dist, lam)
    for k, Xv in (("AFT_burden", Xb), ("AFT_burden_b0", Xb0)):
        o = np.full(4 * n, np.nan); o[te] = aft_predict(p, Xv, dist); out[k] = o
    chosen["AFT_burden"] = {"inputs": "+".join(sets[si]), "dist": dist, "lambda": lam, "converged_final": bool(ok)}
    CACHE.mkdir(exist_ok=True); np.savez_compressed(CACHE / f"pl_direct_{world}.npz", **out)
    (CACHE / f"pl_direct_{world}.json").write_text(json.dumps(chosen) + "\n")
    print(f"pl world {world}: direct fits done {chosen}", flush=True)       # chosen settings only, no error values


# ---------------------------------------------------------------- readings (only after that seed's fits, exports, direct fits and truth)
def channel_deltas(world, arm, ctx, held, seed="0"):
    z = np.load(cache_of(world, arm, seed)); sel = ctx["org"][J48]["sel"][held]; w = ctx["w"][held][sel]
    dr = np.abs(z["P48"] - z["P48_off_r"]).mean(1)[sel]; du = np.abs(z["P48"] - z["P48_off_u"]).mean(1)[sel]
    return float(np.average(dr, weights=w)), float(np.average(du, weights=w))


def attribution(D):
    dr = {w: D[w][0] for w in "NCD"}; du = {w: D[w][1] for w in "NCD"}
    a_C, a_D = dr["C"] >= 3 * du["C"], du["D"] >= 3 * dr["D"]
    a_N = max(dr["N"], du["N"]) <= 0.25 * min(dr["C"], du["D"])
    return {"C_restoration_ge_3x": bool(a_C), "D_damage_ge_3x": bool(a_D), "N_both_small": bool(a_N), "PASS": bool(a_C and a_D and a_N), "dr": dr, "du": du}


def score(seed="0"):
    import extrapolation as X
    from evidence import t90_of
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    rd = lambda v: "PASS" if v[1] > 0 else "FAIL" if v[2] < 0 else "TIE"  # noqa: E731
    tr = np.load(CACHE / "pl_truth.npz"); dev, held = units()
    pred, rows, keep, D, DL, TRUE = {}, {}, {}, {}, {}, {}
    for world in "NCD":
        ctx = ctx_of(world); keep[world] = ctx; n = ctx["n"]; y0 = ctx["org"][J48]["y0"]; sel = ctx["org"][J48]["sel"]
        r = np.zeros(n, bool); r[held] = sel[held]; rows[world] = r
        D[world] = channel_deltas(world, "rkbm", ctx, held, seed)
        if str(seed) == "0" and cache_of(world, "rkbf", "0").exists():
            DL[world] = channel_deltas(world, "rkbf", ctx, held, "0")
        TRUE[world] = (float(np.average(tr[f"{world}_dr"][r], weights=ctx["w"][r])), float(np.average(tr[f"{world}_du"][r], weights=ctx["w"][r])))
        z = np.load(cache_of(world, "rkbm", seed)); h = z["held"]
        T = {k: np.full(n, np.nan) for k in ("f", "r", "u")}
        T["f"][h] = t90_of(z["P48"].astype(float), y0[h]); T["r"][h] = t90_of(z["P48_off_r"].astype(float), y0[h]); T["u"][h] = t90_of(z["P48_off_u"].astype(float), y0[h])
        pred[(world, "rkbm", "IR")] = T["r"] - T["f"]; pred[(world, "rkbm", "ID")] = T["u"] - T["f"]
        dz = np.load(CACHE / f"pl_direct_{world}.npz")
        for m in ("AFT_burden", "GBM_burden"):
            eff = (dz[f"{m}_b0"] - dz[m])[J48 * n:(J48 + 1) * n]
            pred[(world, m, "IR")] = eff; pred[(world, m, "ID")] = eff
        for i in ("IR", "ID"):
            pred[(world, "zero", i)] = np.zeros(n)
    models = ("rkbm", "AFT_burden", "GBM_burden", "zero")
    n = keep["N"]["n"]; w = keep["N"]["w"]
    E = {m: np.concatenate([np.abs(pred[(wd, m, i)] - tr[f"{wd}_{i}"]) for wd, i in CELLS]) for m in models}
    ok = np.concatenate([rows[wd] for wd, _ in CELLS]) & np.all([np.isfinite(v) for v in E.values()], 0)
    W6, R6, F6 = np.tile(w, 6), np.tile(keep["N"]["reg"], 6), np.tile(keep["N"]["fam"], 6)
    keys, g, counts = X.boot(R6, F6, ok)
    G = lambda a, b: X.gain(E[a], E[b], ok, W6, g, counts)  # noqa: E731
    pooled = {m: float(np.average(E[m][ok], weights=W6[ok])) for m in models}
    best = min(("AFT_burden", "GBM_burden"), key=lambda m: pooled[m])
    gz, gd = G("rkbm", "zero"), G("rkbm", best)
    cell = {}
    for c, (wd, i) in enumerate(CELLS):
        sub = np.zeros(6 * n, bool); sub[c * n:(c + 1) * n] = ok[c * n:(c + 1) * n]
        cell[f"{wd}_{i}"] = {"rows": int(sub.sum()), "true_mean_h": float(np.average(tr[f"{wd}_{i}"][rows[wd]], weights=w[rows[wd]])),
                             "pred_mean_h": {m: float(np.average(pred[(wd, m, i)][rows[wd]], weights=w[rows[wd]])) for m in models},
                             "err_h": {m: float(np.average(E[m][sub], weights=W6[sub])) for m in models}}
    res = {"design": "registered (notes/PLASMODE_SCOPE_20261216_ZH.md)", "seed": int(seed), "gamma_pl": GAMMA_PL,
           "pooled_err_h": pooled, "best_direct": best, "PLz": gz, "PLz_reading": rd(gz), "PLd": gd, "PLd_reading": rd(gd),
           "seed0_rule_passed": bool(rd(gz) == "PASS" and rd(gd) == "PASS") if str(seed) == "0" else None,
           "PLa": {**attribution(D), "recovery_fraction": {wd: {"restoration": D[wd][0] / TRUE[wd][0] if TRUE[wd][0] > 0 else None,
                                                                 "damage": D[wd][1] / TRUE[wd][1] if TRUE[wd][1] > 0 else None} for wd in "NCD"},
                   "true_deltas": {wd: {"restoration": TRUE[wd][0], "damage": TRUE[wd][1]} for wd in "NCD"}},
           "PLL": attribution(DL) if len(DL) == 3 else None, "PLc": cell}
    for wd in "NCD":
        res.setdefault("coefficients", {})[wd] = {k: json.loads((S.RUNS / label_of(wd, "rkbm", seed) / "fold01" / "DONE.json").read_text()).get(k)
                                                  for k in ("rest_kappa_l", "rest_kappa_b", "rest_damage_coef")}
    (RES / f"pl_seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"seed {seed} pooled effect error (h):", {m: round(v, 3) for m, v in pooled.items()}, "| best direct", best)
    print(f"PL-z: {fmt(gz)} -> {rd(gz)} | PL-d: {fmt(gd)} -> {rd(gd)}")
    print("PL-a:", res["PLa"]); print("PL-L:", res["PLL"])
    for k, v in cell.items():
        print(k, "true %.2f h" % v["true_mean_h"], {m: round(x, 2) for m, x in v["pred_mean_h"].items()})


def score_u(seed="0"):
    """PL-U readings (amendment): PL-U-z, PL-U-d over the four cells NU/CU x I_R/I_D; PL-U-a = NU's restoration-channel
    effect and its ratio to C's (same seed)."""
    import extrapolation as X
    from evidence import t90_of
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    rd = lambda v: "PASS" if v[1] > 0 else "FAIL" if v[2] < 0 else "TIE"  # noqa: E731
    tr = np.load(CACHE / "pl_truth_u.npz"); dev, held = units()
    pred, rows, keep, D = {}, {}, {}, {}
    for world in ("NU", "CU"):
        ctx = ctx_of(world); keep[world] = ctx; n = ctx["n"]; y0 = ctx["org"][J48]["y0"]; sel = ctx["org"][J48]["sel"]
        r = np.zeros(n, bool); r[held] = sel[held]; rows[world] = r
        D[world] = channel_deltas(world, "rkbm", ctx, held, seed)
        z = np.load(cache_of(world, "rkbm", seed)); h = z["held"]
        T = {k: np.full(n, np.nan) for k in ("f", "r", "u")}
        T["f"][h] = t90_of(z["P48"].astype(float), y0[h]); T["r"][h] = t90_of(z["P48_off_r"].astype(float), y0[h]); T["u"][h] = t90_of(z["P48_off_u"].astype(float), y0[h])
        pred[(world, "rkbm", "IR")] = T["r"] - T["f"]; pred[(world, "rkbm", "ID")] = T["u"] - T["f"]
        dz = np.load(CACHE / f"pl_direct_{world}.npz")
        for m in ("AFT_burden", "GBM_burden"):
            eff = (dz[f"{m}_b0"] - dz[m])[J48 * n:(J48 + 1) * n]
            pred[(world, m, "IR")] = eff; pred[(world, m, "ID")] = eff
        for i in ("IR", "ID"):
            pred[(world, "zero", i)] = np.zeros(n)
    ctxC = ctx_of("C"); dC = channel_deltas("C", "rkbm", ctxC, held, seed)
    models = ("rkbm", "AFT_burden", "GBM_burden", "zero")
    n = keep["NU"]["n"]; w = keep["NU"]["w"]
    E = {m: np.concatenate([np.abs(pred[(wd, m, i)] - tr[f"{wd}_{i}"]) for wd, i in CELLS_U]) for m in models}
    ok = np.concatenate([rows[wd] for wd, _ in CELLS_U]) & np.all([np.isfinite(v) for v in E.values()], 0)
    W4, R4, F4 = np.tile(w, 4), np.tile(keep["NU"]["reg"], 4), np.tile(keep["NU"]["fam"], 4)
    keys, g, counts = X.boot(R4, F4, ok)
    G = lambda a, b: X.gain(E[a], E[b], ok, W4, g, counts)  # noqa: E731
    pooled = {m: float(np.average(E[m][ok], weights=W4[ok])) for m in models}
    best = min(("AFT_burden", "GBM_burden"), key=lambda m: pooled[m])
    gz, gd = G("rkbm", "zero"), G("rkbm", best)
    cell = {}
    for c, (wd, i) in enumerate(CELLS_U):
        sub = np.zeros(4 * n, bool); sub[c * n:(c + 1) * n] = ok[c * n:(c + 1) * n]
        cell[f"{wd}_{i}"] = {"rows": int(sub.sum()), "true_mean_h": float(np.average(tr[f"{wd}_{i}"][rows[wd]], weights=w[rows[wd]])),
                             "pred_mean_h": {m: float(np.average(pred[(wd, m, i)][rows[wd]], weights=w[rows[wd]])) for m in models},
                             "err_h": {m: float(np.average(E[m][sub], weights=W4[sub])) for m in models}}
    res = {"design": "registered (notes/PLASMODE_SCOPE_20261216_ZH.md, amendment PL-U)", "seed": int(seed), "meta": json.loads(META_U.read_text()),
           "pooled_err_h": pooled, "best_direct": best, "PLUz": gz, "PLUz_reading": rd(gz), "PLUd": gd, "PLUd_reading": rd(gd),
           "PLUa": {"dr_NU": D["NU"][0], "du_NU": D["NU"][1], "dr_CU": D["CU"][0], "du_CU": D["CU"][1], "dr_C": dC[0],
                    "NU_restoration_share_of_C": D["NU"][0] / dC[0] if dC[0] > 0 else None},
           "PLUc": cell}
    for wd in ("NU", "CU"):
        res.setdefault("coefficients", {})[wd] = {k: json.loads((S.RUNS / label_of(wd, "rkbm", seed) / "fold01" / "DONE.json").read_text()).get(k)
                                                  for k in ("rest_kappa_l", "rest_kappa_b", "rest_damage_coef")}
    (RES / f"pl_u_seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"PL-U seed {seed} pooled effect error (h):", {m: round(v, 3) for m, v in pooled.items()}, "| best direct", best)
    print(f"PL-U-z: {fmt(gz)} -> {rd(gz)} | PL-U-d: {fmt(gd)} -> {rd(gd)}")
    print("PL-U-a:", res["PLUa"])
    for k, v in cell.items():
        print(k, "true %.2f h" % v["true_mean_h"], {m: round(x, 2) for m, x in v["pred_mean_h"].items()})


if __name__ == "__main__":
    _ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
    {"gamma": gamma, "build": build, "roll": roll, "truth": truth, "direct": direct, "score": score,
     "build_u": build_u, "truth_u": truth_u, "score_u": score_u}[_ARGS[0]](*_ARGS[1:])
