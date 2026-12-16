"""S1: semi-synthetic channel recovery (notes/S1_CHANNEL_RECOVERY_SCOPE_20261215_ZH.md, registered before calibration).

The real panel's inputs (county-events, centroids, customers, hourly weather, observation masks, design weights) are kept;
the outage stock is replaced by a simulation of the shared-crew micro-model (Proposition 15) in three worlds:
  N  no coupling          damage lam_w + lam_bkg              restoration a / ((1 + a kL p)(1 + 0))
  C  congestion            as N                                restoration a / ((1 + a kL p)(1 + sum_k kappa_k b_k))
  D  contagion             lam_w + lam_bkg + gamma sum_k w_k b_k   restoration as N
b_k = customer-weighted outage share of the storm's other panel county-events in distance ring k in the previous hour.

    python s1_sim.py calibrate            grid over (c_g, beta_0) in world N; prints only the calibration summaries
    python s1_sim.py gamma                effect-matched contagion strength (bisection, common random numbers)
    python s1_sim.py build                writes features_s1{N,C,D}.npz and burden_s1{N,C,D}.npz
    python s1_sim.py split                held-out families from world N's burden (the XB rule, six families)
    python s1_sim.py roll <world> <arm>   exports held-out paths (and the two counterfactuals for RKb) at the four origins
    python s1_sim.py score                readings (only after every fit has finished)
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import screen  # noqa: E402
from evidence import CACHE, ORIGINS, RES, ROOT  # noqa: E402

HERE = __import__("pathlib").Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "interim" / "panel_v1"
SPLIT = "splits_s1_xb.json"
SIM_SEED = 20261216
KAPPA_L, KAPPA = 10.27, np.array([7.02, 15.16, 11.11])        # the registered N1 fold-1 RKM fit (seed 0), real data
OMEGA = KAPPA / KAPPA.sum()
LAM_BKG, A_CAP, G0, G_SLOW = 2e-4, 0.5, 12.0, 15.0
B_CUST, B_DENS, B_WIND = 0.5, 0.3, 0.5
RING_KM = (50, 150, 300)
TARGETS = dict(peak_share=0.47, rows48=407, nr48=0.32)          # real panel (computed 12-15 from features_v1D)
CS_RATIO = 0.729                                                 # c_s = CS_RATIO * c_g * 100 = 72.9 c_g (amendment 1: equal 99th percentiles of the two damage channels)


# ---------------------------------------------------------------- inputs
def inputs():
    F = screen.load("v1D")
    dn = [str(c) for c in F["damage_features"]]; rn = [str(c) for c in F["recovery_features"]]
    gust = F["xu"][:, :, dn.index("gust")].astype(np.float64)
    ice = np.clip(F["xu"][:, :, dn.index("snow_ice_load")].astype(np.float64), 0, None)
    lc = F["xr"][:, 0, rn.index("log_cust")].astype(np.float64); ld = F["xr"][:, 0, rn.index("log_pop_density")].astype(np.float64)
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)  # noqa: E731
    import pandas as pd
    st = pd.read_parquet(ROOT / "data" / "interim" / "panel_v1" / "county_statics_v1.parquet")[["fips", "lat", "lon"]]
    m = {str(f): (float(a), float(b)) for f, a, b in zip(st["fips"], st["lat"], st["lon"])}
    ll = np.array([m[str(f)] for f in F["fips"]])
    return dict(F=F, gust=np.nan_to_num(gust), ice=np.nan_to_num(ice), zc=np.nan_to_num(z(lc)), zd=np.nan_to_num(z(ld)),
                N=F["cust"].astype(np.float64), ll=ll, ev=F["event"].astype(str))


def ring_mats(I):
    """Per storm: local unit indices and, per ring, the customer-weight matrix W_k (row i: other units j in ring k,
    weight N_j / sum N_j over the ring; zero rows if the ring is empty)."""
    out = []
    for e in np.unique(I["ev"]):
        loc = np.where(I["ev"] == e)[0]; ll = np.radians(I["ll"][loc])
        a = (np.sin((ll[:, None, 0] - ll[None, :, 0]) / 2) ** 2
             + np.cos(ll[:, None, 0]) * np.cos(ll[None, :, 0]) * np.sin((ll[:, None, 1] - ll[None, :, 1]) / 2) ** 2)
        D = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1))); np.fill_diagonal(D, np.inf)
        Ws, lo = [], 0.0
        for hi in RING_KM:
            M = ((D >= lo) & (D < hi)).astype(np.float64) * I["N"][loc][None, :]
            s = M.sum(1, keepdims=True); Ws.append(np.where(s > 0, M / np.where(s > 0, s, 1), 0.0)); lo = hi
        out.append((loc, np.stack(Ws)))
    return out


# ---------------------------------------------------------------- simulator (Proposition 15 micro-model)
def simulate(I, R, world, c_g, beta0, gamma=0.0, seed=SIM_SEED, deterministic=False):
    """Returns P [n, 216] (stock) and B [n, 216, 3] (ring burden of the previous hour, i.e. B[:, t] = b(P_{t-1}))."""
    n, H = len(I["N"]), I["gust"].shape[1]
    lam_w = c_g * np.maximum(I["gust"] - G0, 0) ** 2 + CS_RATIO * c_g * 100 * I["ice"] + LAM_BKG
    a = A_CAP / (1 + np.exp(-(beta0 + B_CUST * I["zc"][:, None] + B_DENS * I["zd"][:, None]
                              - B_WIND * np.maximum(I["gust"] - G_SLOW, 0) / 5)))
    rng = np.random.default_rng(seed)
    P = np.zeros((n, H)); B = np.zeros((n, H, 3)); Nn = I["N"]
    X = np.round(Nn * LAM_BKG / (LAM_BKG + a[:, 0]))
    for t in range(H):
        p = X / Nn
        b = np.zeros((n, 3))
        for loc, W in R:
            b[loc] = np.einsum("kij,j->ik", W, p[loc])
        B[:, t] = b
        lam = lam_w[:, t] + (gamma * (b @ OMEGA) if world == "D" else 0.0)
        u = 1 - np.exp(-lam)
        q = b @ KAPPA if world == "C" else 0.0
        rho = a[:, t] / ((1 + a[:, t] * KAPPA_L * p) * (1 + q))
        if deterministic:
            X = X - X * rho + (Nn - X) * u
        else:
            X = X - rng.binomial(X.astype(np.int64), np.clip(rho, 0, 1)) + rng.binomial((Nn - X).astype(np.int64), np.clip(u, 0, 1))
        P[:, t] = X / Nn
    return P, B


def summaries(I, P):
    """Calibration summaries against the real panel (no model, no reading)."""
    from post_onset import etr
    F = I["F"]; obs = F["obs_full"].astype(bool)
    pk = np.max(np.where(obs, P, -1), 1)
    G = with_outcome(F, P)
    Fs = screen.shift_origin(G, 48); sel = (Fs["y0"] >= .01) & (Fs["m"][:, :48].sum(1) > 0)
    To = etr(np.where(Fs["m"] > 0, Fs["y"], np.inf), Fs["y0"], .1, 48)
    return dict(peak_share=float(np.mean(pk >= .01)), rows48=int(sel.sum()), nr48=float(np.mean(To[sel] >= 49)) if sel.any() else np.nan,
                peak_p90=float(np.percentile(pk, 90)))


def with_outcome(F, P):
    """The panel with the simulated stock: y_full, y, y0 and the five history inputs of x^R (as the panel builder)."""
    G = dict(F); obs = F["obs_full"].astype(bool)
    G["y_full"] = P.astype(F["y_full"].dtype)
    G["y"] = P[:, 72:].astype(F["y"].dtype)
    G["y0"] = np.where(obs[:, 71], P[:, 71], 0.0).astype(F["y0"].dtype)
    names = [str(c) for c in F["recovery_features"]]; cols = [names.index(c) for c in screen.HIST]
    hist = screen.hist_features(P[:, :72].astype(np.float64), obs[:, :72])
    xr = F["xr"].copy(); xr[:, :, cols] = hist[:, None, :].astype(xr.dtype); G["xr"] = xr
    return G


GRID_1 = ((2e-4, 4e-4, 8e-4, 1.6e-3), (-3.0, -2.0, -1.0, 0.0))       # first grid (12-15 22:04): no point within tolerance
GRID_2 = ((1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4), (-1.0, -0.5, 0.0, 0.5))   # extended toward weaker damage / faster restoration
GRID_3 = ((4e-5, 5e-5, 6e-5), (0.1, 0.2, 0.3, 0.4))                  # refined around the closest point of grid 2


def calibrate(grid="2"):
    I = inputs(); R = ring_mats(I)
    best = None
    cgs, b0s = {"1": GRID_1, "2": GRID_2, "3": GRID_3}[grid]
    for c_g in cgs:
        for beta0 in b0s:
            s = summaries(I, simulate(I, R, "N", c_g, beta0)[0])
            ok = abs(s["peak_share"] - TARGETS["peak_share"]) <= .05 and abs(s["rows48"] / TARGETS["rows48"] - 1) <= .25 and abs(s["nr48"] - TARGETS["nr48"]) <= .05
            loss = abs(s["peak_share"] - .47) / .05 + abs(s["rows48"] / 407 - 1) / .25 + abs(s["nr48"] - .32) / .05
            print(f"c_g {c_g:.1e} beta0 {beta0:+.1f}: peak>=1% {s['peak_share']:.3f}  rows+48 {s['rows48']}  not-reached {s['nr48']:.3f}  peak p90 {s['peak_p90']:.3f}  {'OK' if ok else ''}", flush=True)
            if best is None or loss < best[0]:
                best = (loss, c_g, beta0)
    print("closest:", best, flush=True)


# ---------------------------------------------------------------- calibrated world (amendment 2)
C_G, BETA0 = 4e-5, 0.1            # the in-tolerance grid point closest to the targets (grids 1-3)
GAMMA = 0.0416                    # effect-matched contagion strength from `gamma` (amendment 2)
EFFECT_HOURS = slice(120, 168)    # the 48 h after the +48 h origin


def effect(I, P, Q):
    """Design-weighted mean over all county-events of mean_t |P - Q| over EFFECT_HOURS."""
    return float(np.average(np.abs(P[:, EFFECT_HOURS] - Q[:, EFFECT_HOURS]).mean(1), weights=I["F"]["w"].astype(float)))


def gamma():
    I = inputs(); R = ring_mats(I)
    PN = simulate(I, R, "N", C_G, BETA0)[0]; PC = simulate(I, R, "C", C_G, BETA0)[0]
    target = effect(I, PC, PN); lo, hi = np.log(1e-3), np.log(100.0)
    for _ in range(25):
        mid = 0.5 * (lo + hi); e = effect(I, simulate(I, R, "D", C_G, BETA0, gamma=float(np.exp(mid)))[0], PN)
        lo, hi = (mid, hi) if e < target else (lo, mid)
    g = float(np.exp(0.5 * (lo + hi)))
    eD = effect(I, simulate(I, R, "D", C_G, BETA0, gamma=g)[0], PN)
    print(f"congestion effect {target:.6f}; matched gamma {g:.4f} gives contagion effect {eD:.6f}", flush=True)


def burden_of(R, P, hours):
    """rings [n, len(hours), 3]: customer-weighted outage share of the storm's other units in each ring at each hour."""
    out = np.zeros((P.shape[0], len(hours), 3))
    for loc, W in R:
        out[loc] = np.einsum("kij,jt->itk", W, P[loc][:, hours])
    return out


def build():
    assert GAMMA is not None, "run `gamma` and record it (amendment 2) first"
    I = inputs(); R = ring_mats(I); F = I["F"]
    zb = np.load(PANEL / "burden_v1D.npz")
    for world in "NCD":
        P, _ = simulate(I, R, world, C_G, BETA0, gamma=GAMMA if world == "D" else 0.0)
        G = with_outcome(F, P)
        np.savez_compressed(PANEL / f"features_s1{world}.npz", **G)
        rings = burden_of(R, P, np.arange(48, 216)).astype(np.float32)
        np.savez_compressed(PANEL / f"burden_s1{world}.npz", rings=rings, col_origin=np.int64(24), fips=zb["fips"], system=zb["system"],
                            ring_km=np.asarray(RING_KM))
        print(f"world {world} written", flush=True)


def split():
    """The XB rule on world N's burden: families ranked by their maximum 50-150 km burden in the hour before any of the
    four origins; the top six are held out (as XB)."""
    fam = np.load(PANEL / "features_s1N.npz")["family"].astype(str)
    z = np.load(PANEL / "burden_s1N.npz"); r2 = np.max([z["rings"][:, int(z["col_origin"]) + d - 1, 1] for d in ORIGINS], 0)
    fmax = {f: float(r2[fam == f].max()) for f in np.unique(fam)}
    ranked = sorted(fmax, key=lambda f: -fmax[f]); ho = sorted(ranked[:6])
    outer, dev = np.where(np.isin(fam, ho))[0], np.where(~np.isin(fam, ho))[0]
    sp = {"n_units": int(len(fam)), "rule": "the six families with the largest 50-150 km burden of world N in the hour before any of the "
                                           f"origins {list(ORIGINS)} (inputs only, S1 amendment 2)",
          "held_out_families": ho, "family_max": {f: fmax[f] for f in ho}, "next_family_max": fmax[ranked[6]],
          "xb": {"1": {"dev": dev.tolist(), "outer": outer.tolist()}}}
    (HERE / SPLIT).write_text(json.dumps(sp) + "\n")
    print(f"held out {len(ho)} families, {len(outer)} county-events; training {len(dev)}", flush=True)


# ---------------------------------------------------------------- held-out exports (after the fits)
RUNS = ROOT / "runs" / "geo_weather_20260924"
ARMS = {"rkbm": "W+Cin+RKb", "rkm": "W+Cin+RK", "rkum": "W+Cin+RKu"}
DIAG = {"rkbf": "W+Cin+RKb"}     # S1-L (notes/S1L_LOSS_DIAGNOSTIC_SCOPE_20261216_ZH.md): the two-channel arm trained with MSE


def xb_units(world):
    sp = json.loads((HERE / ("splits_v1D_xb.json" if world == "real" else SPLIT)).read_text())
    return np.array(sp["xb"]["1"]["dev"]), np.array(sp["xb"]["1"]["outer"])


def label_of(world, arm, seed="0"):
    return f"v1xb_{arm}_s{seed}" if world == "real" else f"s1{world}_{arm}_s{seed}"


def cache_of(world, arm, seed="0"):
    """Export cache; seed 0 keeps its original name (S2 amendment 1 added seeds 1-2)."""
    return CACHE / (f"s1_{world}_{arm}.npz" if str(seed) == "0" else f"s1_{world}_{arm}_s{seed}.npz")


def roll(world, arm, seed="0"):
    """Held-out stock paths (first 48 h) at the four origins; at +48 h also the two channel counterfactuals."""
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    data = "v1D" if world == "real" else f"s1{world}"
    F0 = screen.load(data); dev, held = xb_units(world)
    arm_name = {**ARMS, **DIAG}[arm]
    ck = torch.load(RUNS / label_of(world, arm, seed) / "fold01" / "final.pt", weights_only=False); assert ck["arm"] == arm_name
    out = {}
    for d in ORIGINS:
        Fe = screen.attach_burden(screen.shift_origin(F0, d), data, d, "real")
        e = G.Engine(Fe, dev[:64], None, 0, arm_name); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        rk = e.model.rest; rk.open = True
        out[f"P{d}"] = G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]
        if d == 48:
            rk.off_r = True; out["P48_off_r"] = G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]; rk.off_r = False
            rk.off_u = True; out["P48_off_u"] = G.export(e, Fe, held)["P"].astype(np.float32)[:, :48]; rk.off_u = False
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(cache_of(world, arm, seed), held=held, **out)
    print(f"{world} {arm} seed {seed} exported", flush=True)


# ---------------------------------------------------------------- readings (only after every fit has finished)
def world_ctx(world):
    from post_onset import etr
    data = "v1D" if world == "real" else f"s1{world}"
    F0 = screen.load(data); n = len(F0["w"]); org = []
    for d in ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        org.append(dict(y0=y0, sel=(y0 >= .01) & (m[:, :48].sum(1) > 0), To=etr(np.where(m > 0, y, np.inf), y0, .1, 48)))
    return dict(n=n, w=F0["w"].astype(float), reg=F0["regime"].astype(str), fam=F0["family"].astype(str), org=org, data=data)


def channel_deltas(world, arm, ctx, held, seed="0"):
    """Design-weighted mean over held-out +48 h rows (y0 >= 1%, observed) of mean_t |P - P_off| for each channel."""
    z = np.load(cache_of(world, arm, seed)); j = ORIGINS.index(48)
    sel = ctx["org"][j]["sel"][held]; w = ctx["w"][held][sel]
    dr = np.abs(z["P48"] - z["P48_off_r"]).mean(1)[sel]; du = np.abs(z["P48"] - z["P48_off_u"]).mean(1)[sel]
    return float(np.average(dr, weights=w)), float(np.average(du, weights=w))


def pooled_t90(world, arm, ctx, held):
    from evidence import t90_of
    z = np.load(CACHE / f"s1_{world}_{arm}.npz"); n = ctx["n"]; T = []
    for j, d in enumerate(ORIGINS):
        t = np.full(n, np.nan); t[held] = t90_of(z[f"P{d}"].astype(float), ctx["org"][j]["y0"][held]); T.append(t)
    return np.concatenate(T)


def score():
    import extrapolation as X
    from evidence import mae
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    res = {"design": "registered (notes/S1_CHANNEL_RECOVERY_SCOPE_20261215_ZH.md, amendments 1-2)"}
    D = {}
    for world in "NCD":
        ctx = world_ctx(world); dev, held = xb_units(world); n = ctx["n"]
        D[world] = {a: channel_deltas(world, a, ctx, held) for a in ARMS}
        To = np.concatenate([o["To"] for o in ctx["org"]]); SEL = np.concatenate([o["sel"] for o in ctx["org"]])
        W4, R4, F4, U4 = np.tile(ctx["w"], 4), np.tile(ctx["reg"], 4), np.tile(ctx["fam"], 4), np.tile(np.arange(n), 4)
        T = {a: pooled_t90(world, a, ctx, held) for a in ARMS}
        ok = SEL & np.isin(U4, held) & np.all([np.isfinite(v) for v in T.values()], 0)
        keys, g, counts = X.boot(R4, F4, ok); AE = {a: np.abs(v - To) for a, v in T.items()}
        G = lambda a, b, sub: X.gain(AE[a], AE[b], sub, W4, g, counts)  # noqa: E731
        zb = np.load(PANEL / f"burden_{ctx['data']}.npz"); b4 = np.concatenate([zb["rings"][:, int(zb["col_origin"]) + d - 1, 1] for d in ORIGINS])
        trmax = float(b4[SEL & np.isin(U4, dev)].max()); beyond = ok & (b4 > trmax)
        kap = {a: json.loads((RUNS / label_of(world, a) / "fold01" / "DONE.json").read_text()) for a in ARMS}
        res[world] = {"rows": int(ok.sum()), "beyond_rows": int(beyond.sum()), "training_max": trmax,
                      "mae_w": {a: mae(AE[a], ok, W4) for a in ARMS}, "mae_w_beyond": {a: mae(AE[a], beyond, W4) for a in ARMS} if beyond.any() else None,
                      "RKM_vs_RKuM": G("rkm", "rkum", ok), "RKuM_vs_RKM": G("rkum", "rkm", ok),
                      "RKbM_vs_RKM": G("rkbm", "rkm", ok), "RKbM_vs_RKuM": G("rkbm", "rkum", ok),
                      "deltas": {a: {"restoration": D[world][a][0], "damage": D[world][a][1]} for a in ARMS},
                      "coefficients": {a: {k: kap[a].get(k) for k in ("rest_kappa_l", "rest_kappa_b", "rest_damage_coef")} for a in ARMS}}
    dr = {w: D[w]["rkbm"][0] for w in "NCD"}; du = {w: D[w]["rkbm"][1] for w in "NCD"}
    a_C, a_D = dr["C"] >= 3 * du["C"], du["D"] >= 3 * dr["D"]
    a_N = max(dr["N"], du["N"]) <= 0.25 * min(dr["C"], du["D"])
    res["S1a"] = {"C_restoration_ge_3x": a_C, "D_damage_ge_3x": a_D, "N_both_small": a_N, "PASS": bool(a_C and a_D and a_N), "dr": dr, "du": du}
    rd = lambda v, want: ("PASS" if v[1] > 0 else "FAIL" if v[2] < 0 else "TIE") if want else ("TIE" if v[1] <= 0 <= v[2] else "NOT TIE")  # noqa: E731
    res["S1b"] = {"C_RKM_beats_RKuM": rd(res["C"]["RKM_vs_RKuM"], True), "D_RKuM_beats_RKM": rd(res["D"]["RKuM_vs_RKM"], True),
                  "N_tie": rd(res["N"]["RKM_vs_RKuM"], False)}
    ratio = D["C"]["rkum"][1] / D["D"]["rkum"][1] if D["D"]["rkum"][1] > 0 else float("inf")
    res["S1c"] = {"RKuM_damage_delta_C_over_D": ratio, "reading": "collapses in C, learned in D" if ratio < 0.1 else "NOT established"}
    ctx = world_ctx("real"); dev, held = xb_units("real"); rr = channel_deltas("real", "rkbm", ctx, held)
    res["S1R"] = {"restoration": rr[0], "damage": rr[1], "attributed_to_restoration": bool(rr[0] >= 3 * rr[1]),
                  "coefficients": {k: json.loads((RUNS / label_of("real", "rkbm") / "fold01" / "DONE.json").read_text()).get(k) for k in ("rest_kappa_l", "rest_kappa_b", "rest_damage_coef")}}
    (RES / "s1_channel_recovery.json").write_text(json.dumps(res, indent=1) + "\n")
    print("S1-a:", res["S1a"]); print("S1-b:", res["S1b"], {w: fmt(res[w]["RKM_vs_RKuM"]) for w in "NCD"})
    print("S1-c:", res["S1c"]); print("S1-R:", res["S1R"])


if __name__ == "__main__":
    {"calibrate": calibrate, "gamma": gamma, "build": build, "split": split, "roll": roll, "score": score}[sys.argv[1]](*sys.argv[2:])
