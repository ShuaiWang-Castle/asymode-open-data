"""Shrinking real storms: what forecasters say about a smaller storm, against what smaller storms did (held-out US storms).

The exchange turns "m times the crews" into "a storm 1/m as large". The second question can be checked on any outage data: across held-out storms, how much
longer does restoration take when the storm is 1% larger (own outage and the outages around, together)? Rows and restoration times as in evidence.py
(units with at least 1% out at +24/+48/+72/+96 h, hours to 90% restored within 48 h, 49 = not reached), family-cluster bootstrap within regime.

  design    elasticity in the observed data only, with its interval (sets the margin of the registered reading)
  predict   predictions for the storm shrunk by 1, 1.25, 1.5, 2 (trained models, tuned external baselines with their stored settings)
  read      the registered reading

usage: python exchange_us.py design | predict ode|direct | read
"""
from __future__ import annotations

import json
import sys

import numpy as np

from evidence import CACHE, ORIGINS, RES, ROOT, pooled_obs, setup
from post_onset import b_block

MS = (1.0, 1.25, 1.5, 2.0)
OUTD = CACHE / "shrink"
if sys.argv[1:3] != ["predict", "ode"]:                 # LightGBM and torch bring two OpenMP runtimes: never both in one process
    from baselines import aft_fit


def features(ctx, m=1.0):
    """The feature blocks of baselines.features for the storm shrunk to 1/m: own outage, its history and the outages around divided by m; weather as it was."""
    import screen
    s, F0, n = ctx["s"], ctx["F0"], ctx["n"]; dn = [str(c) for c in F0["damage_features"]]; zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"]); cols = list(s["Bcols"].astype(str)); blk = {k: [] for k in "SBHW"}
    for j, d in enumerate(ORIGINS):
        hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64) / m, F0["obs_full"][:, d:d + 72].astype(bool)); Bn = b_block(s, hist).astype(float); y0 = ctx["org"][j]["y0"] / m; oh = np.zeros((n, 4)); oh[:, j] = 1
        blk["S"].append(np.column_stack([y0, np.log(np.clip(y0, 1e-4, None)), Bn[:, [cols.index(c) for c in ("log_cust", "reg_tropical", "reg_winter", "reg_synoptic_wind", "reg_convective", "reg_heavy_rain", "month_sin", "month_cos")]], oh]))
        blk["B"].append(np.log1p(100.0 * np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float)) / m))
        blk["H"].append(Bn[:, [cols.index(c) for c in ("prefix_p_max_prefix", "prefix_p_mean_66_71", "prefix_p_trend_65_71", "prefix_prefix_active_share")]]); wl = []
        for L in (24, 48):
            g = lambda c: F0["xu"][:, 72 + d:min(72 + d + L, 216), dn.index(c)].astype(np.float32)  # noqa: B023, E731
            wl += [g("gust").max(1), g("wind_speed").max(1), np.log1p(np.clip(g("gust_excess_energy").max(1), 0, None)), np.log1p(np.clip(g("precip").sum(1), 0, None)), np.log1p(np.clip(g("snowfall").sum(1), 0, None)), g("t2m_c").min(1)]
        blk["W"].append(np.column_stack(wl))
    return {k: np.concatenate(v).astype(float) for k, v in blk.items()}


def covariates(ctx):
    """Size terms (log own outage, log1p(100 x) of the three rings), their derivative along a shrinking storm, and controls."""
    blk = features(ctx); own = blk["S"][:, 1:2]; B = blk["B"]; share = np.expm1(B) / (1 + np.expm1(B)); X = np.column_stack([own, B, blk["S"][:, 2:7], blk["S"][:, 10:13]])  # controls: log customers, regimes, origins
    return X, np.column_stack([np.ones(len(own)), share])


def elasticity(T, X, D, w, dist="lognormal"):
    """Censored regression of log hours on size and controls; mean derivative along the storm's size."""
    mu, sd = np.average(X, 0, w), np.sqrt(np.average((X - np.average(X, 0, w)) ** 2, 0, w)); sd[sd < 1e-9] = 1; p, ok = aft_fit((X - mu) / sd, T, w, dist, 0.0); b = p[1:-1] / sd
    return float(np.average(D @ b[:4], weights=w)), b, ok


def boot(ctx, B=400, seed=20261223):
    """Family draws within regime as row weights (Poisson-free multinomial counts, pooled rows)."""
    return ctx["counts"][np.random.default_rng(seed).permutation(len(ctx["counts"]))[:B]][:, ctx["G4"]].astype(np.float32)


def design():
    ctx = setup(); To, S = pooled_obs(ctx); X, D = covariates(ctx); ok = S & np.isfinite(X).all(1); W = ctx["W4"]; out = {}
    print("rows", ok.sum(), "families", len(np.unique(ctx["G4"][ok])), "not restored within 48 h", round(float((To[ok] >= 49).mean()), 2))
    C = boot(ctx, 200)
    for name, w in (("weighted", W), ("unweighted", np.ones_like(W))):
        for dist in ("lognormal", "loglogistic"):
            e, b, conv = elasticity(To[ok], X[ok], D[ok], w[ok], dist); z = []
            for c in C:
                k = ok & (c > 0); z.append(elasticity(To[k], X[k], D[k], (w * c)[k], dist)[0])
            q = np.quantile(z, [.025, .05, .95, .975]); out[f"{name}, {dist}"] = dict(value=e, ci95=[q[0], q[3]], ci90=[q[1], q[2]], coef=b[:4].round(3).tolist()); print(f"{name}, {dist}: {e:.3f}, 95% [{q[0]:.3f}, {q[3]:.3f}], own/ring coefficients {b[:4].round(3)}", flush=True)
    return out


DIRECT = ("GBM_burden", "AFT_burden", "GBM_none", "AFT_none", "table")
ODE = ("RKM", "hostM")


def direct():
    from baselines import aft_predict, design as stack, gbm_fit_predict, standardise
    from evidence import BCUTS
    from post_onset import SIZE_BINS
    from probe import folds
    ctx = setup(); n = ctx["n"]; To, S = pooled_obs(ctx); W = ctx["W4"]; U = np.tile(np.arange(n), 4); F = {m: features(ctx, m) for m in MS}; ch = json.loads((RES / "baselines_fit.json").read_text())["chosen"]; out = {k: np.full((len(MS), 4 * n), np.nan) for k in DIRECT}
    for k, dev, held in folds():
        tr, te = np.isin(U, dev) & S, np.isin(U, held) & S
        for name in DIRECT[:4]:
            c = ch[name][f"fold{k}"]; g = c["inputs"].split("+"); X = {m: stack(F[m], g) for m in MS}
            if name.startswith("GBM"): P = gbm_fit_predict(X[1.0][tr], To[tr], W[tr], np.concatenate([X[m][te] for m in MS]), c["num_leaves"], c["min_data_in_leaf"])[c["rounds"]].reshape(len(MS), -1)
            else: q, _ = aft_fit(standardise(X[1.0][tr], X[1.0][te])[0], To[tr], W[tr], c["dist"], c["lambda"]); P = np.stack([aft_predict(q, standardise(X[1.0][tr], X[m][te])[1], c["dist"]) for m in MS])
            out[name][:, te] = P
        y = {m: np.exp(F[m]["S"][:, 1]) for m in MS}; r2 = {m: np.digitize(np.expm1(F[m]["B"][:, 1]) / 100, BCUTS) for m in MS}; o4 = ctx["O4"]                 # table: size class x burden class per origin (evidence.tables), read at the smaller storm's classes
        size = lambda v: np.clip(np.digitize(v, [b[0] for b in SIZE_BINS]) - 1, 0, None)  # noqa: E731
        for i, m in enumerate(MS):
            for u in np.flatnonzero(te):
                a = tr & (o4 == o4[u]) & (size(y[1.0]) == size(y[m][u])); b = a & (r2[1.0] == r2[m][u]); b = b if b.sum() >= 5 else a; o = np.argsort(To[b]); cw = np.cumsum(W[b][o]) / W[b].sum(); out["table"][i, u] = To[b][o][min(np.searchsorted(cw, .5), b.sum() - 1)]
    OUTD.mkdir(exist_ok=True)
    for name, P in out.items():
        if name != "table":
            ref = np.load(CACHE / f"base_{name}.npy"); ok = np.isfinite(ref); print(name, "rows", int(ok.sum()), "largest difference from the stored predictions", float(np.abs(P[0][ok] - ref[ok]).max()))
        np.savez_compressed(OUTD / f"{name}.npz", T=P.astype(np.float32))


def ode(kinds=ODE, seeds=(0, 1, 2)):
    """Held-out rollouts for the storm shrunk by m: outage history, own and surrounding outages, and the model's own damage rate, all divided by m."""
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import stock_path_capacity, stock_path_loop
    from evidence import ODE as LAB, t90_of
    from probe import folds
    torch.set_num_threads(2); ctx = setup(); n, F0 = ctx["n"], ctx["F0"]; names = [str(c) for c in F0["recovery_features"]]; hc = [names.index(c) for c in screen.HIST]; OUTD.mkdir(exist_ok=True)
    To, S = pooled_obs(ctx); S = S.reshape(4, n)
    for kind in kinds:
        lab, arm, bur, _ = LAB[kind]
        for sd in seeds:
            T, V = np.full((len(MS), 4, n), np.nan), np.full((len(MS), 4, n), np.nan)
            for j, d in enumerate(ORIGINS):
                Fs = screen.shift_origin(F0, d); Fs = screen.attach_burden(Fs, "v1D", d, "real") if bur else Fs; full, seen = F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool)
                for k, dev, held in folds():
                    idx = held[S[j][held]]; ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / lab.format(sd) / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fs, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]; e.model.eval()
                    if e.model.rest is not None: e.model.rest.open = True
                    for i, m in enumerate(MS):
                        sub = {q: (v[idx] if isinstance(v, np.ndarray) and len(v) == n else v) for q, v in Fs.items()}; sub["xr"] = sub["xr"].copy(); sub["xr"][:, :, hc] = screen.hist_features(full[idx] / m, seen[idx])[:, None, :].astype(np.float32); sub["y0"] = sub["y0"] / np.float32(m)
                        if bur: sub["burden"] = sub["burden"] / np.float32(m)
                        with torch.no_grad():
                            b = G.make_batch(sub, np.arange(len(idx)), e.stats, e.nodes); o = e.model(b, diagnostics=False)
                            P = stock_path_capacity(o["u"] / m, o["r"], b["y0"], *e.model.rest(b["burden"])) if bur else stock_path_loop(o["u"] / m, o["r"], b["y0"])
                        if m == 1: assert float((P - o["P"]).abs().max()) < 1e-5
                        P = P.numpy().astype(float); T[i, j, idx] = t90_of(P, sub["y0"].astype(float)); V[i, j, idx] = P[:, :48].sum(1)
                ref = np.load(CACHE / f"{lab.format(sd)}_d{d}.npy"); ok = S[j] & np.isfinite(ref); df = np.abs(T[0, j][ok] - ref[ok]); print(f"{kind} seed {sd} origin +{d}: rows {int(ok.sum())}, different from the stored hours in {int((df > 0).sum())}, largest {df.max():.0f}", flush=True)
            np.savez_compressed(OUTD / f"{kind}_s{sd}.npz", T=T.reshape(len(MS), -1).astype(np.float32), V=V.reshape(len(MS), -1).astype(np.float32))


class Censored:
    """Censored (hourly, up to 48 h) lognormal regression refitted under many row weights: start from the full fit, parameters whitened by its curvature."""

    def __init__(self, T, X, w):
        from baselines import aft_nll
        self.T, self.w, self.nll = T.astype(float), w.astype(float), aft_nll; mu, self.sd = np.average(X, 0, w), np.sqrt(np.average((X - np.average(X, 0, w)) ** 2, 0, w)); self.sd[self.sd < 1e-9] = 1; self.X = (X - mu) / self.sd; self.p0, _ = aft_fit(self.X, self.T, self.w, "lognormal", 0.0)
        g = lambda p: aft_nll(p, self.X, self.T, self.w / self.w.sum(), "lognormal", 0.0)[1]  # noqa: E731
        h, k = 1e-4, len(self.p0); H = np.stack([(g(self.p0 + h * e) - g(self.p0 - h * e)) / (2 * h) for e in np.eye(k)]); q, v = np.linalg.eigh((H + H.T) / 2); self.L = v / np.sqrt(np.maximum(q, 1e-6 * q.max()))

    def coef(self, c=None):
        from scipy.optimize import minimize
        if c is None: return self.p0[1:-1] / self.sd
        k = c > 0; w = (self.w * c)[k]; w = w / w.sum(); X, T = self.X[k], self.T[k]
        def f(z): v, g = self.nll(self.p0 + self.L @ z, X, T, w, "lognormal", 0.0); return v, self.L.T @ g
        r = minimize(f, np.zeros(self.L.shape[1]), jac=True, method="BFGS", options=dict(gtol=1e-5, maxiter=100)); return (self.p0 + self.L @ r.x)[1:-1] / self.sd


def job(a):
    """One weighting: observed elasticity and each forecaster's shrunken-storm elasticity, point values and family draws."""
    To, X, D, w, H, C, across = a; q = len(MS); e = lambda F, c=None: float(np.average(D, 0, w if c is None else w * c) @ F.coef(c)[:4])  # noqa: E731
    Z = np.column_stack([np.tile(X, (q, 1)), np.repeat(-np.log(MS), len(X))]); F0 = Censored(To, X, w); F1 = {k: [Censored(t.reshape(-1), Z, np.tile(w, q)) for t in v] for k, v in H.items()}
    point = [e(F0)] + [np.mean([f.coef()[-1] for f in v]) for v in F1.values()]; draws = [[e(F0, c)] + [np.mean([f.coef(np.tile(c, q))[-1] for f in v]) for v in F1.values()] for c in C]
    return point, np.array(draws), {k: float(np.mean([e(Censored(t[0], X, w)) for t in v])) for k, v in H.items()}


def read(B=400, smoke=False):
    from concurrent.futures import ProcessPoolExecutor
    ctx = setup(); To, S = pooled_obs(ctx); X, D = covariates(ctx); W = ctx["W4"]; P = {k: [np.load(OUTD / f"{k}_s{s}.npz") for s in (0, 1, 2)] for k in ODE} | {k: [np.load(OUTD / f"{k}.npz")] for k in DIRECT}
    ok = S & np.isfinite(X).all(1) & np.all([np.isfinite(z["T"]).all(0) for v in P.values() for z in v], 0); C = boot(ctx, B)[:, ok]; H = {k: [z["T"][:, ok].astype(float) for z in v] for k, v in P.items()}; res = dict(rows=int(ok.sum()), families=int(len(np.unique(ctx["G4"][ok]))), models={})
    if smoke: rng = np.random.default_rng(0); H = {k: [np.clip(np.rint(rng.uniform(1, 60, v.shape)), 1, 49) for v in vs] for k, vs in H.items()}
    ws = dict(weighted=W[ok], unweighted=np.ones(int(ok.sum())))
    with ProcessPoolExecutor(2) as ex: parts = list(ex.map(job, [(To[ok], X[ok], D[ok], w, H, c, None) for w in ws.values() for c in np.array_split(C, 2)]))
    f = lambda x, z, a: [round(float(x), 3), *np.quantile(z, [a, 1 - a]).round(3).tolist()]  # noqa: E731
    for n_, name in enumerate(ws):
        v, z = parts[2 * n_][0], np.concatenate([parts[2 * n_][1], parts[2 * n_ + 1][1]]); r = res["models"][name] = dict(data=f(v[0], z[:, 0], .025))
        for i, k in enumerate(H, 1): r[k] = dict(shrunk=f(v[i], z[:, i], .025), across_storms=round(parts[2 * n_][2][k], 3), gap90=f(v[i] - v[0], z[:, i] - z[:, 0], .05), gap95=f(v[i] - v[0], z[:, i] - z[:, 0], .025))
        if not smoke:
            print(name, "observed", r["data"])
            for k in H: print(f"  {k:11s} storm shrunk {r[k]['shrunk']} | its predictions across storms {r[k]['across_storms']} | shrunk minus observed, 90% {r[k]['gap90']}", flush=True)
    if smoke: print("smoke run on random hours finished:", res["rows"], "rows,", res["families"], "families"); return
    cu = np.tile(np.asarray(ctx["F0"]["cust"], float), 4)[ok] * W[ok]; res["customer_hours_saved"] = {k: [round(100 * float(1 - m * np.mean([(z["V"][i][ok] * cu).sum() / (z["V"][0][ok] * cu).sum() for z in P[k]])), 1) for i, m in enumerate(MS)][1:] for k in ODE}       # first 48 h, storm shrunk, multiplied back
    g = res["models"]["weighted"]["RKM"]["gap90"]; res["primary"] = dict(gap90=g, passed=bool(g[1] > -.15 and g[2] < .15)); print("customer-hours saved with x1.25/x1.5/x2 crews if repairs queue:", res["customer_hours_saved"]); print("PRIMARY", res["primary"]); (RES / "exchange_us.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "design": design()
    elif a[0] == "predict": {"ode": ode, "direct": direct}[a[1]]()
    elif a[0] == "smoke": read(4, True)
    else: read()
