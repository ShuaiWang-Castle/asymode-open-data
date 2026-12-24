"""The outside models on the storms drawn after the models were frozen (descriptive, after the registered readings; notes/NEW_STORMS_SCOPE_20261224_ZH.md, LOADED_STORMS_SCOPE_20261224_ZH.md)

  python new_outside.py trees          gradient boosting and survival model, refitted on the rows of each fold with the inputs and settings chosen there
  python new_outside.py hazard         neural hazard model, likewise
  python new_outside.py net GRUb 1 2   recurrent (GRUb) or graph recurrent (GNNb) network, some folds, refitted with the number of steps chosen there
  python new_outside.py apply GRUb     the refitted networks on the new storms
  python new_outside.py read           errors beside AsymODE -> results/v1/info_ceiling/new_outside.json
  Two sets of new storms, each used if it is built: mild (v1N, design weights) and loaded (v1H, forecasts issued under a high load, every row once).

No setting is chosen again and no new storm is used for fitting. Every refit is checked: it must reproduce the stored held-out forecasts of its fold."""
from __future__ import annotations

import json
import sys
from pathlib import Path

MODE = sys.argv[1:]
if MODE and MODE[0] in ("trees", "hazard"):
    import lightgbm  # noqa: F401  (must load before torch)
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = sys.argv[:1]
import new_storms as NS  # noqa: E402
from evidence import CACHE, ORIGINS, RES, pooled_obs, setup, t90_of  # noqa: E402
from probe import REGIMES, folds  # noqa: E402
from simple_bases import wmed  # noqa: E402

DIR = NS.NEW / "outside"
SETS = {"mild": "v1N", "loaded": "v1H"}


def there() -> dict: return {k: v for k, v in SETS.items() if (NS.OUT / f"features_{v}.npz").exists()}


def blocks(z: dict, rings: np.ndarray, c0: int) -> dict:
    """baselines.features from a feature file: size and context (S), neighbours' outages (B), outage history (H), weather to come (W), pooled over the origins."""
    import screen
    rn, dn = [str(x) for x in z["recovery_features"]], [str(x) for x in z["damage_features"]]; reg = z["regime"].astype(str); n = len(reg); mo = pd.to_datetime(pd.Series(z["origin"].astype(str))).dt.month.to_numpy()
    ctx = np.column_stack([z["xr"][:, 72, rn.index("log_cust")]] + [(reg == r).astype(float) for r in REGIMES] + [np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)]).astype(np.float32).astype(float); W = z["xu"][:, 72:216]; col = lambda c: dn.index(c); out = {k: [] for k in "SBHW"}
    for j, d in enumerate(ORIGINS):
        h = screen.hist_features(z["y_full"][:, d:d + 72].astype(np.float64), z["obs_full"][:, d:d + 72].astype(bool)).astype(np.float32).astype(float); y0 = screen.shift_origin(z, d)["y0"].astype(float); oh = np.zeros((n, 4)); oh[:, j] = 1
        out["S"].append(np.column_stack([y0, np.log(np.clip(y0, 1e-4, None)), ctx, oh])); out["B"].append(np.log1p(100.0 * np.nan_to_num(rings[:, c0 + d - 1, :].astype(float)))); out["H"].append(h[:, 1:]); w = []
        for L in (24, 48):
            s = W[:, d:d + L]; w += [s[:, :, col("gust")].max(1), s[:, :, col("wind_speed")].max(1), np.log1p(np.clip(s[:, :, col("gust_excess_energy")].max(1), 0, None)), np.log1p(np.clip(s[:, :, col("precip")].sum(1), 0, None)), np.log1p(np.clip(s[:, :, col("snowfall")].sum(1), 0, None)), s[:, :, col("t2m_c")].min(1)]
        out["W"].append(np.column_stack(w))
    return {k: np.concatenate(v).astype(float) for k, v in out.items()}


def load(name: str):
    z = np.load(NS.OUT / f"features_{name}.npz"); b = np.load(NS.OUT / f"burden_{name}.npz"); return {k: z[k] for k in z.files}, b["rings"], int(b["col_origin"])


def direct(which: str) -> None:
    from baselines import aft_fit, aft_predict, design, gbm_fit_predict, standardise
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W4 = ctx["W4"]; U4 = np.tile(np.arange(n), 4); D = blocks(*load("v1D")); names = list(there()); L = [blocks(*load(SETS[k])) for k in names] or [{k: v[:9] for k, v in D.items()}]; N = {k: np.concatenate([v[k] for v in L]) for k in D}; cut = np.cumsum([len(v["S"]) for v in L])[:-1]; DIR.mkdir(exist_ok=True); out = {}          # before the new storms are built: only the check
    ch = json.loads((RES / "baselines_fit.json").read_text())["chosen"]; hz = json.loads((CACHE / "ml_dh_cv.json").read_text())["chosen"]
    for k, dev, held in folds():
        tr, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL

        def both(c, fit_predict, stored):                    # held-out rows of the fold (must be reproduced), then the new storms
            g = c["inputs"].split("+"); X, Y = design(D, g), design(N, g); p = fit_predict(X[tr], np.concatenate([X[te], Y])); m = int(te.sum()); d = np.abs(p[:m] - np.load(CACHE / stored)[te]); print(f"fold {k} {stored}: rows {m}, not reproduced {int((d > 0).sum())}, largest {d.max():.0f} h", flush=True); return p[m:]
        if which == "trees":
            c = ch["GBM_burden"][f"fold{k}"]; out.setdefault("GBM_burden", []).append(both(c, lambda A, B: gbm_fit_predict(A, To[tr], W4[tr], B, c["num_leaves"], c["min_data_in_leaf"])[c["rounds"]], "base_GBM_burden.npy"))
            a = ch["AFT_burden"][f"fold{k}"]

            def aft(A, B): A, B = standardise(A, B); return aft_predict(aft_fit(A, To[tr], W4[tr], a["dist"], a["lambda"])[0], B, a["dist"])
            out.setdefault("AFT_burden", []).append(both(a, aft, "base_AFT_burden.npy"))
        else:
            from ml_family_dh import dh_fit, dh_predict
            h = hz["DHb"][str(k)]

            def dh(A, B): A, B = standardise(A, B); return dh_predict(dh_fit(A, To[tr], W4[tr], h["hidden"], h["weight_decay"]), B)
            out.setdefault("DHb", []).append(both(h, dh, "ml_DHb_cv.npy"))
    for m, v in out.items():
        for k, x in zip(names, np.split(np.stack(v), cut, 1)): np.save(DIR / f"{m}_{SETS[k]}.npy", x)


def net(arm: str, *ks: str) -> None:
    """ml_family.fit without its inner search: the stored number of steps; the held-out storms are the check."""
    import torch
    import ml_family as M
    import screen
    from asymode import gcrk_train as G
    ctx = setup(); F0 = ctx["F0"]; ll = M.centroids(F0["fips"]); ev = np.asarray(F0["event"]).astype(str); DIR.mkdir(parents=True, exist_ok=True)
    for k in ks:
        dev, held = M.split_of(k); steps = json.loads((CACHE / f"ml_{arm}_f{k}.json").read_text())["steps_selected"]
        Ff = screen.design_weighted(screen.shift_origin(F0, M.D_TRAIN), dev, l1=True); st = G.fit_stats(Ff, dev); D = M.tensors(Ff, dev, st, M.burden_at(M.D_TRAIN)); gr = M.Graph(dev, ev, ll); torch.manual_seed(M.SEED); rng = np.random.default_rng(M.SEED)
        model = M.Traj(D["xt"].shape[-1], D["xs"].shape[-1], arm.startswith("GNN")); opt = torch.optim.Adam(model.parameters(), lr=M.LR)
        for s in range(1, steps + 1):
            rows, edges = gr.batch(rng.choice(len(gr.storms), size=min(M.STORMS_PER_STEP, len(gr.storms)), replace=False)); P = model(D["xs"][rows], D["xt"][rows], D["y0"][rows], edges, M.T_ROLL); mt = D["mt"][rows]; loss = ((P - D["y"][rows]).abs() * mt).sum() / mt.sum().clamp_min(1.0); opt.zero_grad(); loss.backward(); opt.step()
            if s % 50 == 0: print(arm, k, s, "of", steps, flush=True)
        del D; hg = M.Graph(held, ev, ll); old = np.load(CACHE / f"ml_{arm}_f{k}.npz"); worst = []
        for d in ORIGINS: Fe = screen.shift_origin(F0, d); T = t90_of(M.predict(model, M.tensors(Fe, held, st, M.burden_at(d)), hg, 48).astype(float), Fe["y0"][held].astype(float)); worst.append(np.abs(T - old[f"T{d}"][held]))
        torch.save(dict(state=model.state_dict(), stats=st), DIR / f"{arm}_f{k}.pt"); w = np.concatenate(worst); print(arm, k, f"trained; held-out forecasts not reproduced {int(np.nansum(w > 0))} of {len(w)}, largest {np.nanmax(w):.0f} h", flush=True)


def apply(arm: str) -> None:
    import torch
    import ml_family as M
    import screen
    for name in there().values():
        z, R, c0 = load(name); units = np.arange(len(z["fips"])); g = M.Graph(units, np.asarray(z["event"]).astype(str), M.centroids(z["fips"])); out = []
        for k in range(1, 6):
            c = torch.load(DIR / f"{arm}_f{k}.pt", weights_only=False); t = []
            for d in ORIGINS:
                D = M.tensors(screen.shift_origin(z, d), units, c["stats"], np.nan_to_num(R[:, c0 + d - 1, :].astype(np.float64))); model = M.Traj(D["xt"].shape[-1], D["xs"].shape[-1], arm.startswith("GNN")); model.load_state_dict(c["state"]); t.append(t90_of(M.predict(model, D, g, 48).astype(float), D["y0"].numpy().astype(float)))
            out.append(np.concatenate(t)); print(arm, name, k, "applied", flush=True)
        np.save(DIR / f"{arm}_{name}.npy", np.stack(out))


def one_set(key: str, name: str) -> dict:
    """Errors of the outside models on the rows of the registered reading of this set, beside AsymODE (mean of three training seeds). Each error is the mean over the five fold models."""
    import loaded_storms as LS
    import screen
    from post_onset import etr, ratio_ci
    from probe import B, BOOT_SEED
    z, R, c0 = load(name); reg, fam = z["regime"].astype(str), z["family"].astype(str); keys = sorted(set(zip(reg, fam))); gid = {k: j for j, k in enumerate(keys)}; g = np.array([gid[k] for k in zip(reg, fam)]); rng = np.random.default_rng(BOOT_SEED); near = np.nan_to_num(np.concatenate([R[:, c0 + d - 1, 1] for d in ORIGINS]))
    if key == "loaded": _, Y0, T, ok, _ = LS.rows_of(name); W = np.ones(len(T))
    else:
        Y0, To, sel = [], [], []
        for d in ORIGINS: Fs = screen.shift_origin(z, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); Y0.append(y0); To.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); sel.append((y0 >= .01) & (m[:, :48].sum(1) > 0))
        T, ok, W = np.concatenate(To), np.concatenate(sel), np.tile(z["w"].astype(float), 4)
    old, b0, c1 = load("v1D"); To0, SEL0 = pooled_obs(setup()); near0 = np.nan_to_num(np.concatenate([b0[:, c1 + d - 1, 1] for d in ORIGINS])); U4, W0, cls = np.tile(np.arange(len(old["fips"])), 4), np.tile(old["w"].astype(float), 4), lambda v: np.digitize(v, (.005, .05)); med = []
    for k, dev, held in folds(): tr = np.isin(U4, dev) & SEL0; med.append(np.array([wmed(To0[tr & (cls(near0) == q)], W0[tr & (cls(near0) == q)]) for q in range(3)])[cls(near)])          # simple_bases.py
    np.save(DIR / f"median_{name}.npy", np.stack(med))
    G4, ours = np.tile(g, 4), []
    for s in range(3): t = np.concatenate([np.stack([t90_of(p.astype(float), Y0[j]) for p in NS.rollout(z, name, f"AsymODE s{s}", d)]) for j, d in enumerate(ORIGINS)], 1); ours.append((np.abs(t - T).mean(0), (T - t).mean(0)))
    A, E = np.mean([o[0] for o in ours], 0), np.mean([o[1] for o in ours], 0); res = {}
    here = sorted(set(G4[ok])); counts = np.zeros((B, len(keys)))                       # storms with rows, resampled within regime
    for r in NS.REG:
        js = np.array([j for j in here if keys[j][0] == r], int)
        if len(js): counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    for a in ("GRUb", "GNNb", "DHb", "GBM_burden", "AFT_burden", "median"):
        if not (DIR / f"{a}_{name}.npy").exists(): print(key, a, "not there"); continue
        t = np.load(DIR / f"{a}_{name}.npy"); e, s = np.abs(t - T).mean(0), (T - t).mean(0); q = ok & np.isfinite(e) & np.isfinite(A); av = lambda v, m: float(np.average(v[m], weights=W[m])); res[a] = {}
        for c, m in {"all": q, "nearby under 0.5%": q & (near < .005), "nearby 0.5-5%": q & (near >= .005) & (near < .05), "nearby over 5%": q & (near >= .05)}.items():
            if m.sum() > 9: res[a][c] = dict(rows=int(m.sum()), storms=len(set(G4[m])), asymode=av(A, m), control=av(e, m), lower_by=[float(x) for x in ratio_ci(A, e, m, W, keys, g=G4, counts=counts)], early=dict(asymode=av(E, m), control=av(s, m)))
        print(key, a, res[a]["all"], flush=True)
    return res


def read() -> None:
    (RES / "new_outside.json").write_text(json.dumps({k: one_set(k, v) for k, v in there().items()}, indent=1) + "\n")


if __name__ == "__main__":
    {"trees": lambda: direct("trees"), "hazard": lambda: direct("hazard"), "net": net, "apply": apply, "read": read}[MODE[0]](*MODE[1:])
