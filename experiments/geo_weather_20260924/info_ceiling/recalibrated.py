"""Is the gain of the asymmetries only a bias that a recalibration of the times removes? (descriptive; notes/LOADED_STORMS_SCOPE_20261224_ZH.md, last section)

  python recalibrated.py rows     the scored cases of the three sets with the stored forecasts of every model, in small files (errors checked against equation_table.json)
  python recalibrated.py read     -> results/v1/info_ceiling/recalibrated.json

The 90% restoration times of each model pass through one rule with constants fitted on the development storms to the scored error: a factor, a shift in hours, or
both in logs (two constants). On the development storms the constants of a fold come from the other folds. Nothing else is trained. All storms had been read before."""
from __future__ import annotations

import json
import sys

import numpy as np

import new_storms as N  # noqa: I001  (first: it puts the project's folders on the path)
import evidence as E
from probe import B, BOOT_SEED, RES, RUNS, folds

SETS = {"dev": "v1D", "mild": "v1N", "loaded": "v1H"}; NAMES = {"GBM_burden": "boosting", "AFT_burden": "survival model", "DHb": "neural hazard"}; REFERENCE = "AsymODE"
file = lambda s: E.CACHE / f"recal_rows_{s}.npz"  # noqa: E731


def without_ceiling(name, z, b, j, key):
    """models whose load is a plain input held at the origin: rows do not interact, so only the scored ones are run [fold, case]"""
    import torch
    import screen
    from asymode import gcrk_train as G
    from forecast_table import ARMS
    torch.set_num_threads(1); n = len(z["y0"]); row, org = j % n, j // n; U = np.unique(row); at = np.full(n, -1); at[U] = np.arange(len(U)); F0 = {}
    for k in z.files: v = z[k]; F0[k] = v[U].copy() if v.ndim and len(v) == n else v; del v  # noqa: E702
    rings, c0 = b["rings"][U], int(b["col_origin"]); how, lab, arm, x = ARMS[key]; out = np.full((5, len(j)), np.nan)
    for o, d in enumerate(E.ORIGINS):
        m = org == o; ix = at[row[m]]; Fe = screen.shift_origin(F0, d); r = rings[:, c0 + d - 1].astype(np.float32)
        if how == "off": Fe = screen.asym_off(Fe, x, r if x == "all" else None)
        elif x: e = np.log1p(100.0 * r)[:, None, :].repeat(Fe["xr"].shape[1], 1).astype(np.float32); Fe = dict(Fe); Fe["xr"] = np.concatenate([Fe["xr"], e], -1); Fe["xr_extra"] = 3  # noqa: E702
        for k in range(1, 6):
            ck = torch.load(RUNS / lab / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fe, np.arange(min(64, len(U))), None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
            if e.model.rest is not None: e.model.rest.open = True
            out[k - 1, m] = E.t90_of(G.export(e, Fe, ix)["P"][:, :48].astype(float), Fe["y0"][ix].astype(float))
    return out


def rows():
    import pandas as pd
    import loaded_storms as LS
    import new_outside as NO
    from forecast_table import F
    from post_onset import boot_setup, etr
    ref = json.loads((RES / "equation_table.json").read_text())
    for s, name in SETS.items():
        z, b = np.load(N.OUT / f"features_{name}.npz"), np.load(N.OUT / f"burden_{name}.npz"); y_, m_, yf, of = z["y"], z["m"], z["y_full"].astype(np.float64), z["obs_full"].astype(bool); n = len(y_); Y0, T, ok = [], [], []
        L = set(zip(*(pd.read_parquet(LS.DIR / "forecasts.parquet")[c] for c in ("system", "d", "fips")))) if s == "loaded" else None; sy, fi = z["system"].astype(str), z["fips"].astype(str)
        for d in E.ORIGINS:                                                      # screen.shift_origin, outages only
            k = of[:, 71 + d]; y0 = np.where(k, yf[:, 71 + d], 0.0).astype(np.float32).astype(float); pad = np.zeros((n, d), np.float32); y = np.concatenate([y_[:, d:], pad], 1).astype(float); m = (np.concatenate([m_[:, d:], pad], 1) * k[:, None]).astype(float)
            Y0.append(y0); T.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); good = (y0 >= .01) & (m[:, :48].sum(1) > 0)
            if s == "loaded": good &= np.array([(a, d, f) in L for a, f in zip(sy, fi)]) & (y0 >= LS.OWN) & (np.nan_to_num(b["rings"][:, int(b["col_origin"]) + d - 1, 1]).astype(np.float32) >= LS.NEAR)
            ok.append(good)
        T, ok = np.concatenate(T), np.concatenate(ok); W = np.tile(z["w"].astype(float), 4) if s != "loaded" else np.ones(4 * n); P = {k: np.load(E.CACHE / f"eq_{s}_{k.replace(' ', '_')}.npy") for k in ("AsymODE", "no populations", "no inputs")}; plain = {"none": "none s1", "no rates s1": "no rates s1", "no rates s2": "no rates s2"}
        if s == "dev": P |= {k: np.concatenate([E.t90_of(np.load(F(q)).astype(float)[j], Y0[j]) for j in range(4)])[None] for k, q in plain.items()} | {"DHb": np.load(E.CACHE / "ml_DHb_cv.npy")[None], **{k: np.load(E.CACHE / f"base_{k}.npy")[None] for k in ("GBM_burden", "AFT_burden")}}
        else: P |= {k: np.load(NO.DIR / f"{k}_{name}.npy") for k in NAMES}
        reg, fam = z["regime"].astype(str), z["family"].astype(str); ok &= np.all([np.isfinite(p).all(0) for p in P.values()], 0); j = np.where(ok)[0]; P = {k: p[:, j] for k, p in P.items()}
        if s != "dev": P |= {k: without_ceiling(name, z, b, j, q) for k, q in plain.items()}
        if s == "dev": keys, g, C = boot_setup(reg, fam)
        else:                                                                    # the draws of the registered readings: families with a scored case, within regime
            keys = sorted(set(zip(reg, fam))); gid = {k: i for i, k in enumerate(keys)}; g = np.array([gid[k] for k in zip(reg, fam)]); C, rng, here = np.zeros((B, len(keys))), np.random.default_rng(BOOT_SEED), sorted(set(np.tile(g, 4)[j]))
            for r in N.REG:
                js = np.array([i for i in here if keys[i][0] == r], int)
                if len(js): C[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
        fold = np.zeros(n, int)
        if s == "dev":
            for k, dev, held in folds(): fold[held] = k
        T, W = T[j], W[j]; e = {k: float(np.average(np.abs(p - T).mean(0), weights=W)) for k, p in P.items()}; d = max(abs(v - ref[s]["models"][k]["all"]["error"]) for k, v in e.items()); assert d < 1e-9 and len(j) == ref[s]["rows"], (s, d, len(j))
        np.savez_compressed(file(s), index=j, T=T, W=W, fold=np.tile(fold, 4)[j], G=np.tile(g, 4)[j], C=C.astype(np.int16), **{f"P_{k}": p for k, p in P.items()}); print(s, len(j), "cases; the published error of all", len(P), "models comes back", flush=True)


CLIP = lambda t: np.clip(t, 1, 49)  # noqa: E731
RULES = {"a factor": (lambda x, c: CLIP(c * x), [(c,) for c in np.exp(np.arange(-.8, 1.21, .01))]), "a shift": (lambda x, c: CLIP(x + c), [(c,) for c in np.arange(-10, 20.1, .25)]),
         "both, in logs": (lambda x, a, b: CLIP(np.exp(a + b * np.log(x))), [(a, b) for b in np.arange(.4, 1.61, .05) for a in np.arange(-1.5, 2.51, .05)])}


def fitted(rule, t, T, w):
    f, grid = RULES[rule]; e = [(w * np.abs(f(t, *c) - T)).sum() for c in grid]; c = grid[int(np.argmin(e))]; return (lambda x: f(x, *c)), [float(v) for v in c]


def read():
    S = {s: dict(np.load(file(s))) for s in SETS}; M = [k[2:] for k in S["dev"] if k.startswith("P_")]; D = S["dev"]; out = {}
    for rule in ("as they are", *RULES):
        err, early, const = {s: {} for s in S}, {s: {} for s in S}, {}
        for m in M:
            t = D[f"P_{m}"][0]; f, c = (lambda x: x, []) if rule == "as they are" else fitted(rule, t, D["T"], D["W"]); const[m] = c; q = {s: f(S[s][f"P_{m}"]) for s in S if s != "dev"}; o = t.copy()
            if c:
                for k in range(1, 6): r = D["fold"] == k; o[r] = fitted(rule, t[~r], D["T"][~r], D["W"][~r])[0](t[r])
            q["dev"] = o[None]
            for s in S: err[s][m] = np.abs(q[s] - S[s]["T"]).mean(0); early[s][m] = float(np.average((S[s]["T"] - q[s]).mean(0), weights=S[s]["W"]))
        out[rule] = dict(constants=const)
        for s in S:
            err[s]["no rates, two seeds"] = (err[s]["no rates s1"] + err[s]["no rates s2"]) / 2; w, G, C = S[s]["W"], S[s]["G"], S[s]["C"].astype(float); tot = lambda v: np.bincount(G, w * v, C.shape[1]); a = tot(err[s][REFERENCE]); R = {}  # noqa: E731, B023
            for m, v in err[s].items():
                b = tot(v); y = C @ b; d = 1 - (C @ a)[y > 0] / y[y > 0]; R[NAMES.get(m, m)] = dict(error=float(np.average(v, weights=w)), **({"early": early[s][m]} if m in early[s] else {}), **({} if m == REFERENCE else {"lower_by": [float(1 - a.sum() / b.sum()), *map(float, np.quantile(d, [.025, .975]))]}))
            out[rule][s] = R; print(f"{rule:14s} {s:7s}", " | ".join(f"{m} {v['error']:.2f}" + (" (%.1f [%.1f, %.1f])" % tuple(100 * x for x in v["lower_by"]) if "lower_by" in v else "") for m, v in R.items()))
    p = json.loads((RES / "one_equation.json").read_text())["loaded"]["primary"]; assert np.allclose(out["as they are"]["loaded"]["none"]["lower_by"], p, atol=1e-9), "the registered number must come back"; (RES / "recalibrated.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": {"rows": rows, "read": read}[sys.argv[1]](*sys.argv[2:])
