"""Every model of the main table against the literal equation (descriptive; notes/ONE_EQUATION_SCOPE_20261224_ZH.md, "完整版自己的单项对照").

  python equation_table.py forecasts <set>    90% restoration times of the literal equation and of its own controls on a set (dev, mild, loaded), cached
  python equation_table.py read               errors, and by how much the literal equation's error is lower -> results/v1/info_ceiling/equation_table.json
  python equation_table.py seeds              the same with the errors of the equation and of "none" averaged over their training seeds (seeds.py); with seed 1 alone
                                              the first table must come back -> results/v1/info_ceiling/equation_table_seeds.json; intervals over storms only

Sets, rows, weights and draws are those of the registered readings (three_asym.py, new_storms.py, loaded_storms.py). Controls of the literal equation:
"no populations" and "no inputs" keep its hourly load; "none" and "no rates" have no ceiling and serve both versions. One training seed each."""
from __future__ import annotations

import json
import sys

import numpy as np

import evidence as E
from evidence import RUNS
from probe import RES, folds

OWN = {"AsymODE": ("v1r48_open_s1", "W+Cin+QO", None), "no populations": ("v1r48_opensir_s1", "W+Cin+QO", "population"), "no inputs": ("v1r48_openinp_s1", "W+Cin+QOb", "inputs")}
SHARED = {"none": "none s1", "no rates s1": "no rates s1", "no rates s2": "no rates s2"}
SETS = {"dev": "v1D", "mild": "v1N", "loaded": "v1H"}
OUT = ("GRUb", "GNNb", "DHb", "GBM_burden", "AFT_burden", "median", "ZHb")          # ZHb: the published self-exciting model (published_model.py)
f_ = lambda s, k: E.CACHE / f"eq_{s}_{k.replace(' ', '_')}.npy"  # noqa: E731


def inputs(F0, name, d, off):
    import screen
    Fe = screen.shift_origin(F0, d); return screen.attach_open(screen.asym_off(Fe, off) if off else Fe, name, d)


def engine(Fe, k, label, arm):
    import torch
    from asymode import gcrk_train as G
    ck = torch.load(RUNS / label / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fe, np.arange(min(64, len(Fe["y0"]))), None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]; e.model.rest.open = True; e.model.eval(); return e


def forecasts(s):
    """dev: held-out rows [origin x row]; new sets: each fold's model on all rows [fold, origin x row]"""
    import new_storms as N  # first: it puts src/ on the path
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2); name = SETS[s]; z = np.load(N.OUT / f"features_{name}.npz"); F0 = {k: z[k] for k in z.files}; n = len(F0["y0"])
    for m, (label, arm, off) in OWN.items():
        if f_(s, m).exists() or not all((RUNS / label / f"fold{k:02d}" / "final.pt").exists() for k in range(1, 6)): print(s, m, "there or not trained"); continue
        out = []
        for d in E.ORIGINS:
            Fe = inputs(F0, name, d, off); y0 = Fe["y0"].astype(float); T = np.full((5, n), np.nan)
            for k, dev, held in folds(): ix = held if s == "dev" else np.arange(n); T[k - 1, ix] = E.t90_of(G.export(engine(Fe, k, label, arm), Fe, ix)["P"][:, :48].astype(float), y0[ix])
            out.append(np.nansum(T, 0, keepdims=True) if s == "dev" else T)
        np.save(f_(s, m), np.concatenate(out, 1)); print(s, m, "done", flush=True)


def one(s, seeds=None):
    import loaded_storms as LS
    import new_outside as NO
    import new_storms as N
    import screen
    from forecast_table import F
    from post_onset import etr, ratio_ci
    from probe import B, BOOT_SEED
    from simple_bases import wmed
    name = SETS[s]; z, R, c0 = NO.load(name); reg, fam = z["regime"].astype(str), z["family"].astype(str); keys = sorted(set(zip(reg, fam))); gid = {k: j for j, k in enumerate(keys)}; g = np.array([gid[k] for k in zip(reg, fam)]); near = np.nan_to_num(np.concatenate([R[:, c0 + d - 1, 1] for d in E.ORIGINS])); Y0, To, sel = [], [], []
    for d in E.ORIGINS: Fs = screen.shift_origin(z, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); Y0.append(y0); To.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); sel.append((y0 >= .01) & (m[:, :48].sum(1) > 0))
    T, ok, W = np.concatenate(To), np.concatenate(sel), np.tile(z["w"].astype(float), 4) if s != "loaded" else np.ones(4 * len(reg)); P = {k: np.load(f_(s, k)) for k in OWN if f_(s, k).exists()}
    if s == "loaded": ok = LS.rows_of(name)[3]
    if s == "dev":
        ctx = E.setup(); n = ctx["n"]; T, ok, W = np.concatenate([o["To"] for o in ctx["org"]]), np.concatenate([o["sel"] for o in ctx["org"]]), ctx["W4"]; U4 = np.tile(np.arange(n), 4)
        for k, q in SHARED.items(): P[k] = np.concatenate([E.t90_of(np.load(F(q)).astype(float)[j], o["y0"]) for j, o in enumerate(ctx["org"])])[None]
        for a in ("GRUb", "GNNb"):
            p = {d: np.full(n, np.nan) for d in E.ORIGINS}
            for k in range(1, 6):
                c = np.load(E.CACHE / f"ml_{a}_f{k}.npz")
                for d in E.ORIGINS: p[d][c["held"]] = c[f"T{d}"][c["held"]]
            P[a] = np.concatenate([p[d] for d in E.ORIGINS])[None]
        P |= {"DHb": np.load(E.CACHE / "ml_DHb_cv.npy")[None], "GBM_burden": np.load(E.CACHE / "base_GBM_burden.npy")[None], "AFT_burden": np.load(E.CACHE / "base_AFT_burden.npy")[None]}; bc, med = np.digitize(near, E.BCUTS), np.full(len(T), np.nan)
        if (E.CACHE / "ml_ZHb_cv.npy").exists(): P["ZHb"] = np.load(E.CACHE / "ml_ZHb_cv.npy")[None]
        for k, dev, held in folds():
            tr, te = np.isin(U4, dev) & ok, np.isin(U4, held) & ok; whole = wmed(T[tr], W[tr])
            for q in np.unique(bc[te]): a = tr & (bc == q); med[te & (bc == q)] = wmed(T[a], W[a]) if a.sum() >= 10 else whole
        P["median"] = med[None]; from_ = lambda a, b, m: [float(x) for x in E.ci(a, b, m, ctx)]  # noqa: E731
    else:
        for k, q in SHARED.items():
            if not f_(s, k).exists(): np.save(f_(s, k), np.concatenate([np.stack([E.t90_of(p.astype(float), Y0[j]) for p in N.rollout(z, name, q, d)]) for j, d in enumerate(E.ORIGINS)], 1))
            P[k] = np.load(f_(s, k))
        for a in OUT:
            if (NO.DIR / f"{a}_{name}.npy").exists(): P[a] = np.load(NO.DIR / f"{a}_{name}.npy")
        G4, rng, counts = np.tile(g, 4), np.random.default_rng(BOOT_SEED), np.zeros((B, len(keys))); here = sorted(set(G4[ok]))
        for r in N.REG:
            js = np.array([j for j in here if keys[j][0] == r], int)
            if len(js): counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
        from_ = lambda a, b, m: [float(x) for x in ratio_ci(a, b, m, W, keys, g=G4, counts=counts)]  # noqa: E731
    err = {k: np.abs(p - T).mean(0) for k, p in P.items()}
    if seeds:
        from seeds import f_ as seed_file
        for k, m in (("AsymODE", "equation"), ("none", "none")): err[k] = np.mean([np.abs(np.load(seed_file(s, m, q)) - T).mean(0) for q in seeds], 0); del P[k]  # noqa: E702
    ok = ok & np.all([np.isfinite(v) for v in err.values()], 0); two = (err["no rates s1"] + err["no rates s2"]) / 2; cells = {"all": ok, "nearby under 0.5%": ok & (near < .005), "nearby 0.5-5%": ok & (near >= .005) & (near < .05), "nearby over 5%": ok & (near >= .05)}; res = dict(rows=int(ok.sum()), models={})
    for k, v in {**err, "no rates, two seeds": two}.items(): res["models"][k] = {c: dict(error=float(np.average(v[m], weights=W[m])), early=float(np.average((T - P[k]).mean(0)[m], weights=W[m])) if k in P else None, **({} if k == "AsymODE" else dict(lower_by=from_(err["AsymODE"], v, m)))) for c, m in cells.items() if m.sum() > 9}
    return res


def read():
    D = {s: one(s) for s in SETS}; (RES / "equation_table.json").write_text(json.dumps(D, indent=1) + "\n"); Q = json.loads((RES / "one_equation.json").read_text())
    for s, a, b in (("dev", Q["dev"]["error"]["QO"]["t90"], Q["dev"]["primary"][0]), ("mild", Q["new"]["error"]["QO"], Q["new"]["primary"][0]), ("loaded", Q["loaded"]["error"]["QO s1"][0], Q["loaded"]["primary"][0])): m = D[s]["models"]; print(s, D[s]["rows"], "rows | registered error %.3f here %.3f | registered gain %.4f here %.4f" % (a, m["AsymODE"]["all"]["error"], b, m["none"]["all"]["lower_by"][0]))
    for k in dict.fromkeys(k for s in D.values() for k in s["models"]): print("%-20s" % k, " | ".join("%5.2f %s" % (v["error"], "%.1f [%.1f, %.1f]" % tuple(100 * x for x in v["lower_by"]) if "lower_by" in v else "") if (v := D[s]["models"].get(k, {}).get("all")) else "--" for s in D))


def seeds():
    import seeds as SD
    old = json.loads((RES / "equation_table.json").read_text()); S = [q for q in SD.SEEDS if all(SD.f_(s, m, q).exists() for s in SETS for m in ("equation", "none"))]; near = lambda a, b: abs(a - b) < 1e-9  # noqa: E731
    for s in SETS:
        r = one(s, (1,)); assert r["rows"] == old[s]["rows"] and all(near(r["models"][k][c]["error"], v["error"]) and ("lower_by" not in v or np.allclose(r["models"][k][c]["lower_by"], v["lower_by"], atol=1e-9)) for k, m in old[s]["models"].items() for c, v in m.items()), s; print(s, "with seed 1 alone the first table comes back", flush=True)
    if len(S) < 2: print("seeds", S, "nothing else to read"); return
    D = {"seeds": S, **{s: one(s, S) for s in SETS}}; (RES / "equation_table_seeds.json").write_text(json.dumps(D, indent=1) + "\n")
    for k in dict.fromkeys(k for s in SETS for k in D[s]["models"]): print("%-20s" % k, " | ".join("%5.2f %s" % (v["error"], "%.1f [%.1f, %.1f]" % tuple(100 * x for x in v["lower_by"]) if "lower_by" in v else "") if (v := D[s]["models"].get(k, {}).get("all")) else "--" for s in SETS))


if __name__ == "__main__": {"forecasts": forecasts, "read": read, "seeds": seeds}[sys.argv[1]](*sys.argv[2:])
