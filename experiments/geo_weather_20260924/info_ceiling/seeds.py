"""Five training seeds of the equation, of the model without the three asymmetries and of the simpler version (notes/SEEDS_SCOPE_20261224_ZH.md).

  python seeds.py forecasts <set>    90% restoration times of every seed whose five folds are trained, on a set (dev, mild, loaded), cached
  python seeds.py check              code check: with seed 1 alone the registered numbers come back
  python seeds.py read               -> results/v1/info_ceiling/seeds.json

Rows, weights and storm draws are those of the registered readings (three_asym.py, new_storms.py, loaded_storms.py). The error of a model is the mean of the
errors of its seeds, not the error of their mean forecast. Intervals resample storm families within regime and, for each model on its own, its seeds.
Beside the main reading, descriptive: every seed's times multiplied by one factor fitted on the development storms (first rule of recalibrated.py; there the
factor of a fold comes from the other folds), and every storm counted once (loaded_storms.py)."""
from __future__ import annotations

import json
import sys
from functools import lru_cache

import numpy as np

import evidence as E
from evidence import RUNS
from probe import RES, folds

SEEDS, SETS, DRAWS = (0, 1, 2, 3, 4), {"dev": "v1D", "mild": "v1N", "loaded": "v1H"}, 4000
MODELS = {"equation": "v1r48_open_s{}", "none": "v1r48_symm_s{}", "simpler": "v1r48_rkm_s{}"}
f_ = lambda s, m, q: E.CACHE / f"seed_{s}_{m}_{q}.npy"  # noqa: E731
trained = lambda m, q: all((RUNS / MODELS[m].format(q) / f"fold{k:02d}" / "final.pt").exists() for k in range(1, 6))  # noqa: E731


def forecasts(s):
    """dev: held-out rows [1, origin x row]; new sets: each fold's model on all rows [5, origin x row]"""
    import equation_table as Q
    import forecast_table as T
    import new_storms as N
    import torch
    import three_asym as A
    from asymode import gcrk_train as G
    torch.set_num_threads(2); name = SETS[s]; z = np.load(N.OUT / f"features_{name}.npz"); F0 = {k: z[k] for k in z.files}; n = len(F0["y0"])
    for m, lab in MODELS.items():
        for q in SEEDS:
            if f_(s, m, q).exists() or not trained(m, q): continue
            L, out = lab.format(q), []
            for d in E.ORIGINS:
                if m == "equation":
                    Fe = Q.inputs(F0, name, d, None); y0 = Fe["y0"].astype(float); t = np.full((5, n), np.nan)
                    for k, dev, held in folds(): ix = held if s == "dev" else np.arange(n); t[k - 1, ix] = E.t90_of(G.export(Q.engine(Fe, k, L, "W+Cin+QO"), Fe, ix)["P"][:, :48].astype(float), y0[ix])
                    out.append(np.nansum(t, 0, keepdims=True) if s == "dev" else t); continue
                import screen
                y0 = screen.shift_origin(F0, d)["y0"].astype(float); how = ("off", L, "W+Cin", "all") if m == "none" else ("evidence", L, "W+Cin+RK", None)
                if s == "dev": P = A.rollout(F0, L, how[2], "all", d, n) if m == "none" else E.rollout(F0, L, how[2], d, n); out.append(E.t90_of(P[:, :48].astype(float), y0)[None])
                else: T.ARMS["seed"] = how; out.append(np.stack([E.t90_of(p.astype(float), y0) for p in N.rollout(F0, name, "seed", d)]))
            np.save(f_(s, m, q), np.concatenate(out, 1)); print(s, m, "seed", q, "cached", flush=True)


@lru_cache(None)
def rows(s):
    """recorded times, rows of the reading, weights, storm family of every row, and the draws of families"""
    import loaded_storms as LS
    import new_storms as N
    import screen
    from post_onset import etr
    name = SETS[s]; z = np.load(N.OUT / f"features_{name}.npz"); F0 = {k: z[k] for k in z.files}; reg, fam = F0["regime"].astype(str), F0["family"].astype(str)
    if s == "dev": c = E.setup(); To, ok, W = np.concatenate([o["To"] for o in c["org"]]), np.concatenate([o["sel"] for o in c["org"]]), c["W4"]
    elif s == "loaded": _, _, To, ok, _ = LS.rows_of(name); W = np.ones(len(To))
    else:
        To, ok = [], []
        for d in E.ORIGINS: Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); To.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); ok.append((y0 >= .01) & (m[:, :48].sum(1) > 0))
        To, ok, W = np.concatenate(To), np.concatenate(ok), np.tile(F0["w"].astype(float), 4)
    lab = np.tile(np.array([f"{a}|{b}" for a, b in zip(reg, fam)]), 4); return To, ok, W, lab


@lru_cache(None)
def factors(m, q):
    """one factor for the times of one seed, fitted on the scored development cases; and for each fold the factor from the other folds"""
    from recalibrated import fitted
    To, ok, W, _ = rows("dev"); t = np.load(f_("dev", m, q))[0]; ok = ok & np.isfinite(t) & np.isfinite(To); fold = np.zeros(len(t) // 4, int)
    for k, dev, held in folds(): fold[held] = k
    fold = np.tile(fold, 4); fit = lambda r: fitted("a factor", t[r], To[r], W[r])[1][0]; return fit(ok), np.array([1.0] + [fit(ok & (fold != k)) for k in range(1, 6)])[fold]  # noqa: E731


def times(s, m, q, corrected):
    t = np.load(f_(s, m, q))
    if not corrected: return t
    from recalibrated import CLIP
    c, by_fold = factors(m, q); return CLIP((by_fold if s == "dev" else c) * t)


def gain(s, a, b, seeds, draws=DRAWS, corrected=False, storms_once=False):
    """by how much the error of model a is lower than that of model b; seeds: the same list for both"""
    To, ok, W, lab = rows(s); err = {(m, q): np.abs(times(s, m, q, corrected) - To).mean(0) for m in (a, b) for q in seeds}; ok = ok & np.all([np.isfinite(v) for v in err.values()], 0); keys = sorted(set(lab[ok])); g = np.array([keys.index(x) if x in set(keys) else -1 for x in lab])
    if storms_once: W = W / np.where(g >= 0, np.bincount(g[ok], W[ok], len(keys))[g], 1.0)
    tot = {k: np.bincount(g[ok], (W * v)[ok], len(keys)) for k, v in err.items()}; rng, C = np.random.default_rng(20261225), np.zeros((draws, len(keys)))
    for r in sorted({k.split("|")[0] for k in keys}): js = np.array([j for j, k in enumerate(keys) if k.split("|")[0] == r]); C[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=draws)
    A, B_ = (np.stack([tot[m, q] for q in seeds]) for m in (a, b)); S = len(seeds); na, nb = (rng.multinomial(S, np.full(S, 1 / S), size=draws) for _ in "ab"); full = 1 - ((na @ A) * C).sum(1) / ((nb @ B_) * C).sum(1); storms = 1 - (C @ A.sum(0)) / (C @ B_.sum(0)); q3 = lambda x: [float(1 - A.sum() / B_.sum()), *map(float, np.nanquantile(x, [.025, .975]))]  # noqa: E731
    w = W[ok].sum(); e = {m: [float(tot[m, q].sum() / w) for q in seeds] for m in (a, b)}; return dict(rows=int(ok.sum()), storm_families=len(keys), seeds=list(seeds), error_by_seed=e, lower_by=q3(full), lower_by_storms_only=q3(storms), pairs_of_seeds=S * S, pairs_with_lower_error=int(sum(x < y for x in e[a] for y in e[b])))


def check():
    from equation_table import RES as R
    one, L, N = (json.loads((R / f"{k}.json").read_text()) for k in ("one_equation", "loaded_storms", "new_storms"))
    for s, a, v in (("loaded", "equation", one["loaded"]["primary"]), ("loaded", "simpler", L["primary"]), ("dev", "equation", one["dev"]["primary"]), ("mild", "equation", one["new"]["primary"]), ("mild", "simpler", N["primary"])):
        if f_(s, a, 1).exists() and f_(s, "none", 1).exists(): x = gain(s, a, "none", (1,)); print("%-7s %-9s registered %.4f [%.3f, %.3f]   here %.4f [%.3f, %.3f]  rows %d" % (s, a, *v, *x["lower_by"], x["rows"]))
    c, o = (json.loads((R / f"{k}.json").read_text()) for k in ("recalibrated", "one_equation"))
    for s in SETS:
        if all(f_(k, m, 1).exists() for k in {s, "dev"} for m in ("equation", "none")): x = gain(s, "equation", "none", (1,), corrected=True); print("%-7s factors %.4f %.4f (stored %.4f %.4f); lower by %.4f [%.3f, %.3f] (stored %.4f [%.3f, %.3f])" % (s, factors("equation", 1)[0], factors("none", 1)[0], c["a factor"]["constants"]["AsymODE"][0], c["a factor"]["constants"]["none"][0], *x["lower_by"], *c["a factor"][s]["none"]["lower_by"]))
    if f_("loaded", "equation", 1).exists() and f_("loaded", "none", 1).exists(): x = gain("loaded", "equation", "none", (1,), storms_once=True); print("storms count once %.4f [%.3f, %.3f] (stored %.4f [%.3f, %.3f])" % (*x["lower_by"], *o["loaded"]["storms_count_once"]))


def read():
    out = {}
    for s in SETS:
        for a in ("equation", "simpler"):
            S = [q for q in SEEDS if f_(s, a, q).exists() and f_(s, "none", q).exists()]; out.setdefault(s, {})[a] = r = gain(s, a, "none", S); print("%-7s %-9s seeds %s: lower by %.1f%% [%.1f, %.1f] (storms only [%.1f, %.1f]); %d of %d pairs of seeds" % (s, a, S, *(100 * x for x in r["lower_by"]), *(100 * x for x in r["lower_by_storms_only"][1:]), r["pairs_with_lower_error"], r["pairs_of_seeds"]))
            r["factors"] = {m: [factors(m, q)[0] for q in S] for m in (a, "none")}
            for name, k in (("with_a_factor", dict(corrected=True)), ("storms_count_once", dict(storms_once=True))): r[name] = x = gain(s, a, "none", S, **k); print("        %-18s lower by %.1f%% [%.1f, %.1f]" % (name, *(100 * v for v in x["lower_by"])))
    (RES / "seeds.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": {"forecasts": forecasts, "check": check, "read": read}[sys.argv[1]](*sys.argv[2:])
