"""How good are rules without a model, and does the weighting matter? (descriptive; asked by the second round of reviews, after all registered readings)

  python simple_bases.py     -> results/v1/info_ceiling/simple_bases.json

Rules, fitted on the training storms of each fold with the design weights: one median for all; a median per class of the neighbours' outages at the
origin; a median per class of the county's own outage; both classes together; and the constant "later than 48 hours" (scored as 49, the value of a
censored record). Errors of the 90% restoration time in hours, with the design weights of the registered readings and as plain means over rows, by
class of the neighbours' outages, for these rules, the ablation and the outside models. Rows and bootstrap as in gain_where.py."""
import json

import numpy as np

import evidence as E
from forecast_table import F
from post_onset import SIZE_BINS
from probe import RES, folds


def wmed(v, w): o = np.argsort(v); c = np.cumsum(w[o]); return float(v[o][np.searchsorted(c, .5 * c[-1])])


def main():
    import screen
    ctx = E.setup(); W, n = ctx["W4"], ctx["n"]; y0, sel, To = (np.concatenate([o[k] for o in ctx["org"]]) for k in ("y0", "sel", "To")); U4 = np.tile(np.arange(n), 4)
    near = np.concatenate([screen.attach_burden(screen.shift_origin(ctx["F0"], d), "v1D", d, "real")["burden"][:, 1] for d in E.ORIGINS]); t90 = lambda k: np.concatenate([E.t90_of(np.load(F(k)).astype(float)[j], o["y0"]) for j, o in enumerate(ctx["org"])])  # noqa: E731
    T = {k: t90(k) for k in ("AsymODE s0", "AsymODE s1", "AsymODE s2", "none s1", "no populations s1", "no inputs s1", "no rates s1", "no rates s2", "no neighbours s0", "no neighbours s1", "no neighbours s2")}; ok = sel & np.all([~np.isnan(v) for v in T.values()], 0)
    for a in ("GRU", "GRUb", "GNN", "GNNb"):
        P = {d: np.full(n, np.nan) for d in E.ORIGINS}
        for k in range(1, 6):
            z = np.load(E.CACHE / f"ml_{a}_f{k}.npz")
            for d in E.ORIGINS: P[d][z["held"]] = z[f"T{d}"][z["held"]]
        T[a] = np.concatenate([P[d] for d in E.ORIGINS])
    T |= {"DHb": np.load(E.CACHE / "ml_DHb_cv.npy"), "DH": np.load(E.CACHE / "ml_DH_cv.npy"), "GBM_burden": np.load(E.CACHE / "base_GBM_burden.npy"), "AFT_burden": np.load(E.CACHE / "base_AFT_burden.npy")}
    bc = np.digitize(near, E.BCUTS); sc = np.digitize(y0, [b[0] for b in SIZE_BINS][1:]); one = np.zeros(len(To), int); rules = {"one median": one, "median by neighbours' class": bc, "median by own class": sc, "median by both classes": 10 * bc + sc}
    for name, g in rules.items():
        p = np.full(len(To), np.nan)
        for k, dev, held in folds():
            tr, te = np.isin(U4, dev) & sel, np.isin(U4, held) & sel; whole = wmed(To[tr], W[tr])
            for q in np.unique(g[te]): a = tr & (g == q); p[te & (g == q)] = wmed(To[a], W[a]) if a.sum() >= 10 else whole
        T[name] = p
    T["always later than 48 h"] = np.full(len(To), 49.0)
    cuts = [0, *E.BCUTS, np.inf]; cells = {"all": ok, **{f"neighbours out {lo:g}-{hi:g}": ok & (near >= lo) & (near < hi) for lo, hi in zip(cuts[:-1], cuts[1:])}}; ours = np.mean([np.abs(T[f"AsymODE s{k}"] - To) for k in range(3)], 0); one = np.ones_like(W); ctx1 = dict(ctx, W4=one); R = {"cells": {}, "models": {}}
    for c, s in cells.items(): R["cells"][c] = dict(rows=int(s.sum()), share_of_weight=float(W[s].sum() / W[ok].sum()), recorded=float(np.average(To[s], weights=W[s])), recorded_rows=float(To[s].mean()), later_than_48=float(np.average(To[s] > 48, weights=W[s])))
    for k, v in {"AsymODE, three seeds": None, **T}.items():
        e = ours if v is None else np.abs(v - To); R["models"][k] = {}
        for c, s0 in cells.items():
            s = s0 & np.isfinite(e); r = dict(error=float(np.average(e[s], weights=W[s])), error_rows=float(e[s].mean()))
            if v is not None and not k.startswith("AsymODE"):
                a = np.abs(T[f"AsymODE {k[-2:]}"] - To) if k[-2:] in ("s0", "s1", "s2") else ours; r.update(lower_by=E.ci(a, e, s, ctx), lower_by_rows=E.ci(a, e, s, ctx1))
            R["models"][k][c] = r
    (RES / "simple_bases.json").write_text(json.dumps(R, indent=1) + "\n")
    for c, r in R["cells"].items(): print("%-28s rows %5d  weight %.2f  recorded %.1f h (rows %.1f)  later than 48 h: %.2f" % (c, r["rows"], r["share_of_weight"], r["recorded"], r["recorded_rows"], r["later_than_48"]))
    for k, v in R["models"].items(): print("%-30s" % k, " ".join("%5.2f" % r["error"] for r in v.values()), "| rows", " ".join("%5.2f" % r["error_rows"] for r in v.values()), "| lower by" + " %.1f%% [%.1f, %.1f]" % tuple(100 * x for x in v["all"]["lower_by"]) + " rows %.1f%% [%.1f, %.1f]" % tuple(100 * x for x in v["all"]["lower_by_rows"]) if "lower_by" in v["all"] else "")


if __name__ == "__main__": main()
