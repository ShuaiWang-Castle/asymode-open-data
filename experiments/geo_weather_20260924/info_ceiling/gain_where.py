"""Where do the three asymmetries help? (exploratory, after the registered primary reading of three_asym.py)

  python gain_where.py     error of the 90% restoration time of AsymODE against the same model without the asymmetries (seed 1), by the
                           neighbours' outages, the county's own outage, the forecast origin and the weather regime; and, by the neighbours'
                           outages only, against the controls that were read earlier (each with AsymODE trained on the same seed)
                           -> results/v1/info_ceiling/gain_where.json

Cells were fixed before the reading: the classes of the neighbours' outages (share out 50-150 km away at the forecast origin) and of the county's
own outage are those of the earlier restoration tables. Rows, design weights and the bootstrap over storm families as in the registered reading.
Signed error: forecast minus record, hours; negative = power promised too early."""
import json
import sys

import numpy as np

import evidence as E
from forecast_table import F
from post_onset import SIZE_BINS
from probe import RES

CONTROLS = ("none s1", "no neighbours s0", "no neighbours s1", "no neighbours s2", "no rates s1", "no rates s2", "no populations s1", "no inputs s1")


def mean_ci(v, sub, ctx):
    """design-weighted mean over sub with its 95% interval over storms (the draws of the registered reading)"""
    K = len(ctx["keys"]); W, G = ctx["W4"], ctx["G4"]; p, q = np.bincount(G[sub], (W * v)[sub], K), np.bincount(G[sub], W[sub], K); a, b = ctx["counts"] @ p, ctx["counts"] @ q
    return [float(p.sum() / q.sum()), *(float(x) for x in np.nanpercentile(np.where(b > 0, a / np.where(b > 0, b, 1), np.nan), [2.5, 97.5]))]


def main(*more):
    import screen
    ctx = E.setup(); W = ctx["W4"]; y0, sel, To = (np.concatenate([o[k] for o in ctx["org"]]) for k in ("y0", "sel", "To"))
    near = np.concatenate([screen.attach_burden(screen.shift_origin(ctx["F0"], d), "v1D", d, "real")["burden"][:, 1] for d in E.ORIGINS])
    t90 = lambda k: np.concatenate([E.t90_of(np.load(F(k)).astype(float)[j], o["y0"]) for j, o in enumerate(ctx["org"])])  # noqa: E731
    use = [c for c in CONTROLS if F(c).exists() and (c not in ("no populations s1", "no inputs s1") or "components" in more)]  # the two components only after their registered reading
    T = {k: t90(k) for k in dict.fromkeys([*use, *(f"AsymODE s{c[-1]}" for c in use)])}; ok = sel & np.all([~np.isnan(v) for v in T.values()], 0); cuts = [0, *E.BCUTS, np.inf]
    load = {f"neighbours out {lo:g}-{hi:g}": ok & (near >= lo) & (near < hi) for lo, hi in zip(cuts[:-1], cuts[1:])}
    rest = {"all": ok, **{f"own out {lo:g}-{hi:g}": ok & (y0 >= lo) & (y0 < hi) for lo, hi in SIZE_BINS}, **{f"origin +{d} h": ok & (ctx["O4"] == j) for j, d in enumerate(E.ORIGINS)}, **{f"regime {r}": ok & (ctx["R4"] == r) for r in sorted(set(ctx["R4"][ok]))}}

    def cell(c, s):
        q = f"AsymODE s{c[-1]}"; a, b = np.abs(T[q] - To), np.abs(T[c] - To); m = lambda v: float(np.average(v[s], weights=W[s]))  # noqa: E731
        return dict(rows=int(s.sum()), storms=int(len(np.unique(ctx["G4"][s]))), recorded=m(To), asymode=m(a), control=m(b), lower_by=E.ci(a, b, s, ctx), signed=dict(asymode=mean_ci(T[q] - To, s, ctx), control=mean_ci(T[c] - To, s, ctx)))
    out = {c: {k: cell(c, s) for k, s in ({**load, **rest} if c == "none s1" else {"all": ok, **load}).items()} for c in use}
    lo, hi = (load[k] for k in (list(load)[0], list(load)[-1]))
    for c in use:
        q = f"AsymODE s{c[-1]}"; a, b = np.abs(T[q] - To), np.abs(T[c] - To); d = E.draws(a, b, hi, ctx) - E.draws(a, b, lo, ctx)
        out[c]["highest minus lowest class"] = [E.point(a, b, hi, W) - E.point(a, b, lo, W), *(float(x) for x in np.nanpercentile(d, [2.5, 97.5]))]
    for c, v in out.items():
        print("==", c, "| highest minus lowest class: %+.1f points [%+.1f, %+.1f]" % tuple(100 * x for x in v["highest minus lowest class"]))
        for k, r in list(v.items())[:-1]: print("  %-24s n %5d  storms %3d  recorded %5.1f h  error %5.2f / %5.2f  lower by %5.1f%% [%5.1f, %5.1f]  signed %+5.1f [%+.1f, %+.1f] / %+5.1f [%+.1f, %+.1f]" % (k, r["rows"], r["storms"], r["recorded"], r["asymode"], r["control"], *(100 * x for x in r["lower_by"]), *r["signed"]["asymode"], *r["signed"]["control"]))
    out["outside"] = outside(ctx, {**load, "all": ok}, To, W, t90)
    (RES / "gain_where.json").write_text(json.dumps(out, indent=1) + "\n")


def outside(ctx, cells, To, W, t90):
    """The tuned outside models of ml_family.py and evidence.py in the same cells, against the mean error of three AsymODE seeds (one reference for all)."""
    n = ctx["n"]; T = {}
    for a in ("GRU", "GRUb", "GNN", "GNNb"):
        P = {d: np.full(n, np.nan) for d in E.ORIGINS}
        for k in range(1, 6):
            z = np.load(E.CACHE / f"ml_{a}_f{k}.npz")
            for d in E.ORIGINS: P[d][z["held"]] = z[f"T{d}"][z["held"]]
        T[a] = np.concatenate([P[d] for d in E.ORIGINS])
    T |= {a: np.load(E.CACHE / f"ml_{a}_cv.npy") for a in ("DH", "DHb")} | {a: np.load(E.CACHE / f"base_{a}.npy") for a in ("GBM_burden", "AFT_burden")}
    A = [t90(f"AsymODE s{k}") for k in range(3)]; ours = np.mean([np.abs(v - To) for v in A], 0); sg = np.mean([v - To for v in A], 0); out = {}
    for a, v in T.items():
        out[a] = {}
        for k, s0 in cells.items():
            s = s0 & np.isfinite(v); m = lambda x: float(np.average(x[s], weights=W[s])); e = np.abs(v - To)  # noqa: E731
            out[a][k] = dict(rows=int(s.sum()), asymode=m(ours), control=m(e), lower_by=E.ci(ours, e, s, ctx), signed=dict(asymode=mean_ci(sg, s, ctx), control=mean_ci(v - To, s, ctx)))
        print("== outside:", a); [print("  %-24s n %5d  error %5.2f / %5.2f  lower by %5.1f%% [%5.1f, %5.1f]  signed %+5.1f / %+5.1f" % (k, r["rows"], r["asymode"], r["control"], *(100 * x for x in r["lower_by"]), r["signed"]["asymode"][0], r["signed"]["control"][0])) for k, r in out[a].items()]
    return out


if __name__ == "__main__": main(*sys.argv[1:])
