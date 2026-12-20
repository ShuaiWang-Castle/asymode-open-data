"""Post hoc PH32 (notes/SCC_20261220_ZH.md, registered 2026-12-20 04:54 before running; descriptive, changes no verdict).
Size-aware calibration on training aggregates of ALL kinds, storm-weighted (each storm's aggregates in one size class weigh 1 in
total): SZA (Mondrian by size class 5-9 / 10-19 / 20-49 / >= 50 counties), SZC (linear quantile regression of the score on
(1, log|A|)), MVK (quantile regression on kind and size-class indicators: the batch multivalid form over overlapping groups),
C3SZA (C3's score with SZA), and a learning curve keeping 0, 1/4 or 1/2 of the training storms with >= 50-county aggregates.
Both origins and periods, prospective, alpha 0.10, ten seeds; storm (hindcast) or event-chain (daily) bootstrap, B = 2000.
  python rt_ph32.py [smoke]   -> results/v1/info_ceiling/rt_ph32.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402
from sklearn.linear_model import QuantileRegressor  # noqa: E402

E = P3.E
SMOKE = bool(_ARGS) and _ARGS[0] == "smoke"
REFS2 = bool(_ARGS) and _ARGS[0] == "refs2"        # PH32b: readings for WCP and COCQR only
OUT = E.RES / ("rt_ph32_smoke.json" if SMOKE else ("rt_ph32b.json" if REFS2 else "rt_ph32.json"))
SEEDS = (0,) if SMOKE else tuple(range(10))
EDGES = np.asarray((10, 20, 50))
NC = 4
AL = 0.10
REF = ("WCP", "COCQR", "C3") if REFS2 else ("CONF1", "KIND", "CONF", "CQR", "CC", "DEC", "C3")
NEWM = () if REFS2 else ("SZA", "SZC", "MVK", "C3SZA")
FRACS = (0.0, 0.25, 0.5)
NDRAW = 2 if SMOKE else 10


def cls_of(n):
    return np.searchsorted(EDGES, n, side="right")


def pool(Ptr, m, sd, kinds):
    S, C, K, ST, N = [], [], [], [], []
    for ki, k in enumerate(kinds):
        d = Ptr.k.get(k)
        if d is None or not len(d["y"]):
            continue
        S.append(E.score(d, m, sd, AL)); C.append(cls_of(d["n"])); K.append(np.full(len(d["y"]), ki)); ST.append(d["storm"].astype(np.int64))
        N.append(d["n"].astype(float))
    S, C, K, ST, N = (np.concatenate(x) for x in (S, C, K, ST, N))
    _, inv, cnt = np.unique(ST * 8 + C, return_inverse=True, return_counts=True)
    return S, C, K, ST, 1.0 / cnt[inv], N


def wq(s, w, al=AL, w_test=1.0, cap=10.0):
    o = np.argsort(s); s_, c = s[o], np.cumsum(w[o]); j = np.searchsorted(c, (1 - al) * (c[-1] + w_test) - 1e-12)
    return float(s_[j]) if j < len(s_) else cap


def sza_factors(S, C, W, keep=None):
    f = np.full(NC, np.nan); ok = np.ones(len(S), bool) if keep is None else keep
    for j in range(NC):
        m = ok & (C == j)
        if m.any():
            f[j] = wq(S[m], W[m])
    for j in range(NC):                                        # borrow the nearest smaller class with data (then larger)
        if np.isnan(f[j]):
            lo = [i for i in range(j - 1, -1, -1) if not np.isnan(f[i])]; hi = [i for i in range(j + 1, NC) if not np.isnan(f[i])]
            f[j] = f[lo[0]] if lo else f[hi[0]]
    return f


def qr(X, s, w):
    return QuantileRegressor(quantile=1 - AL, alpha=0.0, fit_intercept=False, solver="highs").fit(X, s, sample_weight=w).coef_


def mv_feat(kidx, c, nk):
    X = np.zeros((len(c), nk + NC - 1)); X[np.arange(len(c)), kidx] = 1.0
    for j in range(1, NC):
        X[c == j, nk + j - 1] = 1.0
    return X


def new_intervals(Pt, Ptr, m, sd, kinds, keep_storms=None):
    base = "C3" if m == "C3SZA" else "CONF1"; S, C, K, ST, W, N = pool(Ptr, base, sd, kinds); out = {}
    if m in ("SZA", "C3SZA"):
        keep = None if keep_storms is None else ((C != NC - 1) | np.isin(ST, keep_storms))
        f = sza_factors(S, C, W, keep)
        for k, d in Pt.k.items():
            out[k] = E.interval(d, base, sd, AL, f[cls_of(d["n"])])
    elif m == "SZC":
        beta = qr(np.c_[np.ones(len(S)), np.log(N)], S, W)
        for k, d in Pt.k.items():
            out[k] = E.interval(d, base, sd, AL, np.clip(np.c_[np.ones(len(d["n"])), np.log(d["n"].astype(float))] @ beta, 0.1, 10.0))
    elif m == "MVK":
        beta = qr(mv_feat(K, C, len(kinds)), S, W)
        for k, d in Pt.k.items():
            X = mv_feat(np.full(len(d["n"]), kinds.index(k)), cls_of(d["n"]), len(kinds))
            out[k] = E.interval(d, base, sd, AL, np.clip(X @ beta, 0.1, 10.0))
    return out


def accumulate_new(Pt, Ptr, methods, kinds, keep_storms=None, seeds=SEEDS):
    acc = {}
    for m in methods:
        a = {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()}
        for sd in seeds:
            for k, (l_, h_) in new_intervals(Pt, Ptr, m, sd, kinds, keep_storms).items():
                y = Pt.k[k]["y"]; a[k][0] += ((l_ <= y) & (y <= h_)) / len(seeds); a[k][1] += E.winkler(l_, h_, y, AL) / len(seeds)
        acc[m] = a
    return acc


def readings(Pt, acc, CL, ids):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]
    cls = {k: cls_of(Pt.k[k]["n"]) for k in kinds}; st = {}
    for m, a in acc.items():
        bs, ps = [], []
        for j in range(NC):
            S = np.zeros(len(CL.U)); Cn = np.zeros(len(CL.U))
            for k in kinds:
                msk = cls[k] == j
                if msk.any():
                    S += np.bincount(CL.ix[k][msk], a[k][0][msk], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
            den = CL.W @ Cn; bs.append((CL.W @ S) / np.where(den > 0, den, np.nan)); ps.append(S.sum() / max(Cn.sum(), 1))
        bs = np.stack(bs); size_b = np.nanmean(np.abs(bs - 0.90), 0); size_p = float(np.mean(np.abs(np.array(ps) - 0.90)))
        cb = {k: CL.mean_boot(k, a[k][0]) for k in kinds}; wb = {k: CL.mean_boot(k, a[k][1]) for k in kinds}
        te_b = np.nanmean(np.stack([np.abs(cb[k][0] - 0.90) for k in tk]), 0); te_p = float(np.mean([abs(cb[k][1] - 0.90) for k in tk]))
        st[m] = dict(bs=bs, ps=ps, size=(size_b, size_p), te=(te_b, te_p), wb=wb)
    out = {}
    for m, s in st.items():
        c3 = st["C3"]
        dw_b = np.nanmean(np.stack([s["wb"][k][0] / c3["wb"][k][0] - 1 for k in kinds]), 0) * 100
        dw_p = float(np.mean([s["wb"][k][1] / c3["wb"][k][1] - 1 for k in kinds]) * 100)
        out[m] = dict(class_cov=[P3.ci(s["bs"][j], s["ps"][j]) for j in range(NC)], size_TE=P3.ci(*s["size"]), TE=P3.ci(*s["te"]), dW_vs_C3=P3.ci(dw_b, dw_p),
                      size_TE_minus_C3=P3.ci(s["size"][0] - c3["size"][0], s["size"][1] - c3["size"][1]),
                      TE_minus_C3=P3.ci(s["te"][0] - c3["te"][0], s["te"][1] - c3["te"][1]),
                      ge50_minus_C3=P3.ci(s["bs"][NC - 1] - c3["bs"][NC - 1], s["ps"][NC - 1] - c3["ps"][NC - 1]))
    out["_n_per_class"] = [int(sum(int((cls[k] == j).sum()) for k in kinds)) for j in range(NC)]
    out["_clusters_per_class"] = [int(len(np.unique(np.concatenate([ids[k][cls[k] == j] for k in kinds])))) for j in range(NC)]
    return out


def main():
    out = {"design": "notes/SCC_20261220_ZH.md PH32 (registered 2026-12-20 04:54 before running)"}
    for origin, fn in (("hindcast", "PHX"), ("daily", "RTX")):
        for sp in (("J4",) if SMOKE else ("J4", "J11")):
            Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS)
            ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Z[f"test|{k}|chain"] for k in Pt.k}
            CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2)
            kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
            acc = P3.accumulate(Pt, Ptr, REF, AL, f"ph32{origin}{sp}", seeds=SEEDS)
            acc.update(accumulate_new(Pt, Ptr, NEWM, kinds))
            r = readings(Pt, acc, CL, ids)
            if REFS2:
                out.setdefault(origin, {})[sp] = r; print(origin, sp, "done", flush=True); continue
            S, C, K, ST, W, N = pool(Ptr, "CONF1", 0, kinds); big = np.unique(ST[C == NC - 1]); lc = {}
            for fr in FRACS:
                rows = []
                for dr in range(NDRAW if fr > 0 else 1):
                    rng = np.random.default_rng([E.SEED, 321, dr, int(fr * 100), len(big)])
                    keep = rng.choice(big, int(round(fr * len(big))), replace=False) if fr > 0 else np.zeros(0, np.int64)
                    a = accumulate_new(Pt, Ptr, ("SZA",), kinds, keep)["SZA"]
                    cls = {k: cls_of(Pt.k[k]["n"]) for k in Pt.k if len(Pt.k[k]["y"])}
                    cov = [float(np.concatenate([a[k][0][cls[k] == j] for k in cls]).mean()) for j in range(NC)]
                    rows.append(cov)
                rows = np.array(rows); lc[str(fr)] = dict(class_cov=rows.mean(0).tolist(), size_TE=float(np.mean(np.abs(rows - 0.90).mean(1))),
                                                          ge50_sd=float(rows[:, -1].std()), n_large_storms_kept=int(round(fr * len(big))))
            lc["1.0"] = dict(class_cov=[x[0] for x in r["SZA"]["class_cov"]], size_TE=r["SZA"]["size_TE"][0], n_large_storms_kept=int(len(big)))
            r["learning_curve_SZA"] = lc; r["_n_train_large_storms"] = int(len(big)); r["_n_train_aggs"] = int(len(S))
            out.setdefault(origin, {})[sp] = r
            print(origin, sp, "done | Size C3 %.1f SZA %.1f SZC %.1f MVK %.1f" % tuple(100 * r[m]["size_TE"][0] for m in ("C3", "SZA", "SZC", "MVK")) if not SMOKE
                  else f"smoke ok: methods {sorted(acc)}", flush=True)
    if not SMOKE:
        OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
        print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
