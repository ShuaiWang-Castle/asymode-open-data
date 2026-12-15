"""DX1 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): where does the regional under-coverage that remains after the copula come
from? Descriptive diagnostic, no decisions. Peak origin, held-out storms of J4 (2023-25) and J11 (2014-17), leads 24 and 48 h,
rows with all four leads observed. The marginal is IND's (host prediction + the stratum's training residual pool), so
  u_iL = PIT of the observed residual within the pool,  z_iL = Phi^{-1}(u_iL).
  1 county calibration: central-90% coverage, mean z (bias), sd z (dispersion)
  2 pair products z_i z_j by pair type (sampled pairs): same storm and 2-degree cell; other storm, same cell; other storm,
    other cell within 300 km; other storm beyond 1000 km. Raw and centred at the period's mean z (covariance)
  3 persistence across storms (storm ids are in time order): for each storm x cell region, its mean z against the mean z of
    the earlier held-out regions in the same cell, and against the training regions' mean z in the same cell (out-of-fold)
The same statistics on the training rows (out-of-fold) of each split are reported for reference.
  python joint_drift_dx.py smoke     small subset: shapes and checks only, no readings
  python joint_drift_dx.py           -> results/v1/info_ceiling/joint_drift_dx.json
  python joint_drift_dx.py size      DX1b -> results/v1/info_ceiling/joint_drift_dx_size.json (size_smoke: checks only)
  python joint_drift_dx.py kappa     DX1c -> results/v1/info_ceiling/joint_drift_dx_kappa.json (kappa_smoke: checks only)
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_holdout as jh  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_gap import EVAL, SEED  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTD, SPLITS, LEADS, NPAIR = RES / "joint_drift_dx.json", ("J4", "J11"), (24, 48), 4_000_000


def pit(R, pools, st, rows, j):
    """PIT of each row's observed residual at lag index j within its stratum's training pool."""
    res = R["Y"][:, j] - R["pred"][:, j]; u = np.empty(len(rows))
    for s in np.unique(st[rows]):
        k = np.flatnonzero(st[rows] == s); m = rows[k]; pr = np.sort(res[pools[s]])
        lo, hi = np.searchsorted(pr, res[m], "left"), np.searchsorted(pr, res[m], "right")
        u[k] = (0.5 * (lo + hi) + 0.5) / (len(pr) + 1)
    return u


def pair_stats(R, rows, z, rng, mu):
    """Mean z_i z_j by pair type over sampled pairs (and all same-storm same-cell pairs)."""
    g, cx, cy, xyz = R["g"][rows], R["cx"][rows], R["cy"][rows], R["xyz"][rows]; n = len(rows); out = {}
    cell = cx.astype(np.int64) * 100_000 + cy
    i, j = rng.integers(0, n, NPAIR), rng.integers(0, n, NPAIR); keep = i != j; i, j = i[keep], j[keep]
    d = np.linalg.norm(xyz[i] - xyz[j], axis=1); ss, sc = g[i] == g[j], cell[i] == cell[j]
    types = {"other_storm_same_cell": ~ss & sc, "other_storm_other_cell_le300km": ~ss & ~sc & (d <= 300), "other_storm_gt1000km": ~ss & (d > 1000)}
    reg = {}
    for k, r in enumerate(zip(g, cell)):
        reg.setdefault(r, []).append(k)
    a = [(p, q) for mem in reg.values() if len(mem) > 1 for x, p in enumerate(mem) for q in mem[x + 1:]]
    ia, ja = (np.array([p for p, _ in a], int), np.array([q for _, q in a], int)) if a else (np.zeros(0, int), np.zeros(0, int))
    for name, (ii, jj) in {"same_storm_same_cell": (ia, ja), **{k: (i[m], j[m]) for k, m in types.items()}}.items():
        half = (g[ii] % 2 == 0)
        out[name] = dict(pairs=int(len(ii)), raw=float(np.mean(z[ii] * z[jj])) if len(ii) else None,
                         centred=float(np.mean((z[ii] - mu) * (z[jj] - mu))) if len(ii) else None,
                         centred_halves=[float(np.mean((z[ii][h] - mu) * (z[jj][h] - mu))) if h.any() else None for h in (half, ~half)])
    return out


def persistence(R, te, tr, zte, ztr):
    """Region mean z (storm x cell) against earlier held-out regions in the cell and against the training regions in the cell."""
    def regions(rows, z):
        cell = R["cx"][rows].astype(np.int64) * 100_000 + R["cy"][rows]; key = R["g"][rows].astype(np.int64) * 10_000_000_000 + cell
        u, inv = np.unique(key, return_inverse=True); m = np.bincount(inv, weights=z) / np.bincount(inv)
        return u // 10_000_000_000, u % 10_000_000_000, m, np.bincount(inv)
    gs, cs, ms, ns = regions(te, zte); gt, ct, mt, nt = regions(tr, ztr)
    train_mean = {c: float(np.average(mt[ct == c], weights=nt[ct == c])) for c in np.unique(ct)}
    order = np.argsort(gs, kind="stable"); hist, hn = np.full(len(gs), np.nan), np.zeros(len(gs), int)
    acc = {}; last_g = None; pend = []          # regions of one storm enter the history only after that storm
    for k in order:
        if gs[k] != last_g:
            for kk in pend:
                s0, w0, c0 = acc.get(cs[kk], (0.0, 0, 0)); acc[cs[kk]] = (s0 + ms[kk] * ns[kk], w0 + ns[kk], c0 + 1)
            pend, last_g = [], gs[k]
        c = cs[k]
        if c in acc and acc[c][1] > 0:
            hist[k], hn[k] = acc[c][0] / acc[c][1], acc[c][2]
        pend.append(k)
    trm = np.array([train_mean.get(c, np.nan) for c in cs]); out = {}
    for name, h in (("earlier_heldout", hist), ("training_cell_mean", trm)):
        v = np.isfinite(h); w = ns[v].astype(float)
        cw = lambda a, b: float(np.cov(a, b, aweights=w)[0, 1] / np.sqrt(np.cov(a, aweights=w) * np.cov(b, aweights=w)))  # noqa: E731
        out[name] = dict(regions=int(v.sum()), corr_weighted=cw(ms[v], h[v]) if v.sum() > 2 else None,
                         slope_weighted=float(np.polyfit(h[v], ms[v], 1, w=np.sqrt(w))[0]) if v.sum() > 2 else None)
        if name == "earlier_heldout":
            for lo in (1, 3, 10):
                vv = v & (hn >= lo)
                out[name][f"corr_hist_ge{lo}"] = float(np.corrcoef(ms[vv], h[vv])[0, 1]) if vv.sum() > 2 else None
                out[name][f"regions_hist_ge{lo}"] = int(vv.sum())
    return out


def one(split, smoke):
    R, b = rows_b(split, 0, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R)
    te, tr = np.flatnonzero((fl == jh.TEST) & elig), np.flatnonzero((fl < jh.TEST) & elig); out = dict(split=split, test_rows=int(len(te)))
    rng = np.random.default_rng([SEED, 1800, SPLITS.index(split)])
    for L in LEADS:
        j = R["lags"].index(L); ute = pit(R, pools, st, te, j); zte = ndtri(ute)
        ztr = zl[tr, EVAL.index(L)]
        mu = float(zte.mean())
        res = dict(county=dict(coverage90=float(np.mean((ute >= 0.05) & (ute <= 0.95))), below05=float(np.mean(ute < 0.05)), above95=float(np.mean(ute > 0.95)),
                               mean_z=mu, sd_z=float(zte.std())),
                   pairs_heldout=pair_stats(R, te, zte, rng, mu), pairs_training=pair_stats(R, tr, ztr, rng, float(ztr.mean())),
                   persistence=persistence(R, te, tr, zte, ztr))
        out[f"L{L}"] = res
        c = res["county"]; p = res["pairs_heldout"]; q = res["persistence"]
        if smoke:
            print(f"  smoke {split} L{L}: finite {np.isfinite(zte).all() and np.isfinite(ztr).all()} | u in (0,1) {bool(((ute > 0) & (ute < 1)).all())} | pair types {sorted(p)} "
                  f"| persistence keys {sorted(q)}", flush=True)
        else:
            print(f"  {split} L{L}: county {json.dumps({k: round(v, 3) for k, v in c.items()})} | held-out pairs centred "
                  + json.dumps({k: (round(v['centred'], 4) if v['centred'] is not None else None, v['pairs']) for k, v in p.items()})
                  + " | training pairs centred " + json.dumps({k: round(v['centred'], 4) for k, v in res['pairs_training'].items() if v['centred'] is not None})
                  + " | persistence " + json.dumps(q), flush=True)
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (DX1)", "leads": LEADS, "sampled_pairs": NPAIR}
    for sp in SPLITS:
        out[sp] = one(sp, smoke)
    if not smoke:
        OUTD.write_text(json.dumps(out, indent=1)); print("->", OUTD, flush=True)




def by_size(split, smoke):
    """DX1b: county PIT coverage and dispersion by stock tercile and stock-weighted, and at the clipping boundary (Y = 0), 24 / 48 h."""
    R, b = rows_b(split, 0, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R)
    te = np.flatnonzero((fl == jh.TEST) & elig); stock = R["stock"][te]; t3 = np.digitize(stock, np.quantile(stock, [1 / 3, 2 / 3])); out = {}
    for L in LEADS:
        j = R["lags"].index(L); u = pit(R, pools, st, te, j); z = ndtri(u); inside = (u >= 0.05) & (u <= 0.95); zero = R["Y"][te, j] <= 0
        res = dict(stock_weighted_coverage90=float(np.average(inside, weights=stock)), share_zero=float(zero.mean()),
                   coverage90_zero=float(inside[zero].mean()) if zero.any() else None, coverage90_nonzero=float(inside[~zero].mean()))
        for k in range(3):
            m = t3 == k
            res[f"tercile{k}"] = dict(rows=int(m.sum()), stock_median=float(np.median(stock[m])), coverage90=float(inside[m].mean()),
                                      below05=float(np.mean(u[m] < 0.05)), above95=float(np.mean(u[m] > 0.95)), mean_z=float(z[m].mean()), sd_z=float(z[m].std()))
        out[f"L{L}"] = res
        print(f"  {'smoke ' if smoke else ''}{split} L{L}: " + ("finite " + str(bool(np.isfinite(z).all())) if smoke else json.dumps(res)), flush=True)
    return out


def main_b(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (DX1b)"}
    for sp in SPLITS:
        out[sp] = by_size(sp, smoke)
    if not smoke:
        (RES / "joint_drift_dx_size.json").write_text(json.dumps(out, indent=1)); print("->", RES / "joint_drift_dx_size.json", flush=True)



def kappa(split, smoke):
    """DX1c: outage-weighted dispersion ratio kappa = sum N^2 (y - mean)^2 / sum N^2 var over held-out rows (pool mean / variance of
    the clipped draws pred + residual), overall and by stock tercile, with the coverage it implies for independent totals,
    2 Phi(1.645 / sqrt(kappa)) - 1; and the same with pools stratified by stock tercile as well (size-conditional marginal)."""
    from scipy.stats import norm
    R, b = rows_b(split, 0, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R)
    tr, te = np.flatnonzero((fl < jh.TEST) & elig), np.flatnonzero((fl == jh.TEST) & elig); stock = R["stock"]
    q3 = np.quantile(stock[tr], [1 / 3, 2 / 3]); s3 = np.digitize(stock, q3); out = {}
    for L in LEADS:
        j = R["lags"].index(L); res = R["Y"][:, j] - R["pred"][:, j]; y = R["Y"][te, j]; res_o = {}
        for name, key in (("pooled", st), ("size_stratified", st * 3 + s3)):
            mu, var = np.empty(len(te)), np.empty(len(te))
            for s in np.unique(key[te]):
                k = np.flatnonzero(key[te] == s); pool = pools[s] if name == "pooled" else tr[key[tr] == s]
                if len(pool) < 50:
                    pool = pools[st[te[k[0]]]]                         # IND's pool for the stratum (never empty)
                D_ = np.clip(R["pred"][te[k], j][:, None] + res[pool][None, :], 0, 1.5); mu[k], var[k] = D_.mean(1), D_.var(1)
            w = stock[te] ** 2; kap = float(np.sum(w * (y - mu) ** 2) / np.sum(w * var))
            r = dict(kappa=kap, implied_cov90=float(2 * norm.cdf(1.645 / np.sqrt(kap)) - 1),
                     kappa_unweighted=float(np.mean((y - mu) ** 2) / np.mean(var)))
            for t in range(3):
                m = s3[te] == t; r[f"kappa_t{t}"] = float(np.sum(w[m] * (y[m] - mu[m]) ** 2) / np.sum(w[m] * var[m]))
            res_o[name] = r
        out[f"L{L}"] = res_o
        bad = [f"{n}.{k}" for n, v in res_o.items() for k, x in v.items() if not np.isfinite(x)]
        print(f"  {'smoke ' if smoke else ''}{split} L{L}: " + (f"non-finite {bad} | test rows by tercile {np.bincount(s3[te], minlength=3).tolist()}" if smoke else json.dumps(res_o)), flush=True)
    return out


def main_c(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (DX1c)"}
    for sp in SPLITS:
        out[sp] = kappa(sp, smoke)
    if not smoke:
        (RES / "joint_drift_dx_kappa.json").write_text(json.dumps(out, indent=1)); print("->", RES / "joint_drift_dx_kappa.json", flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] in ("size", "size_smoke"):
        main_b(smoke=_ARGS[0] == "size_smoke")
    elif _ARGS and _ARGS[0] in ("kappa", "kappa_smoke"):
        main_c(smoke=_ARGS[0] == "kappa_smoke")
    else:
        main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
