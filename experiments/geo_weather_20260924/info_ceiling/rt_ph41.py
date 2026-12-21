"""PH41 (notes/SCC_20261220_ZH.md, registered 2026-12-21 17:31 with the amendment of 17:43, before running; changes no verdict).

MVP: BatchMVP (Jung, Noarov, Ramalingam & Roth 2023, algorithm 1) replacing MVK. Calibration set, score and weights as MVK
(training aggregates of all kinds, CONF1's normalized score, storm-class weights); groups = kind and size class (5-9 / 10-19 /
20-49 / >= 50), overlapping; thresholds on 40 log-spaced grid points 0.1-10; f0 = the weighted 0.90 quantile of all calibration
scores snapped to the grid; each step patches the (group, grid cell) with the largest mass-weighted squared coverage error to the
grid value whose coverage in that cell is closest to 0.90, until that error is below 1e-4 or 500 steps. Test aggregates replay the
same patch sequence; a kind absent from calibration has only its size-class groups.

CC fidelity check: Gibbs, Cherian & Candes' non-randomized conditional calibration with CC's class {1, log n, log DE} on training
2-degree regions; seed 0, 300 random test aggregates per cell; exact threshold by bisection on the imputed score with augmented
quantile regression, against the plug-in threshold used in the tables.

  python rt_ph41.py size [smoke]   PH32 design (all storms, all-kinds calibration), both origins and periods, ten seeds
                                   -> results/v1/info_ceiling/rt_ph41.json and nfc_parts/PH41_acc_{origin}_{split}.npz (for PH42)
  python rt_ph41.py cc [smoke]     the CC fidelity check -> results/v1/info_ceiling/rt_ph41_cc.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph32 as Q2  # noqa: E402
from sklearn.linear_model import QuantileRegressor  # noqa: E402

P3, E = Q2.P3, Q2.E
STAGE = _ARGS[0] if _ARGS else ""
SMOKE = "smoke" in _ARGS[1:]
SEEDS = (0,) if SMOKE else tuple(range(10))
AL, NC = 0.10, Q2.NC
GRID = np.geomspace(0.1, 10.0, 40)
EPS, MAX_STEPS = 1e-4, 500
CELLS = (("hindcast", "PHX", "J4"),) if SMOKE else (("hindcast", "PHX", "J4"), ("hindcast", "PHX", "J11"), ("daily", "RTX", "J4"), ("daily", "RTX", "J11"))


def snap(v):
    return int(np.argmin(np.abs(np.log(GRID) - np.log(np.clip(v, GRID[0], GRID[-1])))))


def wquant(s, w, q):
    o = np.argsort(s); c = np.cumsum(w[o]); j = np.searchsorted(c, q * c[-1] - 1e-12)
    return float(s[o][min(j, len(s) - 1)])


def batch_mvp(S, Gm, w, q=1 - AL, eps=EPS, max_steps=MAX_STEPS):
    """BatchMVP on calibration scores S (n,), group membership Gm (n, G) bool, weights w. Returns (f0 index, patches, diag)."""
    W = w / w.sum(); i0 = snap(wquant(S, w, q)); fi = np.full(len(S), i0); patches = []; frozen = set(); last = np.nan
    gidx = [np.flatnonzero(Gm[:, g]) for g in range(Gm.shape[1])]
    for step in range(max_steps):
        cov = S <= GRID[fi]; best, arg = -1.0, None
        for g, ix in enumerate(gidx):
            if not len(ix):
                continue
            m = np.bincount(fi[ix], W[ix], minlength=len(GRID)); c = np.bincount(fi[ix], W[ix] * cov[ix], minlength=len(GRID))
            ok = m > 0; sc = np.zeros(len(GRID)); sc[ok] = m[ok] * (c[ok] / m[ok] - q) ** 2
            for i in np.flatnonzero(ok):
                if (g, int(i)) in frozen:
                    sc[i] = 0.0
            i = int(np.argmax(sc))
            if sc[i] > best:
                best, arg = float(sc[i]), (g, i)
        last = best
        if arg is None or best < eps:
            break
        g, i = arg; B = gidx[g][fi[gidx[g]] == i]; sB, wB = S[B], W[B]
        covv = np.array([(wB * (sB <= v)).sum() for v in GRID]) / wB.sum(); err = np.abs(covv - q)
        v = int(np.flatnonzero(err <= err.min() + 1e-12)[-1])           # ties: the larger (more conservative) grid value
        if v == i:
            frozen.add((g, i)); continue
        patches.append((g, i, v)); fi[B] = v
    return i0, patches, dict(steps=len(patches), frozen=len(frozen), final_max=last)


def apply_mvp(Gt, i0, patches):
    fi = np.full(Gt.shape[0], i0)
    for g, i, v in patches:
        fi[Gt[:, g] & (fi == i)] = v
    return GRID[fi]


def groups_of(kidx, c, nk):
    """Membership matrix: one column per calibration kind, then one per size class; kidx < 0 = kind not in calibration."""
    G = np.zeros((len(c), nk + NC), bool)
    ok = kidx >= 0; G[np.flatnonzero(ok), kidx[ok]] = True; G[np.arange(len(c)), nk + c] = True
    return G


def mvp_intervals(Pt, Ptr, sd, kinds, cap=None, ne_cal=None):
    """MVP intervals for every test kind of Pt; calibration on Ptr's kinds (optionally only aggregates with n < cap)."""
    S, C, K, ST, W, N = Q2.pool(Ptr, "CONF1", sd, kinds)
    keep = np.ones(len(S), bool) if cap is None else (N < cap)
    i0, patches, diag = batch_mvp(S[keep], groups_of(K[keep], C[keep], len(kinds)), W[keep])
    out = {}
    for k, d in Pt.k.items():
        if not len(d["y"]):
            continue
        ki = np.full(len(d["n"]), kinds.index(k) if k in kinds else -1)
        f = apply_mvp(groups_of(ki, Q2.cls_of(d["n"]), len(kinds)), i0, patches)
        out[k] = E.interval(d, "CONF1", sd, AL, f)
    return out, diag


def accumulate_mvp(Pt, Ptr, kinds, seeds=SEEDS, cap=None):
    a = {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()}; diags = []
    for sd in seeds:
        iv, dg = mvp_intervals(Pt, Ptr, sd, kinds, cap); diags.append(dg)
        for k, (l_, h_) in iv.items():
            y = Pt.k[k]["y"]; a[k][0] += ((l_ <= y) & (y <= h_)) / len(seeds); a[k][1] += E.winkler(l_, h_, y, AL) / len(seeds)
    return a, diags


def jsonable(o):
    return o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))


def stage_size():
    out = {"design": "notes/SCC_20261220_ZH.md PH41 (registered 2026-12-21 17:31, amendment 17:43, before running)", "grid": GRID.tolist()}
    for origin, fn, sp in CELLS:
        t0 = time.time(); Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS)
        ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Z[f"test|{k}|chain"] for k in Pt.k}
        CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2); kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
        acc = P3.accumulate(Pt, Ptr, ("CONF1", "C3"), AL, f"ph41{origin}{sp}", seeds=SEEDS)
        acc.update(Q2.accumulate_new(Pt, Ptr, ("SZA", "SZC", "MVK"), kinds, seeds=SEEDS))
        acc["MVP"], diags = accumulate_mvp(Pt, Ptr, kinds)
        if SMOKE:
            fin = all(np.isfinite(a[k][0]).all() for a in acc.values() for k in a)
            print(f"smoke {origin} {sp}: methods {sorted(acc)} | finite {fin} | MVP steps {[d['steps'] for d in diags]} "
                  f"| {time.time() - t0:.0f}s", flush=True)
            continue
        r = Q2.readings(Pt, acc, CL, ids)
        out.setdefault(origin, {})[sp] = dict(readings={m: r[m] for m in ("C3", "CONF1", "SZA", "SZC", "MVK", "MVP")},
                                              mvp_diag=diags, n_per_class=r["_n_per_class"], clusters_per_class=r["_clusters_per_class"])
        np.savez_compressed(E.PARTS / f"PH41_acc_{origin}_{sp}.npz",
                            **{f"{m}|{k}|{j}": a[k][j] for m, a in acc.items() for k in a for j in (0, 1)})
        print(f"{origin} {sp} done {time.time() - t0:.0f}s", flush=True)
    if not SMOKE:
        p = E.RES / "rt_ph41.json"; p.write_text(json.dumps(out, default=jsonable)); print("->", p.name, flush=True)


def qr_fit(X, s):
    return QuantileRegressor(quantile=1 - AL, alpha=0.0, fit_intercept=False, solver="highs").fit(X, s).coef_


def exact_cc(Xc, s2, x, hi):
    """Largest s in [0, hi] with s <= x . beta(s), beta(s) the augmented quantile regression (bisection; the set is an interval)."""
    def inside(s):
        b = qr_fit(np.vstack([Xc, x]), np.r_[s2, s]); return s <= float(x @ b) + 1e-12
    lo_, hi_ = 0.0, hi
    if inside(hi_):
        return hi_
    for _ in range(25):                                            # precision hi / 2**25
        mid = 0.5 * (lo_ + hi_)
        if inside(mid):
            lo_ = mid
        else:
            hi_ = mid
    return lo_


def stage_cc():
    out = {"design": "notes/SCC_20261220_ZH.md PH41 CC fidelity check (registered 2026-12-21 17:31, amendment 17:43, before running)"}
    nsamp = 20 if SMOKE else 300
    for ci, (origin, fn, sp) in enumerate(CELLS):
        t0 = time.time(); Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt, Ptr = E.P(Z, "test", (0,)), E.P(Z, "train", (0,))
        c2 = Ptr.k["cell2"]; s2 = E.score(c2, "CONF1", 0, AL); Xc = P3._feat(c2, 0, "CC"); beta = qr_fit(Xc, s2)
        pool = [(k, i) for k, d in Pt.k.items() for i in range(len(d["y"]))]
        pick = np.random.default_rng([E.SEED, 41, ci]).choice(len(pool), nsamp, replace=False)
        rel, cov_p, cov_e = [], [], []
        for j in pick:
            k, i = pool[j]; d = Pt.k[k]; x = P3._feat(d, 0, "CC")[i]
            fp = float(np.clip(x @ beta, 0.1, 10.0)); fe = float(np.clip(exact_cc(Xc, s2, x, max(10.0, 2 * float(s2.max()))), 0.1, 10.0))
            rel.append(abs(fe - fp) / fp)
            for f, lst in ((fp, cov_p), (fe, cov_e)):
                lo_, hi_ = E.interval(d, "CONF1", 0, AL, np.full(len(d["y"]), f)); lst.append(float((lo_[i] <= d["y"][i]) & (d["y"][i] <= hi_[i])))
        r = dict(n=int(nsamp), rel_diff_median=float(np.median(rel)), rel_diff_max=float(np.max(rel)), cov_plugin=float(np.mean(cov_p)),
                 cov_exact=float(np.mean(cov_e)), cov_diff_points=float(100 * (np.mean(cov_e) - np.mean(cov_p))), seconds=round(time.time() - t0))
        if SMOKE:
            print(f"smoke {origin} {sp}: {nsamp} samples ran in {r['seconds']}s (no readings)", flush=True)
            continue
        out.setdefault(origin, {})[sp] = r; print(f"{origin} {sp} done {r['seconds']}s", flush=True)
    if not SMOKE:
        allok = all(abs(out[o][s]["cov_diff_points"]) <= 1.0 for o in out if o != "design" for s in out[o])
        out["registered_rule"] = dict(all_cells_within_1_point=bool(allok),
                                      consequence="keep the plug-in CC, state the check" if allok else "recompute CC with the exact version")
        p = E.RES / "rt_ph41_cc.json"; p.write_text(json.dumps(out, default=jsonable)); print("->", p.name, flush=True)


if __name__ == "__main__":
    if STAGE == "size":
        stage_size()
    elif STAGE == "cc":
        stage_cc()
    elif STAGE == "":
        raise SystemExit(__doc__)
