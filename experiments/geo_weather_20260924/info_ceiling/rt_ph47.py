"""PH47 families F1-F3 (notes/SCC_20261220_ZH.md, written 2026-12-21 20:28 before running; post hoc, changes no
registered verdict). BCa intervals for the PH42 equivalence families, on the PH41 accumulations that rt_ph42.py reads.
Both bootstraps are extended from 2,000 to 10,000 draws with their own generators, so the first 2,000 draws are PH42's.
Checks (stop on failure): the statistic functions below equal rt_ph42.te / rt_ph42.classes on every draw; the point
estimates equal rt_ph42.json (1e-12); the intervals from the first 2,000 draws equal rt_ph42.json exactly.
BCa: bias correction from the share of draws below the estimate, acceleration from the leave-one-cluster-out jackknife of
the contrast. Stricter rule: equivalent only if the percentile, BCa and multiplier intervals (10,000 draws) all lie inside
the margin; a difference only if all three exclude zero; otherwise neither. Descriptive: F2's per-class signed coverage
differences (95% percentile intervals) and, for F3, the share of multiplier draws exactly at zero.
  python rt_ph47.py smoke    60 draws, shapes only (no readings)
  python rt_ph47.py run      -> results/v1/info_ceiling/rt_ph47_F13.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.stats import norm

_ARGS = sys.argv[1:]
if len(_ARGS) != 1 or _ARGS[0] not in ("smoke", "run"):
    raise SystemExit(__doc__)
SMOKE = _ARGS[0] == "smoke"
sys.argv = sys.argv[:1]
import rt_ph42 as F  # noqa: E402  (imports rt_ph41 -> rt_ph3 in full mode; B is set below)

M1, Q2, P3, E = F.M1, F.Q2, F.P3, F.E
NC = Q2.NC
BIG, B0 = (60, 60) if SMOKE else (10000, 2000)
TOL0 = 1e-9


def te_full(Pt, a, CL):
    """rt_ph42.te plus the leave-one-cluster-out values."""
    tk = [k for k in Pt.k if k != "cell2" and len(Pt.k[k]["y"])]; reps, pts, jk = [], [], []
    for k in tk:
        s = np.bincount(CL.ix[k], a[k][0], minlength=len(CL.U)); c = np.bincount(CL.ix[k], minlength=len(CL.U)).astype(float)
        den = CL.W @ c
        reps.append(np.abs((CL.W @ s) / np.where(den > 0, den, np.nan) - 0.90)); pts.append(abs(float(s.sum() / max(c.sum(), 1)) - 0.90))
        cl = c.sum() - c; jk.append(np.abs((s.sum() - s) / np.where(cl > 0, cl, np.nan) - 0.90))
    return np.nanmean(np.stack(reps), 0), float(np.mean(pts)), np.nanmean(np.stack(jk), 0)


def classes_full(Pt, a, CL):
    """rt_ph42.classes plus per-class replicates and the leave-one-cluster-out values."""
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; bs, ps, jk = [], [], []
    for j in range(NC):
        S = np.zeros(len(CL.U)); Cn = np.zeros(len(CL.U))
        for k in kinds:
            m = Q2.cls_of(Pt.k[k]["n"]) == j
            if m.any():
                S += np.bincount(CL.ix[k][m], a[k][0][m], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][m], minlength=len(CL.U))
        den = CL.W @ Cn; bs.append((CL.W @ S) / np.where(den > 0, den, np.nan)); ps.append(S.sum() / max(Cn.sum(), 1))
        cl = Cn.sum() - Cn; jk.append((S.sum() - S) / np.where(cl > 0, cl, np.nan))
    bs, ps, jk = np.stack(bs), np.array(ps), np.stack(jk)
    return dict(size=(np.nanmean(np.abs(bs - 0.90), 0), float(np.mean(np.abs(ps - 0.90))), np.nanmean(np.abs(jk - 0.90), 0)),
                ge50=(bs[NC - 1], float(ps[NC - 1]), jk[NC - 1]), per_class=(bs, ps))


def bca(b, pt, jk, K):
    lev = 0.10 / K; ok = np.isfinite(b); b = b[ok]; j = jk[np.isfinite(jk)]
    p0 = (np.sum(b < pt - 1e-12) + 0.5 * np.sum(np.abs(b - pt) < 1e-12)) / len(b)
    p0 = min(max(p0, 0.5 / len(b)), 1 - 0.5 / len(b)); z0 = float(norm.ppf(p0))
    d = j.mean() - j; ss = float(np.sum(d ** 2)); acc = float(np.sum(d ** 3) / (6 * ss ** 1.5)) if ss > 0 else 0.0
    zl, zh = norm.ppf(lev / 2), norm.ppf(1 - lev / 2)
    a1 = float(norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl)))); a2 = float(norm.cdf(z0 + (z0 + zh) / (1 - acc * (z0 + zh))))
    return dict(ci=[float(np.quantile(b, a1)), float(np.quantile(b, a2))], z0=z0, a=acc, levels=[a1, a2], ci_level=1 - lev,
                inside=None, tail_draws=[float(a1 * len(b)), float((1 - a2) * len(b))], jackknife_clusters=int(len(j)))


def excl0(ci):
    return ci[1] < -TOL0 or ci[0] > TOL0


def rule(cis, delta):
    if all(-delta < c[0] and c[1] < delta for c in cis):
        return "equivalent"
    if all(excl0(c) for c in cis):
        return "difference"
    return "neither"


def contrast(stp, stw, key, m, fam, ref):
    d = F.FAM[fam]["delta"]; K = F.FAM[fam]["K"]
    bp = stp["C3"][key][0] - stp[m][key][0]; bw = stw["C3"][key][0] - stw[m][key][0]
    pt = stp["C3"][key][1] - stp[m][key][1]; jk = stp["C3"][key][2] - stp[m][key][2]
    p0, w0 = F.tost(bp[:B0], pt, d, K), F.tost(bw[:B0], pt, d, K)
    if ref is not None:
        assert abs(pt - ref["diff"]) < 1e-12, (fam, key, m, pt, ref["diff"])
        assert p0["ci"] == ref["percentile"]["ci"] and w0["ci"] == ref["wild"]["ci"], (fam, key, m, p0["ci"], ref["percentile"]["ci"])
    p1, w1 = F.tost(bp, pt, d, K), F.tost(bw, pt, d, K); bc = bca(bp, pt, jk, K)
    bc["inside"] = bool(-d < bc["ci"][0] and bc["ci"][1] < d)
    out = dict(diff=float(pt), B2000=dict(percentile=p0, wild=w0, outcome=rule([p0["ci"], w0["ci"]], d)),
               B10000=dict(percentile=p1, wild=w1, bca=bc, outcome_original_rule=rule([p1["ci"], w1["ci"]], d),
                           outcome_strict=rule([p1["ci"], bc["ci"], w1["ci"]], d)))
    out["changed"] = out["B10000"]["outcome_strict"] != out["B2000"]["outcome"]
    if fam == "F3":
        out["wild_share_at_zero"] = float(np.mean(np.abs(bw[np.isfinite(bw)]) < 1e-12))
        out["wild_share_at_zero_B2000"] = float(np.mean(np.abs(bw[:B0][np.isfinite(bw[:B0])]) < 1e-12))
        out["wild_upper_at_zero"] = dict(B2000=bool(abs(w0["ci"][1]) < TOL0), B10000=bool(abs(w1["ci"][1]) < TOL0))
    return out


def main():
    t0 = time.time()
    ref = None if SMOKE else json.loads((E.RES / "rt_ph42.json").read_text())
    out = dict(design="notes/SCC_20261220_ZH.md PH47 (written 2026-12-21 20:28 before running; post hoc)", B=BIG, F1={}, F2={}, F3={},
               per_class_F2={}, checks={})
    for origin, fn, sp in F.CELLS:
        Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt = E.P(Z, "test", (0,))
        A = np.load(E.PARTS / f"PH41_acc_{origin}_{sp}.npz"); acc = {}
        for key in A.files:
            m, k, j = key.split("|"); acc.setdefault(m, {}).setdefault(k, [None, None])[int(j)] = A[key]
        ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Z[f"test|{k}|chain"] for k in Pt.k}
        P3.B = BIG
        CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2); CLw = F.Wild(CL, 1 if origin == "hindcast" else 2)
        assert CL.W.shape[0] == BIG and CLw.W.shape[0] == BIG
        cell = f"{origin}|{sp}"
        tp = {m: dict(te=te_full(Pt, acc[m], CL)) for m in ("C3", "CONF1")}; tw = {m: dict(te=te_full(Pt, acc[m], CLw)) for m in ("C3", "CONF1")}
        for m in ("C3", "CONF1"):                                   # check three: identical to rt_ph42.te on every draw
            for st, C_ in ((tp, CL), (tw, CLw)):
                r = F.te(Pt, acc[m], C_); assert np.array_equal(r[0], st[m]["te"][0], equal_nan=True) and r[1] == st[m]["te"][1], (cell, m)
        cp = {m: classes_full(Pt, acc[m], CL) for m in ("C3", "SZA", "SZC", "MVP")}; cw = {m: classes_full(Pt, acc[m], CLw) for m in ("C3", "SZA", "SZC", "MVP")}
        for m in cp:
            for st, C_ in ((cp, CL), (cw, CLw)):
                r = F.classes(Pt, acc[m], C_)
                for key in ("size", "ge50"):
                    assert np.array_equal(r[key][0], st[m][key][0], equal_nan=True) and r[key][1] == st[m][key][1], (cell, m, key)
        if SMOKE:
            print(f"  smoke {cell}: clusters {len(CL.U)} | draws {BIG} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        out["F1"][cell] = contrast(tp, tw, "te", "CONF1", "F1", ref["F1"][cell])
        for m in ("SZA", "SZC", "MVP"):
            out["F2"][f"{cell}|{m}"] = contrast(cp, cw, "size", m, "F2", ref["F2"][f"{cell}|{m}"])
            if origin == "hindcast":
                out["F3"][f"{cell}|{m}"] = contrast(cp, cw, "ge50", m, "F3", ref["F3"][f"{cell}|{m}"])
            b3, p3 = cp["C3"]["per_class"]; bm, pm = cp[m]["per_class"]
            out["per_class_F2"][f"{cell}|{m}"] = [dict(cls=j, diff=float(p3[j] - pm[j]), ci95=[float(np.nanquantile(b3[j] - bm[j], .025)), float(np.nanquantile(b3[j] - bm[j], .975))]) for j in range(NC)]
        out["checks"][cell] = dict(statistics_equal_rt_ph42_on_every_draw=True, first_2000_draws_reproduce_rt_ph42=True, clusters=int(len(CL.U)))
        print(f"  {cell} done {time.time() - t0:.0f}s | checks passed", flush=True)
        del CL, CLw
    if SMOKE:
        return
    out["changed"] = [f"{fam}|{k}" for fam in ("F1", "F2", "F3") for k, v in out[fam].items() if v["changed"]]
    p = E.RES / "rt_ph47_F13.json"; p.write_text(json.dumps(out, default=M1.jsonable)); print("->", p.name, "| changed:", out["changed"], flush=True)


if __name__ == "__main__":
    main()
