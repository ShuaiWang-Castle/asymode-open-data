"""PH43 readings (notes/SCC_20261220_ZH.md, registered 2026-12-21 17:31 before any build or reading): registered confirmation on
three new aggregate kinds (cwa, division, ba; nfc_parts/PHN_{split}.npz from scc_ext_ph43.py) at the hindcast origin, ten seeds.

Calibration unchanged: CONF1 and C3 prospective on training 2-degree regions (PHX train); SZA, SZC and MVP on training aggregates
of the old kinds (all sizes). New-kind coverage pools the three new kinds; old-kind coverage pools the ten old kinds (PHX test).
  H1  CONF1 coverage on new-kind aggregates of >= 50 counties <= 0.86            (both periods)
  H2  C3 coverage on the same aggregates in [0.85, 0.96]                          (both periods)
  H3  for CONF1 and C3, every size class with >= 30 new-kind aggregates: new-kind coverage equivalent to old-kind coverage of the
      same class within +-4 points (TOST; storm bootstrap B = 2000 paired by storm; Bonferroni over classes x methods)
  H4  SZC coverage on new-kind aggregates of >= 50 counties in [0.85, 0.96]       (both periods)
  testability: fewer than 40 new-kind aggregates of >= 50 counties in a period -> H1, H2, H4 not testable there (not a pass)
Descriptive: coverage per new kind, size class and method; Winkler score relative to C3.
  python rt_ph43.py [smoke]   -> results/v1/info_ceiling/rt_ph43.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph41 as M1  # noqa: E402

Q2, P3, E = M1.Q2, M1.P3, M1.E
SMOKE = bool(_ARGS) and _ARGS[0] == "smoke"
SEEDS = (0,) if SMOKE else tuple(range(10))
AL, NC = 0.10, Q2.NC
METH = ("IND", "CONF1", "C3", "SZA", "SZC", "MVP")
NEWK = ("cwa", "division", "ba")
H1_MAX, H2_WIN, H4_WIN, H3_DELTA, MIN_GE50, MIN_CLASS = 0.86, (0.85, 0.96), (0.85, 0.96), 0.04, 40, 30


def accumulate(Pt, Ptr, kinds_old):
    acc = {}
    for m in METH:
        a = {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()}
        for sd in SEEDS:
            if m in ("IND", "CONF1", "C3"):
                iv = E.prospective(Pt, Ptr, m, sd, AL)[0]
            elif m in ("SZA", "SZC"):
                iv = Q2.new_intervals(Pt, Ptr, m, sd, kinds_old)
            else:
                iv = M1.mvp_intervals(Pt, Ptr, sd, kinds_old)[0]
            for k, (l_, h_) in iv.items():
                y = Pt.k[k]["y"]; a[k][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); a[k][1] += E.winkler(l_, h_, y, AL) / len(SEEDS)
        acc[m] = a
    return acc


def class_stats(P_, a, CL, tag):
    """Per size class: point coverage (mean over aggregates) and its bootstrap replicates, pooling the kinds of P_."""
    S = np.zeros((NC, len(CL.U))); Cn = np.zeros((NC, len(CL.U)))
    for k, d in P_.k.items():
        if not len(d["y"]):
            continue
        c = Q2.cls_of(d["n"]); ix = CL.ix[f"{tag}{k}"]
        for j in range(NC):
            m = c == j
            if m.any():
                S[j] += np.bincount(ix[m], a[k][0][m], minlength=len(CL.U)); Cn[j] += np.bincount(ix[m], minlength=len(CL.U))
    pt = S.sum(1) / np.maximum(Cn.sum(1), 1); den = CL.W @ Cn.T
    bt = (CL.W @ S.T) / np.where(den > 0, den, np.nan)
    return pt, bt, Cn.sum(1).astype(int)


def main():
    t0 = time.time(); out = {"design": "notes/SCC_20261220_ZH.md PH43 (registered 2026-12-21 17:31 before any build or reading)",
                             "thresholds": dict(H1_max=H1_MAX, H2=H2_WIN, H4=H4_WIN, H3_delta=H3_DELTA, min_ge50=MIN_GE50, min_class=MIN_CLASS)}
    for sp in (("J4",) if SMOKE else ("J4", "J11")):
        Zx = np.load(E.PARTS / f"PHX_{sp}.npz"); Zn = np.load(E.PARTS / f"PHN_{sp}.npz")
        Pt_old, Ptr = E.P(Zx, "test", SEEDS), E.P(Zx, "train", SEEDS); Pt_all = E.P(Zn, "test", SEEDS)
        Pt_new = E.P(Zn, "test", SEEDS); Pt_new.k = {k: v for k, v in Pt_all.k.items() if k in NEWK}
        for k in ("n", "storm"):
            assert np.array_equal(Pt_all.k["cell2"][k], Pt_old.k["cell2"][k])
        kinds_old = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
        acc_new = accumulate(Pt_new, Ptr, kinds_old)
        if SMOKE:
            fin = all(np.isfinite(a[k][j]).all() for a in acc_new.values() for k in a for j in (0, 1))
            print(f"smoke {sp}: methods {sorted(acc_new)} | new kinds {sorted(Pt_new.k)} | finite {fin} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        acc_old = {m: v for m, v in P3.accumulate(Pt_old, Ptr, ("CONF1", "C3"), AL, f"ph43{sp}", seeds=SEEDS).items()}
        ids = {**{f"o:{k}": d["storm"] for k, d in Pt_old.k.items()}, **{f"n:{k}": d["storm"] for k, d in Pt_new.k.items()}}
        CL = P3.Clusters(ids, 43)
        res = dict(n_new_per_class=None, H={}, descriptive={})
        st = {}
        for m in METH:
            st[("new", m)] = class_stats(Pt_new, acc_new[m], CL, "n:")
        for m in ("CONF1", "C3"):
            st[("old", m)] = class_stats(Pt_old, acc_old[m], CL, "o:")
        n_new = st[("new", "CONF1")][2]; res["n_new_per_class"] = n_new.tolist(); res["n_old_per_class"] = st[("old", "CONF1")][2].tolist()
        testable = int(n_new[NC - 1]) >= MIN_GE50
        def cov_ge50(m):
            pt, bt, _ = st[("new", m)]; return float(pt[NC - 1]), [float(np.nanquantile(bt[:, NC - 1], .025)), float(np.nanquantile(bt[:, NC - 1], .975))]
        h1, h2, h4 = cov_ge50("CONF1"), cov_ge50("C3"), cov_ge50("SZC")
        res["H"]["H1"] = dict(cov=h1[0], ci95=h1[1], passed=bool(testable and h1[0] <= H1_MAX), testable=testable)
        res["H"]["H2"] = dict(cov=h2[0], ci95=h2[1], passed=bool(testable and H2_WIN[0] <= h2[0] <= H2_WIN[1]), testable=testable)
        res["H"]["H4"] = dict(cov=h4[0], ci95=h4[1], passed=bool(testable and H4_WIN[0] <= h4[0] <= H4_WIN[1]), testable=testable)
        cls_ok = [j for j in range(NC) if n_new[j] >= MIN_CLASS]; K = 2 * len(cls_ok); lev = 0.10 / max(K, 1); h3 = {}
        for m in ("CONF1", "C3"):
            for j in cls_ok:
                d_b = st[("new", m)][1][:, j] - st[("old", m)][1][:, j]; d_p = float(st[("new", m)][0][j] - st[("old", m)][0][j])
                lo_, hi_ = float(np.nanquantile(d_b, lev / 2)), float(np.nanquantile(d_b, 1 - lev / 2))
                h3[f"{m}|class{j}"] = dict(diff=d_p, ci=[lo_, hi_], ci_level=1 - lev, equivalent=bool(-H3_DELTA < lo_ and hi_ < H3_DELTA))
        res["H"]["H3"] = dict(comparisons=h3, classes_tested=cls_ok, K=K, passed=bool(all(v["equivalent"] for v in h3.values())))
        for m in METH:
            pt = st[("new", m)][0]; per_kind = {}
            for k, d in Pt_new.k.items():
                c = Q2.cls_of(d["n"]); per_kind[k] = [[int((c == j).sum()), float(acc_new[m][k][0][c == j].mean()) if (c == j).any() else None] for j in range(NC)]
            wr = {k: float(acc_new[m][k][1].mean() / acc_new["C3"][k][1].mean() - 1) * 100 for k in Pt_new.k}
            res["descriptive"][m] = dict(class_cov_new=pt.tolist(), per_kind=per_kind, winkler_vs_C3_pct=wr)
        for m in ("CONF1", "C3"):
            res["descriptive"][m]["class_cov_old"] = st[("old", m)][0].tolist()
        out[sp] = res
        print(f"{sp} done {time.time() - t0:.0f}s", flush=True)
    if not SMOKE:
        out["verdicts"] = {h: dict(passed=bool(all(out[sp]["H"][h]["passed"] for sp in ("J4", "J11"))),
                                   per_period={sp: bool(out[sp]["H"][h]["passed"]) for sp in ("J4", "J11")}) for h in ("H1", "H2", "H3", "H4")}
        p = E.RES / "rt_ph43.json"; p.write_text(json.dumps(out, default=M1.jsonable)); print("->", p.name, flush=True)


if __name__ == "__main__":
    main()
