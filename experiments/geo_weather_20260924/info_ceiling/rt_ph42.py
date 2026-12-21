"""PH42 families F1-F3 (notes/SCC_20261220_ZH.md, registered 2026-12-21 17:31 before running; changes no verdict).
TOST equivalence with pre-specified margins; equivalent only if both the cluster percentile bootstrap (storms at the hindcast
origin, event chains at the daily origin; B = 2000, the clusters of PH32) and the Rademacher multiplier (wild cluster) bootstrap
give an interval of level 1 - 0.10 / K inside (-delta, delta). Uses the per-aggregate coverages and Winkler scores that
rt_ph41.py stored (PH32 design: all storms, ten seeds; C3 and CONF1 on training 2-degree regions; SZA, SZC, MVP on all kinds).
  F1  TE(C3) - TE(CONF1)                         4 cells              delta 2 points   K = 4
  F2  size error C3 - m, m in {SZA, SZC, MVP}    4 cells              delta 2 points   K = 12
  F3  >= 50 coverage C3 - m, same m             hindcast, 2 periods  delta 3 points   K = 6
(F4 is written by rt_ph41_trunc.py.)
  python rt_ph42.py   -> results/v1/info_ceiling/rt_ph42.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph41 as M1  # noqa: E402

Q2, P3, E = M1.Q2, M1.P3, M1.E
NC = Q2.NC
CELLS = (("hindcast", "PHX", "J4"), ("hindcast", "PHX", "J11"), ("daily", "RTX", "J4"), ("daily", "RTX", "J11"))
FAM = dict(F1=dict(delta=0.02, K=4), F2=dict(delta=0.02, K=12), F3=dict(delta=0.03, K=6))


class Wild:
    def __init__(self, CL, seed):
        self.ids, self.U, self.ix = CL.ids, CL.U, CL.ix
        rng = np.random.default_rng([E.SEED, 4242, seed, len(self.U)])
        self.W = 1.0 + rng.choice(np.array([-1.0, 1.0]), size=(P3.B, len(self.U)))

    def mean_boot(self, kind, v, mask=None):
        return P3.Clusters.mean_boot(self, kind, v, mask)


def te(Pt, a, CL):
    tk = [k for k in Pt.k if k != "cell2" and len(Pt.k[k]["y"])]
    cb = {k: CL.mean_boot(k, a[k][0]) for k in tk}
    return np.nanmean(np.stack([np.abs(cb[k][0] - 0.90) for k in tk]), 0), float(np.mean([abs(cb[k][1] - 0.90) for k in tk]))


def classes(Pt, a, CL):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; bs, ps = [], []
    for j in range(NC):
        S = np.zeros(len(CL.U)); Cn = np.zeros(len(CL.U))
        for k in kinds:
            m = Q2.cls_of(Pt.k[k]["n"]) == j
            if m.any():
                S += np.bincount(CL.ix[k][m], a[k][0][m], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][m], minlength=len(CL.U))
        den = CL.W @ Cn; bs.append((CL.W @ S) / np.where(den > 0, den, np.nan)); ps.append(S.sum() / max(Cn.sum(), 1))
    bs, ps = np.stack(bs), np.array(ps)
    return dict(size=(np.nanmean(np.abs(bs - 0.90), 0), float(np.mean(np.abs(ps - 0.90)))), ge50=(bs[NC - 1], float(ps[NC - 1])))


def tost(b, p, delta, K):
    lev = 0.10 / K; b = b[np.isfinite(b)]; lo_, hi_ = float(np.quantile(b, lev / 2)), float(np.quantile(b, 1 - lev / 2))
    return dict(ci=[lo_, hi_], ci_level=1 - lev, inside=bool(-delta < lo_ and hi_ < delta), finite_reps=int(len(b)))


def compare(stat_p, stat_w, key, m_ref, m, fam):
    bp = stat_p[m_ref][key][0] - stat_p[m][key][0]; bw = stat_w[m_ref][key][0] - stat_w[m][key][0]; pt = stat_p[m_ref][key][1] - stat_p[m][key][1]
    a_, b_ = tost(bp, pt, FAM[fam]["delta"], FAM[fam]["K"]), tost(bw, pt, FAM[fam]["delta"], FAM[fam]["K"])
    return dict(diff=float(pt), percentile=a_, wild=b_, equivalent=bool(a_["inside"] and b_["inside"]),
                p_diff_percentile=P3.ci(bp, pt) if hasattr(P3, "ci") else None)


def main():
    out = {"design": "notes/SCC_20261220_ZH.md PH42 (registered 2026-12-21 17:31 before running)", "families": FAM, "F1": {}, "F2": {}, "F3": {}, "checks": {}}
    ref41 = json.loads((E.RES / "rt_ph41.json").read_text())
    for origin, fn, sp in CELLS:
        Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt = E.P(Z, "test", (0,))
        A = np.load(E.PARTS / f"PH41_acc_{origin}_{sp}.npz"); acc = {}
        for key in A.files:
            m, k, j = key.split("|"); acc.setdefault(m, {}).setdefault(k, [None, None])[int(j)] = A[key]
        ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Z[f"test|{k}|chain"] for k in Pt.k}
        CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2); CLw = Wild(CL, 1 if origin == "hindcast" else 2)
        cell = f"{origin}|{sp}"
        tp = {m: dict(te=te(Pt, acc[m], CL)) for m in ("C3", "CONF1")}; tw = {m: dict(te=te(Pt, acc[m], CLw)) for m in ("C3", "CONF1")}
        out["F1"][cell] = compare(tp, tw, "te", "C3", "CONF1", "F1")
        cp = {m: classes(Pt, acc[m], CL) for m in ("C3", "SZA", "SZC", "MVP")}; cw = {m: classes(Pt, acc[m], CLw) for m in ("C3", "SZA", "SZC", "MVP")}
        for m in ("SZA", "SZC", "MVP"):
            out["F2"][f"{cell}|{m}"] = compare(cp, cw, "size", "C3", m, "F2")
            if origin == "hindcast":
                out["F3"][f"{cell}|{m}"] = compare(cp, cw, "ge50", "C3", m, "F3")
        r41 = ref41[origin][sp]["readings"]
        out["checks"][cell] = dict(size_point_matches_PH41={m: abs(cp[m]["size"][1] - r41[m]["size_TE"][0]) < 1e-12 for m in ("C3", "SZA", "SZC", "MVP")},
                                   te_point_matches_PH41={m: abs(tp[m]["te"][1] - r41[m]["TE"][0]) < 1e-12 for m in ("C3", "CONF1")})
        print(cell, "done | checks", out["checks"][cell], flush=True)
    p = E.RES / "rt_ph42.json"; p.write_text(json.dumps(out, default=M1.jsonable)); print("->", p.name, flush=True)


if __name__ == "__main__":
    main()
