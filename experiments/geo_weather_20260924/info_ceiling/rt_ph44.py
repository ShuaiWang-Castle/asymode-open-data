"""PH44 readings (notes/SCC_20261220_ZH.md, registered 2026-12-21 18:30, before any build or reading): the truncation design of
PH41 (rt_ph41_trunc.py; calibration capped below T counties, seeds 0-2) evaluated on the three new aggregate kinds of PH43, with C3's
scenarios reordered by each cap's correlogram (nfc_parts/PHN44_{split}_T{T}.npz from scc_ext_ph44.py).
Methods, calibration exactly as the truncation design:
  C3    one factor on the capped training 2-degree regions (PH39C / PH38C training totals), cap-T scenarios
  SZC2  quantile regression of the CONF1 score on (1, log|A|) on the capped training 2-degree regions
  SZC, SZA, MVP   capped training aggregates of all old kinds, storm x size-class weights
Reproduction check first: the same code on the old kinds must reproduce rt_ph41_trunc_hindcast_{split}.json's size-conditional
errors of the five methods (difference < 1e-12), or the script stops before reading the new kinds.
Readings (new kinds pooled, classes 5-9 / 10-19 / 20-49 / >= 50; intervals at level 1 - 0.10/K by the storm percentile and the
Rademacher multiplier bootstraps, B = 2000; three-way rule of PH42 with zero tolerance 1e-9):
  G1 (primary)   Size(C3) - Size(SZC2), T = 20, 30, 50, two periods, K = 6; pass: all six show a difference below zero
  G2 (secondary) Size(C3) - Size(SZC), same six, K = 6, three-way outcome
  described      T = 10; >= 50 coverage of every method at every cap
  python rt_ph44.py J4|J11 [smoke]   -> results/v1/info_ceiling/rt_ph44_{split}.json
  python rt_ph44.py verdict          -> results/v1/info_ceiling/rt_ph44.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
STAGE = _ARGS[0] if _ARGS else ""
SMOKE = "smoke" in _ARGS[1:]
if STAGE in ("J4", "J11"):
    sys.argv = sys.argv[:1] + ["hindcast", STAGE] + (["smoke"] if SMOKE else [])
    import rt_ph41_trunc as T41  # noqa: E402  (imports rt_ph39 / rt_ph38, which parse origin and split)

    R9, R8, P3, Q2, E, M1 = T41.R9, T41.R8, T41.P3, T41.Q2, T41.E, T41.M1
sys.argv = sys.argv[:1]

AL, DELTA, K, TOL = 0.10, 0.02, 6, 1e-9
CAPS = (20,) if SMOKE else (10, 20, 30, 50)
SEEDS = (0,) if SMOKE else (0, 1, 2)
TESTED = (20, 30, 50)
NEWK = ("ba", "cwa", "division")
METH = ("C3", "SZC2", "SZC", "SZA", "MVP")


def calibrate(Ptr, Pc_tr, T, sd, kinds):
    """The truncation design's calibration of the five methods at cap T (rt_ph39.run_methods_cap and rt_ph41_trunc.mvp_cap)."""
    c2 = Ptr.k["cell2"]; keep_c2 = c2["n"] < T
    s2 = E.score(c2, "CONF1", sd, AL); ln2 = np.log(c2["n"].astype(float))
    b2 = P3._qr(np.c_[np.ones(len(s2)), ln2][keep_c2], s2[keep_c2], 1 - AL)
    S, Kk, ST, N = R8.pool_all(Ptr, "CONF1", sd, kinds); c = R9.cls(N); W = R8.storm_class_w(ST, c); keep = N < T
    fz = R8.mondrian(S, c, W, keep, 50)
    bz = Q2.qr(np.c_[np.ones(len(S)), np.log(N)][keep], S[keep], W[keep])
    i0, patches, diag = M1.batch_mvp(S[keep], M1.groups_of(Kk[keep], c[keep], len(kinds)), W[keep])
    cc2 = Pc_tr.k["cell2"]; keep3 = cc2["n"] < T
    f3 = Q2.wq(E.score(cc2, "C3A0", sd, AL)[keep3], np.ones(int(keep3.sum())))
    return dict(b2=b2, fz=fz, bz=bz, mvp=(i0, patches), f3=f3, diag=diag)


def intervals(cal, Pt_eval, Pc_eval, kte, sd, kinds):
    out = {m: {} for m in METH}
    for k in kte:
        d = Pt_eval.k[k]; ln = np.log(d["n"].astype(float)); X1 = np.c_[np.ones(len(ln)), ln]
        out["SZC2"][k] = E.interval(d, "CONF1", sd, AL, np.clip(X1 @ cal["b2"], 0.1, 10.0))
        out["SZA"][k] = E.interval(d, "CONF1", sd, AL, cal["fz"][R9.cls(d["n"])])
        out["SZC"][k] = E.interval(d, "CONF1", sd, AL, np.clip(X1 @ cal["bz"], 0.1, 10.0))
        ki = np.full(len(d["n"]), kinds.index(k) if k in kinds else -1)
        out["MVP"][k] = E.interval(d, "CONF1", sd, AL, M1.apply_mvp(M1.groups_of(ki, R9.cls(d["n"]), len(kinds)), *cal["mvp"]))
        out["C3"][k] = E.interval(Pc_eval.k[k], "C3A0", sd, AL, cal["f3"])
    return out


def add(acc, iv, Pt_eval):
    for m, per in iv.items():
        a = acc.setdefault(m, {k: [np.zeros(len(Pt_eval.k[k]["y"])), np.zeros(len(Pt_eval.k[k]["y"]))] for k in per})
        for k, (l_, h_) in per.items():
            y = Pt_eval.k[k]["y"]; a[k][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); a[k][1] += E.winkler(l_, h_, y, AL) / len(SEEDS)


def outcome(a_, b_):
    inside = a_["inside"] and b_["inside"]
    below = a_["ci"][1] < -TOL and b_["ci"][1] < -TOL; above = a_["ci"][0] > TOL and b_["ci"][0] > TOL
    return "equivalent" if inside else ("difference, C3 lower" if below else ("difference, C3 higher" if above else "neither"))


def run_split(sp):
    t0 = time.time()
    Zs = np.load(E.PARTS / f"PHX_{sp}.npz"); Pt_old, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"])); kte_old = [k for k in Pt_old.k if len(Pt_old.k[k]["y"])]
    ref = None if SMOKE else json.loads((E.RES / f"rt_ph41_trunc_hindcast_{sp}.json").read_text())["truncation"]
    CLo = P3.Clusters({k: d["storm"] for k, d in Pt_old.k.items()}, 1)
    res = dict(design="notes/SCC_20261220_ZH.md PH44 (registered 2026-12-21 18:30, before any build or reading)", split=sp,
               seeds=list(SEEDS), caps={}, reproduces_PH41_trunc={})
    for T in CAPS:
        stem = f"PH38C_hindcast_{sp}" if T == 50 else f"PH39C_hindcast_{sp}_T{T}"
        Zc = np.load(E.PARTS / f"{stem}.npz"); Pc_old, Pc_tr = E.P(Zc, "test", SEEDS), E.P(Zc, "train", SEEDS)
        if SMOKE:
            Pn = Pc_old; kte_new = ["cell2"]                      # smoke: shapes only, on the old 2-degree regions
        else:
            Zn = np.load(E.PARTS / f"PHN44_{sp}_T{T}.npz"); Pn = E.P(Zn, "test", SEEDS); kte_new = [k for k in NEWK if len(Pn.k[k]["y"])]
            assert sorted(kte_new) == sorted(NEWK)
        acc_old, acc_new, diags = {}, {}, []
        for sd in SEEDS:
            cal = calibrate(Ptr, Pc_tr, T, sd, kinds); diags.append(dict(seed=sd, **cal["diag"]))
            add(acc_old, intervals(cal, Pt_old, Pc_old, kte_old, sd, kinds), Pt_old)
            if not SMOKE:
                add(acc_new, intervals(cal, Pn, Pn, kte_new, sd, kinds), Pn)
        st_old = {m: R8.class_boot(Pt_old, acc_old[m], CLo, 50, kte_old) for m in METH}
        if SMOKE:
            fin = all(np.isfinite(a[k][0]).all() for a in acc_old.values() for k in a)
            print(f"  smoke {sp} T={T}: methods {sorted(acc_old)} | finite {fin} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        same = {m: abs(st_old[m]["size"][1] - ref[str(T)]["readings"][m]["size"][0]) < 1e-12 for m in METH}
        res["reproduces_PH41_trunc"][str(T)] = same
        if not all(same.values()):
            raise SystemExit(f"old kinds do not reproduce rt_ph41_trunc at T={T}: {same}; stopping as registered")
        CLn = P3.Clusters({k: Pn.k[k]["storm"] for k in kte_new}, 44); CLw = T41.Wild(CLn, 44)
        stb = {m: R8.class_boot(Pn, acc_new[m], CLn, 50, kte_new) for m in METH}
        stw = {m: R8.class_boot(Pn, acc_new[m], CLw, 50, kte_new) for m in ("C3", "SZC2", "SZC")}
        cmp_ = {}
        for m in ("SZC2", "SZC"):
            b_p = stb["C3"]["size"][0] - stb[m]["size"][0]; b_w = stw["C3"]["size"][0] - stw[m]["size"][0]
            pt = stb["C3"]["size"][1] - stb[m]["size"][1]
            a_, w_ = T41.tost(b_p, pt, DELTA, K), T41.tost(b_w, pt, DELTA, K)
            cmp_[m] = dict(diff=float(pt), percentile=a_, wild=w_, outcome=outcome(a_, w_))
        n_cls = [int(sum(int((R9.cls(Pn.k[k]["n"]) == j).sum()) for k in kte_new)) for j in range(4)]
        res["caps"][str(T)] = dict(
            source=stem, n_new_per_class=n_cls, comparisons=cmp_,
            size={m: [float(stb[m]["size"][1]), float(np.nanquantile(stb[m]["size"][0], .025)), float(np.nanquantile(stb[m]["size"][0], .975))] for m in METH},
            ge50_cov={m: [float(stb[m]["cov"][1]), float(np.nanquantile(stb[m]["cov"][0], .025)), float(np.nanquantile(stb[m]["cov"][0], .975))] for m in METH},
            mvp_diag=diags)
        print(f"  {sp} T={T} done {time.time() - t0:.0f}s | old kinds reproduce rt_ph41_trunc: {all(same.values())}", flush=True)
    if not SMOKE:
        (E.RES / f"rt_ph44_{sp}.json").write_text(json.dumps(res, default=M1.jsonable)); print(f"{sp} -> rt_ph44_{sp}.json", flush=True)


def verdict():
    from pathlib import Path
    res_dir = Path(__file__).resolve().parents[1] / "results" / "v1" / "info_ceiling"
    R = {sp: json.loads((res_dir / f"rt_ph44_{sp}.json").read_text()) for sp in ("J4", "J11")}
    cells = {f"{sp}|T{T}": R[sp]["caps"][str(T)]["comparisons"] for sp in ("J4", "J11") for T in TESTED}
    g1 = {c: v["SZC2"]["outcome"] for c, v in cells.items()}; g2 = {c: v["SZC"]["outcome"] for c, v in cells.items()}
    n1 = sum(o == "difference, C3 lower" for o in g1.values()); n2 = sum(o == "difference, C3 lower" for o in g2.values())
    out = dict(design=R["J4"]["design"], G1=dict(outcomes=g1, n_shown=n1, passed=bool(n1 == 6),
                                                 reading="pass" if n1 == 6 else ("partial" if n1 >= 4 else "not confirmed")),
               G2=dict(outcomes=g2, n_shown=n2, all_six=bool(n2 == 6)))
    (res_dir / "rt_ph44.json").write_text(json.dumps(out)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if STAGE in ("J4", "J11"):
        run_split(STAGE)
    elif STAGE == "verdict":
        verdict()
    else:
        raise SystemExit(__doc__)
