"""PH47 family F4 (notes/SCC_20261220_ZH.md, written 2026-12-21 20:28 before running; post hoc, changes no registered
verdict). BCa intervals for PH42's F4: the truncation design of rt_ph41_trunc.py at the hindcast origin, unchanged (same
parts, seeds 0-2, capped calibration), as rerun in rt_ph46_f4.py, with both bootstraps drawn by the same generators
extended to 10,000 draws (the first 2,000 are PH42's). Checks (stop on failure): the size statistic below equals
rt_ph38.class_boot on every draw; point estimates equal rt_ph42_F4_{split}.json (1e-12); the 2,000-draw intervals equal
it exactly. BCa and the stricter rule as in rt_ph47.py (delta = 2 points, K = 16).
  python rt_ph47_f4.py J4|J11 smoke    seed 0, 60 draws: shapes only (no readings)
  python rt_ph47_f4.py J4|J11 run      -> results/v1/info_ceiling/rt_ph47_F4_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
if len(_ARGS) != 2 or _ARGS[0] not in ("J4", "J11") or _ARGS[1] not in ("smoke", "run"):
    raise SystemExit(__doc__)
SPX, SMOKEX = _ARGS[0], _ARGS[1] == "smoke"
sys.argv = sys.argv[:1] + ["hindcast", SPX] + (["smoke"] if SMOKEX else [])
import rt_ph41_trunc as T41  # noqa: E402  (parses origin, split and smoke through rt_ph39 / rt_ph38; installs the MVP hook)

sys.argv = sys.argv[:1] + ["smoke" if SMOKEX else "run"]
import rt_ph47 as G  # noqa: E402  (BCa, the stricter rule; its own import of rt_ph42 reuses the loaded modules)

sys.argv = sys.argv[:1]

R9, R8, P3, Q3, E, M1 = T41.R9, T41.R8, T41.P3, T41.Q3, T41.E, T41.M1
ORIGIN, SP, SMOKE, SEEDS, CAPS, CAP = T41.ORIGIN, T41.SP, T41.SMOKE, T41.SEEDS, T41.CAPS, T41.CAP
assert ORIGIN == "hindcast" and SP == SPX and SMOKE == SMOKEX
BIG, B0 = (60, 60) if SMOKE else (10000, 2000)


def size_full(Pt, a, CL, T, kinds):
    """The 'size' entry of rt_ph38.class_boot plus the leave-one-cluster-out values."""
    bs, ps, jk = [], [], []
    for j in range(4):
        S, Cn = np.zeros(len(CL.U)), np.zeros(len(CL.U))
        for k in kinds:
            msk = R8.cls_T(Pt.k[k]["n"], T) == j
            if msk.any():
                S += np.bincount(CL.ix[k][msk], a[k][0][msk], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
        den = CL.W @ Cn; den = np.where(den > 0, den, np.nan)
        bs.append((CL.W @ S) / den); ps.append(S.sum() / max(Cn.sum(), 1)); cl = Cn.sum() - Cn; jk.append((S.sum() - S) / np.where(cl > 0, cl, np.nan))
    bs, ps, jk = np.stack(bs), np.array(ps), np.stack(jk)
    return np.nanmean(np.abs(bs - 0.9), 0), float(np.mean(np.abs(ps - 0.9))), np.nanmean(np.abs(jk - 0.9), 0)


def main():
    t0 = time.time()
    Zs = np.load(E.PARTS / f"PHX_{SP}.npz"); Pt, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
    S, K, ST, N = R8.pool_all(Ptr, "CONF1", 0, kinds)
    CAP["big"] = {T: np.unique(ST[N >= T]) for T in CAPS}
    PC = {}
    for T in CAPS:
        p = E.PARTS / (f"PH38C_{ORIGIN}_{SP}.npz" if T == 50 else f"PH39C_{ORIGIN}_{SP}_T{T}.npz")
        Z = np.load(p); PC[T] = (E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS))
        for P_, Q_ in ((Pt, PC[T][0]), (Ptr, PC[T][1])):
            for k in Q_.k:
                assert np.array_equal(P_.k[k]["n"], Q_.k[k]["n"]) and np.array_equal(P_.k[k]["storm"], Q_.k[k]["storm"]), (T, k)
    R8._hook_loaders()
    Bq = Q3.run_hindcast(SP)
    cg = Bq["cg"]; assert np.allclose(CAP["refit"]["all"], [cg["a"], cg["l"], cg["b"]], rtol=1e-5, atol=1e-6), (CAP["refit"]["all"], cg)
    for T in CAPS:
        mp = E.PARTS / (f"PH38C_{ORIGIN}_{SP}_meta.json" if T == 50 else f"PH39C_{ORIGIN}_{SP}_T{T}_meta.json")
        m_ = json.loads(mp.read_text()); c0 = m_["correlogram_arm0"] if T == 50 else m_["correlogram"]
        assert np.allclose(CAP["refit"][T], [c0["a"], c0["l"], c0["b"]], rtol=1e-5, atol=1e-6), (T, CAP["refit"][T], c0)
    st_te, st_c2, st_all = Bq["st_te"], Bq["st_tr"]["cell2"], CAP["st_tr_all"]
    ne_pool = np.concatenate([st_all[k]["neff"] for k in kinds if len(Ptr.k[k]["y"])]); assert len(ne_pool) == len(S)
    ids = {k: d["storm"] for k, d in Pt.k.items()}
    P3.B = BIG
    CL = P3.Clusters(ids, 1); CLw = T41.Wild(CL, 1)
    assert CL.W.shape[0] == BIG and CLw.W.shape[0] == BIG
    kte = [k for k in Pt.k if len(Pt.k[k]["y"])]
    ref = None if SMOKE else json.loads((E.RES / f"rt_ph42_F4_{SP}.json").read_text())["comparisons"]
    G.F.FAM["F4"] = dict(delta=T41.F4_DELTA, K=T41.F4_K); G.B0 = B0
    res = {}
    for T in CAPS:
        acc = R9.accumulate(Pt, Ptr, PC[T][0], PC[T][1], st_te, st_c2, ne_pool, T, kinds)
        sb = {m: size_full(Pt, acc[m], CL, 50, kte) for m in ("C3", "SZC", "SZC2")}
        sw = {m: size_full(Pt, acc[m], CLw, 50, kte) for m in ("C3", "SZC", "SZC2")}
        for m in sb:                                                  # identical to rt_ph38.class_boot on every draw
            for st, C_ in ((sb, CL), (sw, CLw)):
                r = R8.class_boot(Pt, acc[m], C_, 50, kte)["size"]
                assert np.array_equal(r[0], st[m][0], equal_nan=True) and r[1] == st[m][1], (T, m)
        if SMOKE:
            print(f"  smoke {SP} T={T}: draws {CL.W.shape[0]} | statistics identical | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        for m in ("SZC", "SZC2"):
            stp = {"C3": dict(size=sb["C3"]), m: dict(size=sb[m])}; stw = {"C3": dict(size=sw["C3"]), m: dict(size=sw[m])}
            res[f"T{T}|{m}"] = G.contrast(stp, stw, "size", m, "F4", ref[f"T{T}|{m}"])
        print(f"  {SP} T={T} done {time.time() - t0:.0f}s | checks passed", flush=True)
    if SMOKE:
        return
    out = dict(design="notes/SCC_20261220_ZH.md PH47 (written 2026-12-21 20:28 before running; post hoc)", B=BIG, delta=T41.F4_DELTA,
               K=T41.F4_K, seeds=list(SEEDS), comparisons=res, changed=[k for k, v in res.items() if v["changed"]])
    p = E.RES / f"rt_ph47_F4_{SP}.json"; p.write_text(json.dumps(out, default=M1.jsonable)); print("->", p.name, "| changed:", out["changed"], flush=True)


if __name__ == "__main__":
    main()
