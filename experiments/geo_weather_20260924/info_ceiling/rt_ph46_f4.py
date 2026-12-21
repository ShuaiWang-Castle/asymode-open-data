"""PH46 part (c) (notes/SCC_20261220_ZH.md, written 2026-12-21 19:50 before running; post hoc, descriptive, changes no
registered verdict). PH42 family F4 at B = 10,000: the truncation design of rt_ph41_trunc.py at the hindcast origin, unchanged
(same parts, seeds 0-2, capped calibration), with both bootstraps drawn by the same generators extended from 2,000 to 10,000
draws, so the first 2,000 draws are PH42's. Checks (stop on failure): the point estimates equal rt_ph42_F4_{split}.json
(1e-12) and the intervals from the first 2,000 draws equal it exactly. Outcomes by the PH42 rule (delta = 2 points, K = 16).
  python rt_ph46_f4.py J4|J11 smoke    seed 0, 60 draws: shapes only (no readings)
  python rt_ph46_f4.py J4|J11 run      -> results/v1/info_ceiling/rt_ph46_F4_{split}.json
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

sys.argv = sys.argv[:1]
R9, R8, P3, Q3, E, M1 = T41.R9, T41.R8, T41.P3, T41.Q3, T41.E, T41.M1
ORIGIN, SP, SMOKE, SEEDS, CAPS, CAP = T41.ORIGIN, T41.SP, T41.SMOKE, T41.SEEDS, T41.CAPS, T41.CAP
assert ORIGIN == "hindcast" and SP == SPX and SMOKE == SMOKEX
BIG, B0 = (60, 60) if SMOKE else (10000, 2000)


def outcome(a, b):
    if a["inside"] and b["inside"]:
        return "equivalent"
    if (a["ci"][1] < -1e-9 or a["ci"][0] > 1e-9) and (b["ci"][1] < -1e-9 or b["ci"][0] > 1e-9):
        return "difference"
    return "neither"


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
    res = {}
    for T in CAPS:
        acc = R9.accumulate(Pt, Ptr, PC[T][0], PC[T][1], st_te, st_c2, ne_pool, T, kinds)
        stb = {m: R8.class_boot(Pt, acc[m], CL, 50, kte) for m in ("C3", "SZC", "SZC2")}
        stw = {m: R8.class_boot(Pt, acc[m], CLw, 50, kte) for m in ("C3", "SZC", "SZC2")}
        if SMOKE:
            fin = all(np.isfinite(stb[m]["size"][0]).any() for m in stb)
            print(f"  smoke {SP} T={T}: draws {CL.W.shape[0]} | finite {fin} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        for m in ("SZC", "SZC2"):
            b_p = stb["C3"]["size"][0] - stb[m]["size"][0]; b_w = stw["C3"]["size"][0] - stw[m]["size"][0]
            pt = stb["C3"]["size"][1] - stb[m]["size"][1]; r0 = ref[f"T{T}|{m}"]
            a0, w0 = T41.tost(b_p[:B0], pt, T41.F4_DELTA, T41.F4_K), T41.tost(b_w[:B0], pt, T41.F4_DELTA, T41.F4_K)
            assert abs(pt - r0["diff"]) < 1e-12, (T, m, pt, r0["diff"])
            assert a0["ci"] == r0["percentile"]["ci"] and w0["ci"] == r0["wild"]["ci"], (T, m, a0["ci"], r0["percentile"]["ci"], w0["ci"], r0["wild"]["ci"])
            a1, w1 = T41.tost(b_p, pt, T41.F4_DELTA, T41.F4_K), T41.tost(b_w, pt, T41.F4_DELTA, T41.F4_K)
            res[f"T{T}|{m}"] = dict(diff=float(pt), B2000=dict(percentile=a0, wild=w0, outcome=outcome(a0, w0)),
                                    B10000=dict(percentile=a1, wild=w1, outcome=outcome(a1, w1)),
                                    tail_draws_B10000=float(BIG * 0.10 / T41.F4_K / 2))
        print(f"  {SP} T={T} done {time.time() - t0:.0f}s | first {B0} draws reproduce PH42 F4", flush=True)
    if SMOKE:
        return
    out = dict(design="notes/SCC_20261220_ZH.md PH46 (c) (written 2026-12-21 19:50 before running; post hoc, descriptive)",
               B=BIG, delta=T41.F4_DELTA, K=T41.F4_K, seeds=list(SEEDS), comparisons=res,
               changed=[k for k, v in res.items() if v["B2000"]["outcome"] != v["B10000"]["outcome"]])
    p = E.RES / f"rt_ph46_F4_{SP}.json"; p.write_text(json.dumps(out, default=M1.jsonable)); print("->", p.name, "| changed:", out["changed"], flush=True)


if __name__ == "__main__":
    main()
