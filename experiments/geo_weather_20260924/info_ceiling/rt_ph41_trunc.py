"""PH41 in the PH38/PH39 designs and PH42 family F4 (notes/SCC_20261220_ZH.md, registered 2026-12-21 17:31, amendment 17:43, before
running; change no verdict). Runs PH39's truncation design unchanged (rt_ph39.run_methods_cap, same parts, seeds 0-2, same bootstrap)
with MVP (BatchMVP, rt_ph41) in place of MVK: calibration pool = training aggregates of all kinds with fewer than T counties, PH39's
storm-class weights; an empty size class is patched only through the kind groups. T = 50 is PH38's standard design (arm 0).
Readings as PH39 (differences from C3, Holm within each endpoint over the same methods with MVP in place of MVK).
PH42 F4 (hindcast only): size-conditional error C3 - m, m in {SZC, SZC2}, T = 10/20/30/50; TOST with delta = 2 points, Bonferroni
over K = 16 (two periods x four caps x two methods); equivalent only if the storm-bootstrap percentile interval and the Rademacher
multiplier (wild cluster) interval both lie inside (-delta, delta).
  python rt_ph41_trunc.py hindcast|daily J4|J11 [smoke]
      -> results/v1/info_ceiling/rt_ph41_trunc_{origin}_{split}.json (and rt_ph42_F4_{split}.json at the hindcast origin)
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1] + _ARGS[:2] + (["smoke"] if "smoke" in _ARGS[2:] else [])
import rt_ph39 as R9  # noqa: E402  (parses origin, split and smoke through rt_ph38)

sys.argv = sys.argv[:1]
import rt_ph41 as M1  # noqa: E402

R8, P3, Q2, Q3, E = R9.R8, R9.P3, R9.Q2, R9.Q3, R9.E
ORIGIN, SP, SMOKE, SEEDS, AL, CAPS, CAP = R9.ORIGIN, R9.SP, R9.SMOKE, R9.SEEDS, R9.AL, R9.CAPS, R9.CAP
F4_DELTA, F4_K = 0.02, 16


def mvp_cap(Pt, Ptr, T, sd, kinds):
    S, K, ST, N = R8.pool_all(Ptr, "CONF1", sd, kinds); c = R9.cls(N); W = R8.storm_class_w(ST, c); keep = N < T
    i0, patches, diag = M1.batch_mvp(S[keep], M1.groups_of(K[keep], c[keep], len(kinds)), W[keep])
    out = {}
    for k, d in Pt.k.items():
        if not len(d["y"]):
            continue
        ki = np.full(len(d["n"]), kinds.index(k) if k in kinds else -1)
        out[k] = E.interval(d, "CONF1", sd, AL, M1.apply_mvp(M1.groups_of(ki, R9.cls(d["n"]), len(kinds)), i0, patches))
    return out, diag


DIAG = []
_orig = R9.run_methods_cap


def run_methods_cap_mvp(Pt, Ptr, Pc_te, Pc_tr, st_te, st_c2, ne_pool, T, sd, kinds):
    out = _orig(Pt, Ptr, Pc_te, Pc_tr, st_te, st_c2, ne_pool, T, sd, kinds); out.pop("MVK")
    out["MVP"], dg = mvp_cap(Pt, Ptr, T, sd, kinds); DIAG.append(dict(T=T, seed=sd, **dg))
    return out


R9.run_methods_cap = run_methods_cap_mvp


class Wild:
    """Rademacher multiplier bootstrap over the same clusters: weights 1 + v_c, v_c = +-1."""

    def __init__(self, CL, seed):
        self.ids, self.U, self.ix = CL.ids, CL.U, CL.ix
        rng = np.random.default_rng([E.SEED, 4242, seed, len(self.U)])
        self.W = 1.0 + rng.choice(np.array([-1.0, 1.0]), size=(P3.B, len(self.U)))


def tost(b, p, delta, K):
    lev = 0.10 / K; b = b[np.isfinite(b)]; lo_, hi_ = float(np.quantile(b, lev / 2)), float(np.quantile(b, 1 - lev / 2))
    return dict(diff=float(p), ci=[lo_, hi_], ci_level=1 - lev, inside=bool(-delta < lo_ and hi_ < delta))


def main():
    t0 = time.time(); fn = "PHX" if ORIGIN == "hindcast" else "RTX"
    Zs = np.load(E.PARTS / f"{fn}_{SP}.npz"); Pt, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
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
    B = Q3.run_hindcast(SP) if ORIGIN == "hindcast" else Q3.run_daily(SP)
    cg = B["cg"]; assert np.allclose(CAP["refit"]["all"], [cg["a"], cg["l"], cg["b"]], rtol=1e-5, atol=1e-6), (CAP["refit"]["all"], cg)
    for T in CAPS:
        mp = E.PARTS / (f"PH38C_{ORIGIN}_{SP}_meta.json" if T == 50 else f"PH39C_{ORIGIN}_{SP}_T{T}_meta.json")
        m_ = json.loads(mp.read_text()); c0 = m_["correlogram_arm0"] if T == 50 else m_["correlogram"]
        assert np.allclose(CAP["refit"][T], [c0["a"], c0["l"], c0["b"]], rtol=1e-5, atol=1e-6), (T, CAP["refit"][T], c0)
    st_te, st_c2, st_all = B["st_te"], B["st_tr"]["cell2"], CAP["st_tr_all"]
    ne_pool = np.concatenate([st_all[k]["neff"] for k in kinds if len(Ptr.k[k]["y"])]); assert len(ne_pool) == len(S)
    ids = {k: d["storm"] for k, d in Pt.k.items()} if ORIGIN == "hindcast" else {k: Zs[f"test|{k}|chain"] for k in Pt.k}
    CL = P3.Clusters(ids, 1 if ORIGIN == "hindcast" else 2); CLw = Wild(CL, 1 if ORIGIN == "hindcast" else 2)
    kte = [k for k in Pt.k if len(Pt.k[k]["y"])]
    res, f4 = {}, {}
    ref39 = json.loads((E.RES / f"rt_ph39_{ORIGIN}_{SP}.json").read_text())["truncation"] if not SMOKE else None
    for T in CAPS:
        acc = R9.accumulate(Pt, Ptr, PC[T][0], PC[T][1], st_te, st_c2, ne_pool, T, kinds); stb, stw = {}, {}
        for m, a in acc.items():
            stb[m] = R8.class_boot(Pt, a, CL, 50, kte)
            if m in ("C3", "SZC", "SZC2"):
                stw[m] = R8.class_boot(Pt, a, CLw, 50, kte)
        if SMOKE:
            fin = all(np.isfinite(a[k][0]).all() for a in acc.values() for k in a)
            print(f"  smoke {ORIGIN} {SP} T={T}: methods {sorted(acc)} | finite {fin} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        rd = R9.readings(stb)
        same = {m: abs(rd[m]["cal"][0] - ref39[str(T)]["readings"][m]["cal"][0]) < 1e-12 for m in ("C3", "SZC", "SZC2", "SZA", "CC")}
        res[str(T)] = dict(readings=rd, reproduces_PH39=same)
        if ORIGIN == "hindcast":
            for m in ("SZC", "SZC2"):
                b_p = stb["C3"]["size"][0] - stb[m]["size"][0]; b_w = stw["C3"]["size"][0] - stw[m]["size"][0]
                pt = stb["C3"]["size"][1] - stb[m]["size"][1]
                a_, b_ = tost(b_p, pt, F4_DELTA, F4_K), tost(b_w, pt, F4_DELTA, F4_K)
                f4[f"T{T}|{m}"] = dict(diff=float(pt), percentile=a_, wild=b_, equivalent=bool(a_["inside"] and b_["inside"]))
        print(f"  {ORIGIN} {SP} T={T} done {time.time() - t0:.0f}s | reproduces PH39 for the shared methods: {all(same.values())}", flush=True)
    if SMOKE:
        return
    out = dict(design="notes/SCC_20261220_ZH.md PH41 (registered 2026-12-21 17:31, amendment 17:43, before running)", origin=ORIGIN, split=SP,
               seeds=list(SEEDS), truncation=res, mvp_diag=DIAG)
    (E.RES / f"rt_ph41_trunc_{ORIGIN}_{SP}.json").write_text(json.dumps(out, default=M1.jsonable))
    if ORIGIN == "hindcast":
        (E.RES / f"rt_ph42_F4_{SP}.json").write_text(json.dumps(dict(
            design="notes/SCC_20261220_ZH.md PH42 family F4 (registered 2026-12-21 17:31, before running)", delta=F4_DELTA, K=F4_K,
            comparisons=f4), default=M1.jsonable))
    print(ORIGIN, SP, f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
