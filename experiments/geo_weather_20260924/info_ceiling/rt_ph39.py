"""Post hoc PH39 (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict). Round-7 review responses.
Truncation curve: every calibration aggregate is capped below T counties, T in 10 / 20 / 30 / 50.
  - correlogram: pairs of the training storms with no aggregate of >= T counties (PH38 arm 0 at T, pair-weighted);
  - C3 itself: scenarios reordered with that correlogram (PH39C for T < 50, PH38C for T = 50);
  - 2-degree factor (C3, DEC, DECflr, KISH, CC): training 2-degree regions with fewer than T counties;
  - size-aware calibration on training aggregates of all kinds with fewer than T counties (SZA, SZC, SZK, MVK);
  - same-information size-aware baselines on training 2-degree regions with fewer than T counties: SZC2 (conformal quantile
    regression of the CONF1 score on (1, log|A|)) and SZA2 (Mondrian by size class, an empty class takes the next smaller one).
Fixed size classes 5-9 / 10-19 / 20-49 / >= 50; target class >= 50. Readings per T: coverage, |coverage - 0.90| and signed coverage of
the >= 50 class, size-conditional error, mean Winkler score of the >= 50 class; differences from C3 at the same T with 95% intervals,
percentile-bootstrap p-values Holm-adjusted within each endpoint over the methods of one cell and T, bootstrap standard errors and the
minimum detectable difference at 80% power (2.80 x SE). Storm (hindcast) or event-chain (daily) bootstrap, B = 2000, seeds 0-2.
Also: sizes of the training 2-degree calibration regions (no outcomes).
  python rt_ph39.py hindcast|daily J4|J11 [smoke]   -> results/v1/info_ceiling/rt_ph39_{origin}_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1] + _ARGS[:2] + (["smoke"] if "smoke" in _ARGS[2:] else [])
import rt_ph38 as R8  # noqa: E402  (parses origin, split and smoke; installs the PH38 hooks on PH33's runners)

sys.argv = sys.argv[:1]
P3, Q2, Q3, E = R8.P3, R8.Q2, R8.Q3, R8.E
ORIGIN, SP, SMOKE, SEEDS, AL = R8.ORIGIN, R8.SP, R8.SMOKE, R8.SEEDS, R8.AL
CAPS = (10, 50) if SMOKE else (10, 20, 30, 50)
METH = ("C3", "DEC", "DECflr", "KISH", "CC", "SZC2", "SZA2", "SZA", "SZC", "SZK", "MVK")
CAP = R8.CAP


def cls(n):
    return R8.cls_T(n, 50)                                       # fixed classes 5-9 / 10-19 / 20-49 / >= 50


def run_methods_cap(Pt, Ptr, Pc_te, Pc_tr, st_te, st_c2, ne_pool, T, sd, kinds):
    a_, l_, b_ = CAP["refit"][T]; key = f"r{T}"; icc = CAP["icc"][T]
    c2 = Ptr.k["cell2"]; keep_c2 = c2["n"] < T
    DEt = {k: {"DEC": R8.de_of(s, a_, l_, b_, key), "DECflr": 1 + b_ * (s["neff"] - 1), "KISH": 1 + icc * (s["neff"] - 1)} for k, s in st_te.items()}
    DEc = {"DEC": R8.de_of(st_c2, a_, l_, b_, key), "DECflr": 1 + b_ * (st_c2["neff"] - 1), "KISH": 1 + icc * (st_c2["neff"] - 1)}
    out = {}; kte = [k for k in Pt.k if len(Pt.k[k]["y"])]
    for m in ("DEC", "DECflr", "KISH"):
        f = Q2.wq(Q3.de_score(c2, sd, DEc[m])[keep_c2], np.ones(int(keep_c2.sum())))
        out[m] = {k: Q3.de_interval(Pt.k[k], sd, DEt[k][m], f) for k in kte}
    s2 = E.score(c2, "CONF1", sd, AL); ln2 = np.log(c2["n"].astype(float))
    beta = P3._qr(np.c_[np.ones(len(s2)), ln2, np.log(np.maximum(DEc["DEC"], 1e-6))][keep_c2], s2[keep_c2], 1 - AL)
    out["CC"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), np.log(Pt.k[k]["n"].astype(float)),
                                                                         np.log(np.maximum(DEt[k]["DEC"], 1e-6))] @ beta, 0.1, 10.0)) for k in kte}
    b2 = P3._qr(np.c_[np.ones(len(s2)), ln2][keep_c2], s2[keep_c2], 1 - AL)
    out["SZC2"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), np.log(Pt.k[k]["n"].astype(float))] @ b2, 0.1, 10.0))
                   for k in kte}
    fz2 = R8.mondrian(s2, cls(c2["n"]), np.ones(len(s2)), keep_c2, 50)
    out["SZA2"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, fz2[cls(Pt.k[k]["n"])]) for k in kte}
    S, K, ST, N = R8.pool_all(Ptr, "CONF1", sd, kinds); c = cls(N); W = R8.storm_class_w(ST, c); keep = N < T
    fz = R8.mondrian(S, c, W, keep, 50); out["SZA"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, fz[cls(Pt.k[k]["n"])]) for k in kte}
    bz = Q2.qr(np.c_[np.ones(len(S)), np.log(N)][keep], S[keep], W[keep])
    out["SZC"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), np.log(Pt.k[k]["n"].astype(float))] @ bz, 0.1, 10.0))
                  for k in kte}
    bk = Q2.qr(np.c_[np.ones(len(S)), ne_pool - 1][keep], (S ** 2)[keep], W[keep])
    out["SZK"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.sqrt(np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), st_te[k]["neff"] - 1] @ bk, 0.01, 100.0)),
                                                                   0.1, 10.0)) for k in kte}
    cmax = int(c[keep].max()); ce = np.minimum(c, cmax); bm = Q2.qr(R8.mv_feat(K, ce, len(kinds), cmax + 1)[keep], S[keep], W[keep])
    out["MVK"] = {}
    for k in kte:
        d = Pt.k[k]; ki = kinds.index(k)
        X = R8.mv_feat(np.full(len(d["n"]), ki), np.minimum(cls(d["n"]), cmax), len(kinds), cmax + 1)
        out["MVK"][k] = E.interval(d, "CONF1", sd, AL, np.clip(X @ bm, 0.1, 10.0))
    cc2 = Pc_tr.k["cell2"]; keep3 = cc2["n"] < T
    f3 = Q2.wq(E.score(cc2, "C3A0", sd, AL)[keep3], np.ones(int(keep3.sum())))
    out["C3"] = {k: E.interval(Pc_te.k[k], "C3A0", sd, AL, f3) for k in kte}
    return out


def accumulate(Pt, Ptr, Pc_te, Pc_tr, st_te, st_c2, ne_pool, T, kinds):
    acc = {}
    for sd in SEEDS:
        for m, iv in run_methods_cap(Pt, Ptr, Pc_te, Pc_tr, st_te, st_c2, ne_pool, T, sd, kinds).items():
            a = acc.setdefault(m, {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()})
            for k, (l_, h_) in iv.items():
                y = Pt.k[k]["y"]; a[k][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); a[k][1] += E.winkler(l_, h_, y, AL) / len(SEEDS)
    return acc


def readings(stb, ref="C3"):
    out = {}; r = stb[ref]
    for m, s in stb.items():
        o = dict(cov=P3.ci(*s["cov"]), cal=P3.ci(*s["cal"]), size=P3.ci(*s["size"]), wink=P3.ci(*s["wink"]))
        if m != ref:
            dd = dict(cal=(s["cal"][0] - r["cal"][0], s["cal"][1] - r["cal"][1]), cov=(s["cov"][0] - r["cov"][0], s["cov"][1] - r["cov"][1]),
                      size=(s["size"][0] - r["size"][0], s["size"][1] - r["size"][1]),
                      dW=((s["wink"][0] / r["wink"][0] - 1) * 100, (s["wink"][1] / r["wink"][1] - 1) * 100))
            for e, (b, p) in dd.items():
                se = float(np.nanstd(b)); o[f"d_{e}"] = P3.ci(b, p); o[f"p_{e}"] = R8.pval(b, p); o[f"se_{e}"] = se; o[f"mdd80_{e}"] = 2.80 * se
        out[m] = o
    for e in ("cal", "cov", "size", "dW"):
        for m, v in R8.holm({m: o[f"p_{e}"] for m, o in out.items() if m != ref}).items():
            out[m][f"p_{e}_holm"] = v
    return out


def main():
    t0 = time.time(); fn = "PHX" if ORIGIN == "hindcast" else "RTX"
    Zs = np.load(E.PARTS / f"{fn}_{SP}.npz"); Pt, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
    S, K, ST, N = R8.pool_all(Ptr, "CONF1", 0, kinds)
    CAP["big"] = {T: np.unique(ST[N >= T]) for T in CAPS}
    PC = {}
    for T in CAPS:
        p = E.PARTS / (f"PH38C_{ORIGIN}_{SP}.npz" if T == 50 else f"PH39C_{ORIGIN}_{SP}_T{T}.npz")
        if not p.exists():
            if SMOKE:
                continue
            raise FileNotFoundError(p)
        Z = np.load(p); PC[T] = (E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS))
        for P_, Q_ in ((Pt, PC[T][0]), (Ptr, PC[T][1])):
            for k in Q_.k:
                assert np.array_equal(P_.k[k]["n"], Q_.k[k]["n"]) and np.array_equal(P_.k[k]["storm"], Q_.k[k]["storm"]), (T, k)
    R8._hook_loaders()
    B = Q3.run_hindcast(SP) if ORIGIN == "hindcast" else Q3.run_daily(SP)
    cg = B["cg"]; assert np.allclose(CAP["refit"]["all"], [cg["a"], cg["l"], cg["b"]], rtol=1e-5, atol=1e-6), (CAP["refit"]["all"], cg)
    for T in CAPS:                                              # the C3 scenarios were reordered with the same refit
        mp = E.PARTS / (f"PH38C_{ORIGIN}_{SP}_meta.json" if T == 50 else f"PH39C_{ORIGIN}_{SP}_T{T}_meta.json")
        if mp.exists():
            m_ = json.loads(mp.read_text()); c0 = m_["correlogram_arm0"] if T == 50 else m_["correlogram"]
            assert np.allclose(CAP["refit"][T], [c0["a"], c0["l"], c0["b"]], rtol=1e-5, atol=1e-6), (T, CAP["refit"][T], c0)
    st_te, st_c2, st_all = B["st_te"], B["st_tr"]["cell2"], CAP["st_tr_all"]
    ne_pool = np.concatenate([st_all[k]["neff"] for k in kinds if len(Ptr.k[k]["y"])]); assert len(ne_pool) == len(S)
    c2 = Ptr.k["cell2"]
    sizes = dict(max_n=int(c2["n"].max()), max_neff=float(st_c2["neff"].max()), q99_n=float(np.quantile(c2["n"], 0.99)),
                 n_ge30=int((c2["n"] >= 30).sum()), n_ge50=int((c2["n"] >= 50).sum()), n_regions=int(len(c2["n"])),
                 )
    ids = {k: d["storm"] for k, d in Pt.k.items()} if ORIGIN == "hindcast" else {k: Zs[f"test|{k}|chain"] for k in Pt.k}
    CL = P3.Clusters(ids, 1 if ORIGIN == "hindcast" else 2); kte = [k for k in Pt.k if len(Pt.k[k]["y"])]
    sizes["mean_neff_ge50_test"] = float(np.mean(np.concatenate([st_te[k]["neff"][Pt.k[k]["n"] >= 50] for k in kte])))
    res = {}
    for T in CAPS:
        if T not in PC:
            continue
        acc = accumulate(Pt, Ptr, PC[T][0], PC[T][1], st_te, st_c2, ne_pool, T, kinds); stb = {}
        for m, a in acc.items():
            for k in a:
                assert np.isfinite(a[k][0]).all() and np.isfinite(a[k][1]).all(), (T, m, k)
            stb[m] = R8.class_boot(Pt, a, CL, 50, kte)
        res[str(T)] = dict(readings=readings(stb), constants=list(map(float, CAP["refit"][T])), icc=CAP["icc"][T],
                           removed_storms=int(len(CAP["big"][T])), calib_2deg_regions=int((c2["n"] < T).sum()))
        print(f"  {ORIGIN} {SP} T={T} done {time.time() - t0:.0f}s", flush=True)
    if SMOKE:
        print(ORIGIN, SP, f"smoke ok ({time.time() - t0:.0f}s): caps {list(res)}, methods {len(METH)}", flush=True)
        return
    out = dict(design="notes/SCC_20261220_ZH.md PH39 (registered before running)", origin=ORIGIN, split=SP, seeds=list(SEEDS),
               constants_all=list(map(float, CAP["refit"]["all"])), training_2deg_sizes=sizes, truncation=res)
    path = E.RES / f"rt_ph39_{ORIGIN}_{SP}.json"
    path.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print(ORIGIN, SP, f"done {time.time() - t0:.0f}s ->", path.name, flush=True)


if __name__ == "__main__":
    main()
