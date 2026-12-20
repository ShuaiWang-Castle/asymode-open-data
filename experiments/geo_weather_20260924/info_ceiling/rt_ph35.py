"""Post hoc PH35 (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict).
Matched learning curve: the correlogram refitted on the training storms kept in each arm of PH32's learning curve (large storm =
a training storm with an aggregate of >= 50 counties of any kind; arms 0, 1/4, 1/2 with PH32's random draws, and all), pair-weighted
as in the main protocol and storm-weighted (each storm's pairs weigh one in total, as RTX meta 'storm_weighted'); closed form DEC
(IND interval x q x sqrt(DE), seed-0 spreads, ten seeds of IND quantiles, factor on all training 2-degree regions, as PH33's
variants), next to SZA with the same kept storms (as PH32). Also KISH = 1 + rho_bar (n_eff - 1) with one exchangeable correlation
(PH33's EXC), read like Table 1 against C3, and interval-score ratios by size class. Storm (hindcast) or event-chain (daily)
bootstrap, B = 2000, the same draws as PH32/PH33.
  python rt_ph35.py [hindcast|daily] [J4|J11] [smoke]   -> results/v1/info_ceiling/rt_ph35_{origin}_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402
import rt_ph32 as Q2  # noqa: E402
import rt_ph33 as Q3  # noqa: E402

E = P3.E
ORIGIN, SP = _ARGS[0], _ARGS[1]
SMOKE = len(_ARGS) > 2 and _ARGS[2] == "smoke"
SEEDS = (0,) if SMOKE else tuple(range(10))
NC, AL = 4, 0.10
FRACS = (0.0, 0.25, 0.5)
NDRAW = 2 if SMOKE else 10
CAP = {}


# ---------------------------------------------------------------------------------------------- capture hooks (no code copied)
def _hook_loaders():
    if ORIGIN == "hindcast":
        import scc_ext as SX
        orig = SX.rows_b

        def rows_b(*a, **k):
            R, x = orig(*a, **k); CAP.setdefault("gid_of_row", np.asarray(R["g"])); return R, x
        SX.rows_b = rows_b
        CAP["fit"] = lambda num, cnt: np.asarray(SX.corr_fit(num, cnt), float)
    else:
        import rt_c3 as RC
        orig = RC.load

        def load(*a, **k):
            R, x = orig(*a, **k); CAP.setdefault("gid_of_row", R.sid.to_numpy()); return R, x
        RC.load = load
        CAP["fit"] = lambda num, cnt: np.asarray(RC.corr_fit(num, cnt), float)


_orig_pair_stats = Q3.pair_stats
_orig_agg_stats = Q3.agg_stats


def _pair_stats(groups_rows, z, xyz, near_edges):
    if "groups" not in CAP:                                     # first call = training storms (the correlogram's input)
        zm, zv = np.nanmean(z), np.nanvar(z); nb = len(near_edges) - 1; NUM, CNT, gid = [], [], []
        for idx in groups_rows:
            if len(idx) < 2:
                continue
            zz = z[idx] - zm; xx = xyz[idx]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1); iu = np.triu_indices(len(idx), 1)
            pr = (zz[:, None] * zz[None, :])[iu] / zv; b = np.digitize(d[iu], near_edges) - 1; ok = (b >= 0) & (b < nb)
            NUM.append(np.bincount(b[ok], pr[ok], minlength=nb)); CNT.append(np.bincount(b[ok], minlength=nb).astype(float)); gid.append(CAP["gid_of_row"][idx[0]])
        CAP["groups"] = dict(NUM=np.array(NUM), CNT=np.array(CNT), gid=np.array(gid, np.int64)); _refits()
    return _orig_pair_stats(groups_rows, z, xyz, near_edges)


def _agg_stats(G, rows, X, xyz_all, ells, kinds=None):
    ells = dict(ells); ells.update({k: v[1] for k, v in CAP["refit"].items()})
    return _orig_agg_stats(G, rows, X, xyz_all, ells, kinds)


Q3.pair_stats = _pair_stats
Q3.agg_stats = _agg_stats


def _fit_subset(mask, weighting):
    g = CAP["groups"]; NUM, CNT = g["NUM"][mask], g["CNT"][mask]; cnt = CNT.sum(0)
    if weighting == "pw":
        return CAP["fit"](NUM.sum(0), cnt)
    w = 1.0 / np.maximum(CNT.sum(1), 1)[:, None]; corr = (NUM * w).sum(0) / np.maximum((CNT * w).sum(0), 1e-12)
    return CAP["fit"](corr * cnt, cnt)


def _refits():
    """Arms of PH32's learning curve: large storms, kept sets, and the refitted (a, l, b) per arm and weighting."""
    gid = CAP["groups"]["gid"]; big = CAP["big"]
    assert np.isin(big, gid).all(), "large training storms missing from the correlogram's storms"
    CAP["refit"] = {}; CAP["arms"] = {}
    for fr in FRACS:
        for dr in range(NDRAW if fr > 0 else 1):
            rng = np.random.default_rng([E.SEED, 321, dr, int(fr * 100), len(big)])
            keep = rng.choice(big, int(round(fr * len(big))), replace=False) if fr > 0 else np.zeros(0, np.int64)
            mask = ~np.isin(gid, big) | np.isin(gid, keep); CAP["arms"][(fr, dr)] = keep
            CAP["refit"][f"pw_{fr}_{dr}"] = _fit_subset(mask, "pw")
            if fr == 0.0:
                CAP["refit"][f"sw_{fr}_{dr}"] = _fit_subset(mask, "sw")
    CAP["refit"]["sw_1.0_0"] = _fit_subset(np.ones(len(gid), bool), "sw")
    CAP["full_pw"] = _fit_subset(np.ones(len(gid), bool), "pw")


# ---------------------------------------------------------------------------------------------------------------- evaluation
def eval_de(Pt, Ptr, DEt, DEc):
    """Closed form with a given design effect per aggregate: per-kind [coverage, Winkler] averaged over seeds, and the factors."""
    import scc
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; a = {k: [np.zeros(len(Pt.k[k]["y"])), np.zeros(len(Pt.k[k]["y"]))] for k in kinds}; fs = []
    for sd in SEEDS:
        f = scc.conformal_q(Q3.de_score(Ptr.k["cell2"], sd, DEc), AL); fs.append(float(f))
        for k in kinds:
            l_, h_ = Q3.de_interval(Pt.k[k], sd, DEt[k], f); y = Pt.k[k]["y"]
            a[k][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); a[k][1] += E.winkler(l_, h_, y, AL) / len(SEEDS)
    return a, float(np.mean(fs))


def mean_acc(lst):
    return {k: [np.mean([x[k][0] for x in lst], 0), np.mean([x[k][1] for x in lst], 0)] for k in lst[0]}


def stats(Pt, acc, CL):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]; cls = {k: Q2.cls_of(Pt.k[k]["n"]) for k in kinds}; st = {}
    for m, a in acc.items():
        bs, ps, wb, wp = [], [], [], []
        for j in range(NC):
            S, Cn, Wk = (np.zeros(len(CL.U)) for _ in range(3))
            for k in kinds:
                msk = cls[k] == j
                if msk.any():
                    S += np.bincount(CL.ix[k][msk], a[k][0][msk], minlength=len(CL.U)); Wk += np.bincount(CL.ix[k][msk], a[k][1][msk], minlength=len(CL.U))
                    Cn += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
            den = CL.W @ Cn; den = np.where(den > 0, den, np.nan)
            bs.append((CL.W @ S) / den); ps.append(S.sum() / max(Cn.sum(), 1)); wb.append((CL.W @ Wk) / den); wp.append(Wk.sum() / max(Cn.sum(), 1))
        bs = np.stack(bs); cb = {k: CL.mean_boot(k, a[k][0]) for k in kinds}; wkb = {k: CL.mean_boot(k, a[k][1]) for k in kinds}
        st[m] = dict(bs=bs, ps=np.array(ps), size=(np.nanmean(np.abs(bs - 0.90), 0), float(np.mean(np.abs(np.array(ps) - 0.90)))),
                     te=(np.nanmean(np.stack([np.abs(cb[k][0] - 0.90) for k in tk]), 0), float(np.mean([abs(cb[k][1] - 0.90) for k in tk]))),
                     wkb=wkb, wcb=np.stack(wb), wcp=np.array(wp))
    return st, kinds


def readings(st, kinds, ref="C3"):
    r0 = st[ref]; out = {}
    for m, s in st.items():
        dw_b = np.nanmean(np.stack([s["wkb"][k][0] / r0["wkb"][k][0] - 1 for k in kinds]), 0) * 100
        dw_p = float(np.mean([s["wkb"][k][1] / r0["wkb"][k][1] - 1 for k in kinds]) * 100)
        out[m] = dict(class_cov=[P3.ci(s["bs"][j], s["ps"][j]) for j in range(NC)], size_TE=P3.ci(*s["size"]), TE=P3.ci(*s["te"]),
                      dW_vs_ref=P3.ci(dw_b, dw_p), dW_by_class_vs_ref=[P3.ci((s["wcb"][j] / r0["wcb"][j] - 1) * 100, (s["wcp"][j] / r0["wcp"][j] - 1) * 100) for j in range(NC)],
                      size_TE_minus_ref=P3.ci(s["size"][0] - r0["size"][0], s["size"][1] - r0["size"][1]),
                      TE_minus_ref=P3.ci(s["te"][0] - r0["te"][0], s["te"][1] - r0["te"][1]),
                      ge50_minus_ref=P3.ci(s["bs"][NC - 1] - r0["bs"][NC - 1], s["ps"][NC - 1] - r0["ps"][NC - 1]))
    return out


def pair_diff(st, m1, m2):
    a, b = st[m1], st[m2]
    return dict(ge50=P3.ci(a["bs"][NC - 1] - b["bs"][NC - 1], a["ps"][NC - 1] - b["ps"][NC - 1]), size_TE=P3.ci(a["size"][0] - b["size"][0], a["size"][1] - b["size"][1]))


def main():
    t0 = time.time(); fn = "PHX" if ORIGIN == "hindcast" else "RTX"
    Zs = np.load(E.PARTS / f"{fn}_{SP}.npz"); Pt, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
    kinds_tr = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"])); S, C, K, ST, W, N = Q2.pool(Ptr, "CONF1", 0, kinds_tr)
    CAP["big"] = np.unique(ST[C == NC - 1]); _hook_loaders()
    B = Q3.run_hindcast(SP) if ORIGIN == "hindcast" else Q3.run_daily(SP)
    cg = B["cg"]; full = CAP["full_pw"]
    assert np.allclose(full, [cg["a"], cg["l"], cg["b"]], rtol=1e-5, atol=1e-6), (full, cg)
    worst = Q3.check_de(B["st_te"], Zs, "test", cg); assert worst < 1e-5, worst
    icc = B["pairs_train"]["icc"]; st_te, st_tr = B["st_te"], B["st_tr"]["cell2"]

    def de(st, a, l_name, b):
        return 1 + b * (st["neff"] - 1) + a * st["L"][l_name]
    DE = {"DEC0": ({k: de(s, cg["a"], "train", cg["b"]) for k, s in st_te.items()}, de(st_tr, cg["a"], "train", cg["b"])),
          "KISH": ({k: 1 + icc * (s["neff"] - 1) for k, s in st_te.items()}, 1 + icc * (st_tr["neff"] - 1))}
    for name, (a_, l_, b_) in CAP["refit"].items():
        DE[name] = ({k: de(s, a_, name, b_) for k, s in st_te.items()}, de(st_tr, a_, name, b_))
    acc, fac = {}, {}
    for name, (DEt, DEc) in DE.items():
        acc[name], fac[name] = eval_de(Pt, Ptr, DEt, DEc)
    accs = {"C3": P3.accumulate(Pt, Ptr, ("C3",), AL, f"ph35{ORIGIN}{SP}", seeds=SEEDS)["C3"], "KISH": acc["KISH"], "DEC0": acc["DEC0"]}
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
    for fr in FRACS:
        nd = NDRAW if fr > 0 else 1
        accs[f"DEC_pw_{fr}"] = mean_acc([acc[f"pw_{fr}_{dr}"] for dr in range(nd)])
        accs[f"SZA_{fr}"] = mean_acc([Q2.accumulate_new(Pt, Ptr, ("SZA",), kinds, CAP["arms"][(fr, dr)], seeds=SEEDS)["SZA"] for dr in range(nd)])
    accs["DEC_sw_0.0"] = acc["sw_0.0_0"]; accs["DEC_sw_1.0"] = acc["sw_1.0_0"]
    accs["SZA_1.0"] = Q2.accumulate_new(Pt, Ptr, ("SZA",), kinds, None, seeds=SEEDS)["SZA"]
    for m in accs:
        for k in accs[m]:
            if not k.startswith("_"):
                assert np.isfinite(accs[m][k][0]).all(), (m, k)
    if SMOKE:
        print(ORIGIN, SP, f"smoke ok ({time.time() - t0:.0f}s): {len(CAP['refit'])} refits, {len(accs)} methods, large storms {len(CAP['big'])}", flush=True)
        return
    ids = {k: d["storm"] for k, d in Pt.k.items()} if ORIGIN == "hindcast" else {k: Zs[f"test|{k}|chain"] for k in Pt.k}
    CL = P3.Clusters(ids, 1 if ORIGIN == "hindcast" else 2); st, kk = stats(Pt, accs, CL)
    cons = {}
    for fr in FRACS:
        arr = np.array([CAP["refit"][f"pw_{fr}_{dr}"] for dr in range(NDRAW if fr > 0 else 1)])
        cons[f"pw_{fr}"] = dict(mean=arr.mean(0).tolist(), min=arr.min(0).tolist(), max=arr.max(0).tolist())
    cons["pw_1.0"] = dict(mean=list(full)); cons["sw_0.0"] = dict(mean=CAP["refit"]["sw_0.0_0"].tolist()); cons["sw_1.0"] = dict(mean=CAP["refit"]["sw_1.0_0"].tolist())
    out = dict(design="notes/SCC_20261220_ZH.md PH35 (registered before running)", origin=ORIGIN, split=SP, n_large_train_storms=int(len(CAP["big"])),
               constants_alb=cons, icc=icc, readings=readings(st, kk, "C3"),
               dec_minus_sza={str(fr): pair_diff(st, f"DEC_pw_{fr}", f"SZA_{fr}") for fr in FRACS} | {"1.0": pair_diff(st, "DEC0", "SZA_1.0")},
               dec_sw0_minus_sza0=pair_diff(st, "DEC_sw_0.0", "SZA_0.0"),
               factors={k: v for k, v in fac.items() if not k.startswith("pw_") or k.endswith("_0")},
               clusters_per_class=[int(len(np.unique(np.concatenate([ids[k][Q2.cls_of(Pt.k[k]["n"]) == j] for k in kk])))) for j in range(NC)])
    path = E.RES / f"rt_ph35_{ORIGIN}_{SP}.json"
    path.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print(ORIGIN, SP, f"done {time.time() - t0:.0f}s ->", path.name, flush=True)


if __name__ == "__main__":
    main()
