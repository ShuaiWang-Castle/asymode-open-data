"""Post hoc PH33 (notes/SCC_20261220_ZH.md, registered 2026-12-20 04:54 before running; descriptive, changes no verdict).
Design-effect decomposition by aggregate size and closed-form correlogram variants, both origins and periods.
Seed-0 county spreads are recomputed exactly as the stored arrays were built (checked against the stored DE of seed 0); per
aggregate: |A|, n_eff = (sum s)^2 / sum s^2, floor term b (n_eff - 1), local term a L_A with L_A = sum_{c != c'} s s' e^{-d/l} / sum s^2,
under the training correlogram and under the test-period refit (uses test outcomes; descriptive).
Closed-form variants (DEC form, factor from training 2-degree regions, seed-0 spreads for every seed): DEC0 (reference), DEC-flr
(a = 0), DEC-loc (b = 0), EXC (Kish/ICC: 1 + rho_bar (n_eff - 1), rho_bar = mean normal-score product over all training same-storm
pairs), DEC-orc (test-period refit; an upper bound, not a method). Also same-storm pair correlations beyond 300 km (train and test).
  python rt_ph33.py [hindcast|daily] [J4|J11]   -> results/v1/info_ceiling/rt_ph33_{origin}_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402

E = P3.E
SEEDS = tuple(range(10))
EDGES = np.asarray((10, 20, 50))
NC = 4
AL = 0.10
LR_EDGES = np.r_[300, 450, 600, 800, 1000, 1500, 1e9]
VARS = ("DEC0", "DECflr", "DECloc", "EXC", "DECorc")


def cls_of(n):
    return np.searchsorted(EDGES, n, side="right")


def pair_stats(groups_rows, z, xyz, near_edges):
    """Over storms: near-bin sums (for the correlogram check), all-pair sums (ICC) and long-range bins of normal-score products."""
    zm, zv = np.nanmean(z), np.nanvar(z); nb = len(near_edges) - 1; NUM, CNT = np.zeros(nb), np.zeros(nb)
    nl = len(LR_EDGES) - 1; numL, cntL = np.zeros(nl), np.zeros(nl); s_all, c_all = 0.0, 0
    for idx in groups_rows:
        if len(idx) < 2:
            continue
        zz = z[idx] - zm; xx = xyz[idx]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1); iu = np.triu_indices(len(idx), 1)
        pr = (zz[:, None] * zz[None, :])[iu] / zv; dd = d[iu]
        b = np.digitize(dd, near_edges) - 1; ok = (b >= 0) & (b < nb); NUM += np.bincount(b[ok], pr[ok], minlength=nb); CNT += np.bincount(b[ok], minlength=nb)
        bl = np.digitize(dd, LR_EDGES) - 1; okl = (bl >= 0) & (bl < nl); numL += np.bincount(bl[okl], pr[okl], minlength=nl); cntL += np.bincount(bl[okl], minlength=nl)
        s_all += float(pr.sum()); c_all += len(pr)
    return dict(NUM=NUM, CNT=CNT, icc=s_all / max(c_all, 1), lr_corr=(numL / np.maximum(cntL, 1)).tolist(), lr_pairs=cntL.tolist(), pairs_all=c_all)


def agg_stats(G, rows, X, xyz_all, ells, kinds=None):
    sig = X.std(1); out = {}
    for kind, (mem, sto) in G.items():
        if (kinds and kind not in kinds) or not len(mem):
            continue
        ne = np.ones(len(mem)); L = {k: np.zeros(len(mem)) for k in ells}
        for gi, m in enumerate(mem):
            sm = sig[m]; den = float((sm ** 2).sum())
            if den <= 0:
                continue
            ne[gi] = float(sm.sum() ** 2 / den); xx = xyz_all[rows[m]]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1)
            for k, l in ells.items():
                K = np.exp(-d / l); np.fill_diagonal(K, 0.0); L[k][gi] = float(sm @ K @ sm / den)
        out[kind] = dict(n=np.array([len(m) for m in mem]), neff=ne, L=L)
    return out


def variants(st, cg, orc, icc):
    a, l, b = cg["a"], cg["l"], cg["b"]; ne, L = st["neff"], st["L"]
    return {"DEC0": 1 + b * (ne - 1) + a * L["train"], "DECflr": 1 + b * (ne - 1), "DECloc": 1 + a * L["train"], "EXC": 1 + icc * (ne - 1),
            "DECorc": 1 + orc["b"] * (ne - 1) + orc["a"] * L["orc"]}


def de_score(d, sd, DE):
    lo, hi = E.AL[AL]; Q = d["q"]["IND"][sd]; md, l_, h_ = Q[:, E.MDI], Q[:, lo], Q[:, hi]; y = d["y"]; sc = np.sqrt(DE)
    return np.maximum((md - y) / np.maximum((md - l_) * sc, 1e-12), (y - md) / np.maximum((h_ - md) * sc, 1e-12))


def de_interval(d, sd, DE, f):
    lo, hi = E.AL[AL]; Q = d["q"]["IND"][sd]; md, l_, h_ = Q[:, E.MDI], Q[:, lo], Q[:, hi]; sc = np.sqrt(DE)
    return md - f * sc * (md - l_), md + f * sc * (h_ - md)


def evaluate(Pt, Ptr, DEt, DEc, CL, ids):
    import scc
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; acc = {}
    for v in VARS:
        a = {k: [np.zeros(len(Pt.k[k]["y"])), np.zeros(len(Pt.k[k]["y"]))] for k in kinds}
        for sd in SEEDS:
            f = scc.conformal_q(de_score(Ptr.k["cell2"], sd, DEc[v]), AL)
            for k in kinds:
                l_, h_ = de_interval(Pt.k[k], sd, DEt[k][v], f); y = Pt.k[k]["y"]
                a[k][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); a[k][1] += E.winkler(l_, h_, y, AL) / len(SEEDS)
        acc[v] = a
    a = {k: [np.zeros(len(Pt.k[k]["y"])), np.zeros(len(Pt.k[k]["y"]))] for k in kinds}
    for sd in SEEDS:                                            # IND, for the implied design effect per class
        lo, hi = E.AL[AL]
        for k in kinds:
            Q = Pt.k[k]["q"]["IND"][sd]; y = Pt.k[k]["y"]; a[k][0] += ((Q[:, lo] <= y) & (y <= Q[:, hi])) / len(SEEDS)
    acc["IND"] = a
    cls = {k: cls_of(Pt.k[k]["n"]) for k in kinds}; tk = [k for k in kinds if k != "cell2"]; st = {}
    for m, a in acc.items():
        bs, ps = [], []
        for j in range(NC):
            S = np.zeros(len(CL.U)); Cn = np.zeros(len(CL.U))
            for k in kinds:
                msk = cls[k] == j
                if msk.any():
                    S += np.bincount(CL.ix[k][msk], a[k][0][msk], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
            den = CL.W @ Cn; bs.append((CL.W @ S) / np.where(den > 0, den, np.nan)); ps.append(S.sum() / max(Cn.sum(), 1))
        bs = np.stack(bs); te_b = np.nanmean(np.stack([np.abs(CL.mean_boot(k, a[k][0])[0] - 0.90) for k in tk]), 0)
        st[m] = dict(bs=bs, ps=ps, size=(np.nanmean(np.abs(bs - 0.90), 0), float(np.mean(np.abs(np.array(ps) - 0.90)))),
                     te=(te_b, float(np.mean([abs(a[k][0].mean() - 0.90) for k in tk]))))
    out = {}
    for m, s in st.items():
        r0 = st["DEC0"]
        out[m] = dict(class_cov=[P3.ci(s["bs"][j], s["ps"][j]) for j in range(NC)], size_TE=P3.ci(*s["size"]), TE=P3.ci(*s["te"]),
                      size_TE_minus_DEC0=P3.ci(s["size"][0] - r0["size"][0], s["size"][1] - r0["size"][1]),
                      ge50_minus_DEC0=P3.ci(s["bs"][NC - 1] - r0["bs"][NC - 1], s["ps"][NC - 1] - r0["ps"][NC - 1]))
    out["_clusters_per_class"] = [int(len(np.unique(np.concatenate([ids[k][cls[k] == j] for k in kinds])))) for j in range(NC)]
    out["_n_per_class"] = [int(sum(int((cls[k] == j).sum()) for k in kinds)) for j in range(NC)]
    out["_implied_DE_per_class"] = [float(P3.de_imp(np.array([st["IND"]["ps"][j]]))[0]) for j in range(NC)]
    return out


def decomposition(Pt, stats_te, cg, orc):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"]) and k in stats_te]; rows = []
    for j in range(NC):
        n, ne, fl, lo, flo, loo = [], [], [], [], [], []
        for k in kinds:
            s = stats_te[k]; m = cls_of(s["n"]) == j
            n.append(s["n"][m]); ne.append(s["neff"][m]); fl.append(cg["b"] * (s["neff"][m] - 1)); lo.append(cg["a"] * s["L"]["train"][m])
            flo.append(orc["b"] * (s["neff"][m] - 1)); loo.append(orc["a"] * s["L"]["orc"][m])
        n, ne, fl, lo, flo, loo = (np.concatenate(x) for x in (n, ne, fl, lo, flo, loo))
        rows.append(dict(n_aggs=int(len(n)), mean_size=float(n.mean()), mean_neff=float(ne.mean()), floor_term=float(fl.mean()), local_term=float(lo.mean()),
                         DE_train=float((1 + fl + lo).mean()), floor_share=float(fl.sum() / max((fl + lo).sum(), 1e-12)),
                         floor_term_orc=float(flo.mean()), local_term_orc=float(loo.mean()), DE_orc=float((1 + flo + loo).mean())))
    return rows


def check_de(stats, Zs, per, cg):
    worst = 0.0
    for k, s in stats.items():
        de = 1 + cg["b"] * (s["neff"] - 1) + cg["a"] * s["L"]["train"]; ref = Zs[f"{per}|{k}|DE|s0"]
        worst = max(worst, float(np.max(np.abs(de - ref) / np.maximum(ref, 1e-9))))
    return worst


# ------------------------------------------------------------------------------------------------------------ origins
def run_hindcast(sp):
    import scc
    import scc_ext as SX
    R, _ = SX.rows_b(sp, 0, False); M = SX.meta_rows(sp, R); stock = R["stock"]; J = [R["lags"].index(x) for x in SX.EVAL]
    fl = R["fold"]; Y4 = R["Y"][:, J]; xyz = R["xyz"]; TEST = SX.jh.TEST
    meta = json.loads((E.PARTS / f"PHX_{sp}_meta.json").read_text()); cg = meta["correlogram"]; orc = meta["test_refit"]
    trc = np.flatnonzero((fl < TEST) & np.isfinite(Y4).all(1))
    A = scc.analog_sets(R, trc, fl < TEST, fold_excl=True); Arow = np.full((len(R["g"]), scc.K_AN), -1); Arow[trc] = A
    obs = scc.WTS[0] + (Y4 * np.array(scc.WTS[1:])).sum(1); rng = np.random.default_rng(SX.SEED + 9); zrows, zval = [], []
    for s in np.unique(R["g"][trc]):
        rs_ = trc[R["g"][trc] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_))
        zrows.append(rs_); zval.append(ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW)))
    zr = np.concatenate(zrows); zfull = np.full(len(R["g"]), np.nan); zfull[zr] = np.concatenate(zval)
    groups_tr = [r_ for r_ in zrows]; ps = pair_stats(groups_tr, zfull, xyz, SX.s3.EDGES)
    a_, l_, b_ = SX.corr_fit(ps["NUM"], ps["CNT"]); assert abs(a_ - cg["a"]) < 1e-6 and abs(l_ - cg["l"]) < 1e-4 and abs(b_ - cg["b"]) < 1e-6, (a_, l_, b_, cg)
    A2, P4, Y4a = SX.jan.analog_sets(R)
    te = np.flatnonzero(fl == TEST); pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te))
    use = np.unique(R["g"][te]); te_u = te[np.isin(R["g"][te], use)]; obs4 = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs4[te_u]).all(1)]
    yv = SX.WTS[0] * stock[v] + (obs4[v] * np.array(SX.WTS[1:])).sum(1)
    tr = np.flatnonzero((fl < TEST) & np.isfinite(Y4).all(1) & (Arow[:, 0] >= 0))
    Gte, Gtr = SX.build_groups(R, v, M), SX.build_groups(R, tr, M)
    E0 = SX.jan.an_draws(R, A2, P4, Y4a, te, pos, 0, use); Xte = SX.wl_from(R, v, stock[v], E0[pos[v]], J)
    gtr = R["g"][tr]; Dtr = np.empty((len(tr), SX.MDRAW), np.int64)
    for s in np.unique(gtr):
        m = np.flatnonzero(gtr == s); Dtr[m] = scc.ind_draws(Arow[tr[m]], s, 0, len(m))
    Xtr = stock[tr][:, None] * scc.wfrac(Y4[Dtr])
    r2 = np.random.default_rng(SX.SEED + 93); pit = (Xte < yv[:, None]).mean(1) + (Xte == yv[:, None]).mean(1) * r2.random(len(yv))
    zt = np.full(len(R["g"]), np.nan); zt[v] = ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW))
    gv = R["g"][v]; pst = pair_stats([v[gv == s] for s in np.unique(gv)], zt, xyz, SX.s3.EDGES)
    ells = {"train": cg["l"], "orc": orc["l"]}
    st_te = agg_stats(Gte, v, Xte, xyz, ells); st_tr = agg_stats(Gtr, tr, Xtr, xyz, ells, kinds=("cell2",))
    return dict(cg=cg, orc=orc, st_te=st_te, st_tr=st_tr, pairs_train=ps, pairs_test=pst, fn="PHX")


def run_daily(sp):
    import rt_c3 as RC
    R, _ = RC.load(); Zg = np.load(RC.GBM); P4 = Zg[f"{sp}_pred"]; fold = Zg[f"{sp}_fold"]; tr, te = RC.masks(R, sp)
    wobs = RC.WTS[0] + (np.clip(R[RC.RC].to_numpy(), 0, RC.RMAX) * RC.WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    xyz = RC.xyz_of(R.lat.to_numpy(), R.lon.to_numpy()); ci = R.ci.to_numpy(); sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy()
    trp, tep = np.flatnonzero(tr), np.flatnonzero(te)
    A_tr = RC.analogs(P4, tr, bcls, trp, fold, fold); A_te = RC.analogs(P4, tr, bcls, tep, np.full(len(R), -1), fold)
    X0 = RC.draws(A_tr, trp, sid, n, wobs, 0); z, _ = RC.pit_z(X0, y[trp], RC.SEED + 9); cg, _ = RC.correlogram(trp, z, xyz, ci, sid, fold)
    meta = json.loads((E.PARTS / f"RTX_{sp}_meta.json").read_text()); assert abs(meta["correlogram"]["a"] - cg["a"]) < 1e-9; orc = meta["test_refit"]
    zfull = np.full(len(R), np.nan); zfull[trp] = z
    ps = pair_stats([trp[sid[trp] == s] for s in np.unique(sid[trp])], zfull, xyz, RC.EDGES)
    Dtr, Dte = R.iloc[trp].reset_index(drop=True), R.iloc[tep].reset_index(drop=True)
    Gtr = RC.groups(Dtr, RC.territory_for(range(RC.SPLITS[sp][0][0], RC.SPLITS[sp][0][1] + 1)))
    Gte = RC.groups(Dte, RC.territory_for(range(RC.SPLITS[sp][1][0], RC.SPLITS[sp][1][1] + 1)))
    Xte = RC.draws(A_te, tep, sid, n, wobs, 0); zt_, _ = RC.pit_z(Xte, y[tep], RC.SEED + 93)
    zt = np.full(len(R), np.nan); zt[tep] = zt_; pst = pair_stats([tep[sid[tep] == s] for s in np.unique(sid[tep])], zt, xyz, RC.EDGES)
    ells = {"train": cg["l"], "orc": orc["l"]}
    st_te = agg_stats(Gte, tep, Xte, xyz, ells); st_tr = agg_stats(Gtr, trp, X0, xyz, ells, kinds=("cell2",))
    return dict(cg={k: cg[k] for k in "alb"}, orc=orc, st_te=st_te, st_tr=st_tr, pairs_train=ps, pairs_test=pst, fn="RTX")


def main():
    origin, sp = _ARGS[0], _ARGS[1]; t0 = time.time()
    B = run_hindcast(sp) if origin == "hindcast" else run_daily(sp)
    Zs = np.load(E.PARTS / f"{B['fn']}_{sp}.npz"); Pt, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
    worst_te = check_de(B["st_te"], Zs, "test", B["cg"]); worst_tr = check_de(B["st_tr"], Zs, "train", B["cg"])
    assert worst_te < 1e-5 and worst_tr < 1e-5, (worst_te, worst_tr)
    for k in B["st_te"]:
        assert np.array_equal(B["st_te"][k]["n"], Pt.k[k]["n"]), k
    icc = B["pairs_train"]["icc"]
    DEt = {k: variants(B["st_te"][k], B["cg"], B["orc"], icc) for k in B["st_te"]}; DEc = variants(B["st_tr"]["cell2"], B["cg"], B["orc"], icc)
    ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Zs[f"test|{k}|chain"] for k in Pt.k}
    CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2)
    out = dict(design="notes/SCC_20261220_ZH.md PH33 (registered 2026-12-20 04:54 before running)", origin=origin, split=sp,
               de_check_max_rel_err=dict(test=worst_te, train=worst_tr), correlogram=B["cg"], test_refit={k: B["orc"][k] for k in "alb"}, icc=icc,
               long_range=dict(edges=LR_EDGES.tolist(), train=B["pairs_train"]["lr_corr"], train_pairs=B["pairs_train"]["lr_pairs"],
                               test=B["pairs_test"]["lr_corr"], test_pairs=B["pairs_test"]["lr_pairs"], icc_test=B["pairs_test"]["icc"]),
               decomposition=decomposition(Pt, B["st_te"], B["cg"], B["orc"]), variants=evaluate(Pt, Ptr, DEt, DEc, CL, ids))
    path = E.RES / f"rt_ph33_{origin}_{sp}.json"
    path.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print(origin, sp, f"done {time.time() - t0:.0f}s ->", path.name, flush=True)


if __name__ == "__main__":
    main()
