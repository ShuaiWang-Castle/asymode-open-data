"""Restoration field (notes/RESTORATION_FIELD_SCOPE_20261210_ZH.md). Public panel D only.

  python restoration_field.py rf1   is the restoration speed that weather and size do not explain shared within storms,
                                    and do the counties that peak first predict the ones that peak later? (descriptive)
  python restoration_field.py rf2   online update of the restoration rate of hostF at origin +48 h (only if RF1 passes)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from geo_evidence import fold_of_unit
from probe import EVENT_PARAMS, EVENT_ROUNDS, FEAT, OUT, RES, ROOT, load_static
from restore_capacity import base

DBINS = np.array([0, 50, 150, 300, 600, 1e9])
DLAB = ["0-50", "50-150", "150-300", "300-600", ">600"]
B, SEED = 2000, 20261210


def coords(fips):
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    return np.radians([pos[f][0] for f in fips]), np.radians([pos[f][1] for f in fips])


def dist(la1, lo1, la2, lo2):
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la1[:, None] - la2[None, :]) / 2) ** 2
                                          + np.cos(la1[:, None]) * np.cos(la2[None, :]) * np.sin((lo1[:, None] - lo2[None, :]) / 2) ** 2))


def speed_units():
    """Units of RF1 and their restoration speed s = logit(0.01 + 0.98 min(A24, 1)), with the features of versions a and b."""
    s, y, m, w, reg, peak, tpk, ok = base(); n = len(y); a = np.arange(n)
    sel = ok & (peak >= .02) & np.array([m[u, t + 1:min(t + 25, 144)].sum() >= 12 for u, t in zip(a, tpk)])
    ix = np.where(sel)[0]
    a24 = np.clip(np.array([(m[u, t + 1:t + 25] * y[u, t + 1:t + 25]).sum() / m[u, t + 1:t + 25].sum() for u, t in zip(ix, tpk[ix])]) / peak[ix], 0, 1.5)
    q = 0.01 + 0.98 * np.minimum(a24, 1.0); sv = np.log(q / (1 - q))
    Wh = np.load(OUT / "Wh.npy"); wc = list(s["Whcols"].astype(str))
    post = []
    for u, t in zip(ix, tpk[ix]):
        seg = Wh[u, t:t + 25]
        post.append([seg[:, wc.index("gust")].max(), seg[:, wc.index("wind_speed")].max(), seg[:, wc.index("gust_excess_energy")].max(),
                     seg[:, wc.index("precip")].sum(), seg[:, wc.index("snowfall")].sum(), seg[:, wc.index("t2m_c")].min()])
    regs = sorted(set(reg)); R1 = (reg[ix][:, None] == np.array(regs)[None, :]).astype(np.float32)
    XA = np.column_stack([np.log(peak[ix]), tpk[ix], R1, np.array(post, np.float32)]).astype(np.float32)
    z = np.load(FEAT, allow_pickle=False); zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    assert np.array_equal(zb["fips"].astype(str), z["fips"].astype(str))
    rings = np.nan_to_num(zb["rings"][ix, c0 + tpk[ix], :].astype(np.float32))           # burden at the peak hour (window index tpk)
    XB = np.column_stack([XA, rings]).astype(np.float32)
    return dict(s=s, ix=ix, sv=sv, a24=a24, XA=XA, XB=XB, tpk=tpk[ix], w=w[ix], reg=reg[ix], sysv=s["system"].astype(str)[ix],
                fips=z["fips"].astype(str)[ix], fold=fold_of_unit(n)[ix], peak=peak[ix])


def crossfit(X, t, w, f):
    import lightgbm as lgb
    P = np.empty(len(t))
    for k in range(1, 6):
        P[f == k] = lgb.train(dict(EVENT_PARAMS, verbose=-1), lgb.Dataset(X[f != k], t[f != k], weight=w[f != k]), EVENT_ROUNDS).predict(X[f == k])
    return P


def rf1() -> None:
    U = speed_units(); ix, sv, w, reg, sysv, tpk = U["ix"], U["sv"], U["w"], U["reg"], U["sysv"], U["tpk"]
    la, lo = coords(U["fips"]); nU = len(ix)
    systems = np.unique(sysv); sidx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[sidx[q][0]] for q in systems}
    rng = np.random.default_rng(SEED)
    by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(B)]
    out = {"units": int(nU), "storms": int(len(systems)), "by_regime": {r: int((reg == r).sum()) for r in sorted(set(reg))}}
    for ver, X in (("a", U["XA"]), ("b", U["XB"])):
        P = crossfit(X, sv, w, U["fold"]); e = sv - P
        r2 = float(1 - np.average((sv - P) ** 2, weights=w) / np.average((sv - np.average(sv, weights=w)) ** 2, weights=w))
        for r in set(reg):                                                     # remove regime mean residuals (cross-fitting bias)
            e[reg == r] -= np.average(e[reg == r], weights=w[reg == r])
        res = {"oof_r2": r2}
        # 1. correlogram: within-storm pairs vs different storms of the same regime; same county in different storms
        G = len(systems); nb = len(DLAB)
        SPw, CNw = np.zeros((G, nb)), np.zeros((G, nb)); SPx, CNx = np.zeros((G, G, nb)), np.zeros((G, G, nb))
        SPc, CNc = np.zeros((G, G)), np.zeros((G, G)); SS, NN = np.zeros(G), np.zeros(G)
        for a_, qa in enumerate(systems):
            ia = sidx[qa]; SS[a_] = (e[ia] ** 2).sum(); NN[a_] = len(ia)
            for b_, qb in enumerate(systems):
                if b_ < a_:
                    continue
                ib = sidx[qb]; D = dist(la[ia], lo[ia], la[ib], lo[ib]); PR = e[ia][:, None] * e[ib][None, :]
                if a_ == b_:
                    iu = np.triu_indices(len(ia), 1); d, pr = D[iu], PR[iu]; bd = np.digitize(d, DBINS) - 1
                    np.add.at(SPw[a_], bd, pr); np.add.at(CNw[a_], bd, 1)
                    continue
                same = U["fips"][ia][:, None] == U["fips"][ib][None, :]
                SPc[a_, b_] = SPc[b_, a_] = PR[same].sum(); CNc[a_, b_] = CNc[b_, a_] = same.sum()
                if sreg[qa] == sreg[qb]:
                    bd = np.digitize(D.ravel(), DBINS) - 1; sp, cn = np.zeros(nb), np.zeros(nb)
                    np.add.at(sp, bd, PR.ravel()); np.add.at(cn, bd, 1)
                    SPx[a_, b_] = SPx[b_, a_] = sp; CNx[a_, b_] = CNx[b_, a_] = cn

        def corr_draw(c):
            var = (c @ SS) / (c @ NN)
            wi = (c @ SPw) / np.maximum(c @ CNw, 1) / var
            xa = np.einsum("a,abk,b->k", c, SPx, c) / np.maximum(np.einsum("a,abk,b->k", c, CNx, c), 1) / var
            cc = (c @ SPc @ c) / max(c @ CNc @ c, 1) / var
            return wi, xa, cc
        c1 = np.ones(G); wi0, xa0, cc0 = corr_draw(c1)
        bs = [corr_draw(np.bincount(d_, minlength=G).astype(float)) for d_ in draws]
        BW, BX, BC = np.array([b[0] for b in bs]), np.array([b[1] for b in bs]), np.array([b[2] for b in bs])
        q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]  # noqa: E731
        res["correlogram"] = {DLAB[k]: dict(within_storm=float(wi0[k]), within_ci95=q(BW[:, k]), within_pairs=int(CNw.sum(0)[k]),
                                            other_storm_same_regime=float(xa0[k]), other_ci95=q(BX[:, k]), other_pairs=int(CNx.sum((0, 1))[k] / 2),
                                            difference_ci95=q(BW[:, k] - BX[:, k])) for k in range(nb)}
        res["same_county_other_storm"] = dict(corr=float(cc0), ci95=q(BC), pairs=int(CNc.sum() / 2))

        # 2. ICC (one-way random effects, ANOVA estimator)
        def icc(c):
            ng = np.repeat(NN, c.astype(int)); sg = np.repeat(np.array([e[sidx[q_]].sum() for q_ in systems]), c.astype(int))
            s2 = np.repeat(SS, c.astype(int)); N_, G_ = ng.sum(), len(ng); mu = sg.sum() / N_
            msb = ((sg / ng - mu) ** 2 * ng).sum() / (G_ - 1); msw = (s2 - sg ** 2 / ng).sum() / (N_ - G_)
            n0 = (N_ - (ng ** 2).sum() / N_) / (G_ - 1); sb = max((msb - msw) / n0, 0.0)
            return sb / (sb + msw)
        res["icc_storm"] = dict(point=float(icc(c1)), ci95=q(np.array([icc(np.bincount(d_, minlength=G).astype(float)) for d_ in draws[:500]])))

        # 3. earlier vs later counties of the same storm (by peak hour)
        elig = [si for si, q_ in enumerate(systems) if len(sidx[q_]) >= 8]

        def halves(order):
            E, L, PAIRS = np.full(G, np.nan), np.full(G, np.nan), {}
            for si in elig:
                ii = sidx[systems[si]]; o = order(ii); early, late = np.array_split(o, 2)
                E[si] = np.average(e[ii][early], weights=w[ii][early]); L[si] = np.average(e[ii][late], weights=w[ii][late])
                D = dist(la[ii][late], lo[ii][late], la[ii][early], lo[ii][early]); K = np.exp(-D / 150.0) * (D <= 300)
                okk = (D <= 300).sum(1) >= 2
                zhat = (K @ e[ii][early]) / np.maximum(K.sum(1), 1e-12)
                PAIRS[si] = (zhat[okk], e[ii][late][okk])
            return E, L, PAIRS

        def regcorr(E, L, sel):
            sel = np.array([s_ for s_ in sel if s_ in set(elig)])
            e_, l_ = E[sel].copy(), L[sel].copy(); rs = np.array([sreg[systems[i]] for i in sel])
            for rg in np.unique(rs):
                e_[rs == rg] -= e_[rs == rg].mean(); l_[rs == rg] -= l_[rs == rg].mean()
            return float(np.corrcoef(e_, l_)[0, 1])

        def localcorr(PAIRS, sel):
            zz = np.concatenate([PAIRS[s_][0] for s_ in sel if s_ in PAIRS]); ee = np.concatenate([PAIRS[s_][1] for s_ in sel if s_ in PAIRS])
            return float(np.corrcoef(zz, ee)[0, 1]), int(len(zz))
        Et, Lt, Pt = halves(lambda ii: np.argsort(tpk[ii], kind="stable"))
        rnd = [halves(lambda ii: rng.permutation(len(ii))) for _ in range(200)]
        allsel = np.arange(G)
        ct = regcorr(Et, Lt, allsel); cr = float(np.mean([regcorr(E_, L_, allsel) for E_, L_, _ in rnd]))
        lt, nl = localcorr(Pt, allsel); lr = float(np.mean([localcorr(P_, allsel)[0] for _, _, P_ in rnd]))
        bt, br, blt, blr = [], [], [], []
        for d_ in draws:
            bt.append(regcorr(Et, Lt, d_)); br.append(np.mean([regcorr(E_, L_, d_) for E_, L_, _ in rnd[:20]]))
            blt.append(localcorr(Pt, d_)[0]); blr.append(np.mean([localcorr(P_, d_)[0] for _, _, P_ in rnd[:20]]))
        bt, br, blt, blr = map(np.array, (bt, br, blt, blr))
        gap = [float(np.median(tpk[sidx[systems[si]]][np.argsort(tpk[sidx[systems[si]]])][len(sidx[systems[si]]) // 2:]) -
                     np.median(tpk[sidx[systems[si]]][np.argsort(tpk[sidx[systems[si]]])][:len(sidx[systems[si]]) // 2])) for si in elig]
        res["early_late"] = dict(storms=len(elig), median_peak_gap_h=float(np.median(gap)),
                                 storm_level=dict(time_ordered=[ct, *q(bt)], random_split=[cr, *q(br)], difference=[ct - cr, *q(bt - br)]),
                                 local=dict(time_ordered=[lt, *q(blt)], late_units=nl, random_split=[lr, *q(blr)], difference=[lt - lr, *q(blt - blr)]))
        out[f"version_{ver}"] = res
        el = res["early_late"]
        print(f"== version {ver}: OOF R2 {r2:.3f} | ICC {res['icc_storm']['point']:.3f} {np.round(res['icc_storm']['ci95'], 3)} | same county other storm "
              f"{res['same_county_other_storm']['corr']:+.3f} {np.round(res['same_county_other_storm']['ci95'], 3)} n{res['same_county_other_storm']['pairs']}", flush=True)
        for k, v in res["correlogram"].items():
            print(f"   {k:>8} km: within {v['within_storm']:+.3f} [{v['within_ci95'][0]:+.3f},{v['within_ci95'][1]:+.3f}] n{v['within_pairs']} | other storm "
                  f"{v['other_storm_same_regime']:+.3f} [{v['other_ci95'][0]:+.3f},{v['other_ci95'][1]:+.3f}] | diff [{v['difference_ci95'][0]:+.3f},{v['difference_ci95'][1]:+.3f}]")
        print(f"   early->late ({el['storms']} storms, median gap {el['median_peak_gap_h']:.0f} h): storm level {el['storm_level']['time_ordered'][0]:+.3f} "
              f"[{el['storm_level']['time_ordered'][1]:+.3f},{el['storm_level']['time_ordered'][2]:+.3f}] (random {el['storm_level']['random_split'][0]:+.3f}) | local "
              f"{el['local']['time_ordered'][0]:+.3f} [{el['local']['time_ordered'][1]:+.3f},{el['local']['time_ordered'][2]:+.3f}] n{el['local']['late_units']} "
              f"(random {el['local']['random_split'][0]:+.3f})", flush=True)
    b_ = out["version_b"]["early_late"]; a_ = out["version_a"]["early_late"]
    passb = b_["storm_level"]["time_ordered"][1] > 0 and b_["local"]["time_ordered"][0] >= .15 and b_["local"]["time_ordered"][1] > 0
    passa = a_["storm_level"]["time_ordered"][1] > 0 and a_["local"]["time_ordered"][0] >= .15 and a_["local"]["time_ordered"][1] > 0
    out["verdict"] = "learnable online (run RF2)" if passb else ("shared part = regional burden (no RF2)" if passa else "closed")
    print("verdict:", out["verdict"])
    (RES / "restoration_field_rf1.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"rf1": rf1}[sys.argv[1]]()
