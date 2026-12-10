"""D8a (notes/PROBLEM_DISCOVERY_SCOPE_20261209_ZH.md): does the storm field persist over a storm's life (learnable online)?
Time of each county-event = hour of the host's largest damage rate (pre-storm, weather-driven)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from geo_evidence import fold_of_unit
from probe import FEAT, OUT, RES, ROOT, load_static
from score_dose import collect


def main() -> None:
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    w, reg, sysv, peak = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(peak); fips = z["fips"].astype(str); fold = fold_of_unit(n)
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sys_reg = {q: reg[idx[q][0]] for q in systems}
    P = collect("v1_host_s0", n)[0]; score = np.log(np.clip(P.max(1), 0, None) + 1e-3); lp = np.log(np.clip(peak, 0, None) + 1e-3)
    hp = np.load(OUT / "host_parts_v1_host_s0.npz"); assert np.allclose(hp["P"], P, equal_nan=True)
    th = np.nanargmax(hp["u"], 1).astype(float)
    rng = np.random.default_rng(20261211)
    by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sys_reg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    out = {}
    # ---- D8a-1: centred residual correlation by distance x time separation
    r = lp - score; rc = r.copy()
    for q in systems:
        ii = idx[q]; rc[ii] = r[ii] - np.average(r[ii], weights=w[ii])
    de, te = np.array([0, 50, 100, 200, 400.]), np.array([0, 6, 12, 24, 48, 1e9])
    nd, nt = len(de) - 1, len(te) - 1
    SP, CNT = np.zeros((len(systems), nd, nt)), np.zeros((len(systems), nd, nt)); SS, NN = np.zeros(len(systems)), np.zeros(len(systems))
    for si, q in enumerate(systems):
        ii = idx[q]; iu = np.triu_indices(len(ii), 1)
        d = (2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[ii][:, None] - la[ii][None, :]) / 2) ** 2 + np.cos(la[ii][:, None]) * np.cos(la[ii][None, :]) * np.sin((lo[ii][:, None] - lo[ii][None, :]) / 2) ** 2)))[iu]
        dt = np.abs(th[ii][:, None] - th[ii][None, :])[iu]; prod = (rc[ii][:, None] * rc[ii][None, :])[iu]
        bd, bt = np.digitize(d, de) - 1, np.digitize(dt, te) - 1; ok = (bd >= 0) & (bd < nd)
        np.add.at(SP[si], (bd[ok], bt[ok]), prod[ok]); np.add.at(CNT[si], (bd[ok], bt[ok]), 1)
        SS[si] = (rc[ii] ** 2).sum(); NN[si] = len(ii)
    corr = SP.sum(0) / np.maximum(CNT.sum(0), 1) / (SS.sum() / NN.sum())
    bs = np.array([SP[d_].sum(0) / np.maximum(CNT[d_].sum(0), 1) / (SS[d_].sum() / NN[d_].sum()) for d_ in draws])
    tl = ["0-6h", "6-12h", "12-24h", "24-48h", ">48h"]
    out["D8a1"] = {f"{int(de[a])}-{int(de[a + 1])}km": {tl[b]: dict(corr=float(corr[a, b]), ci95=[float(np.quantile(bs[:, a, b], .025)), float(np.quantile(bs[:, a, b], .975))], pairs=int(CNT.sum(0)[a, b]))
                                                     for b in range(nt)} for a in range(nd)}
    # 0-100 km pooled, by time separation
    sp2, c2 = SP[:, :2].sum(1), CNT[:, :2].sum(1)
    c0100 = sp2.sum(0) / np.maximum(c2.sum(0), 1) / (SS.sum() / NN.sum())
    b0100 = np.array([sp2[d_].sum(0) / np.maximum(c2[d_].sum(0), 1) / (SS[d_].sum() / NN[d_].sum()) for d_ in draws])
    out["D8a1"]["0-100km"] = {tl[b]: dict(corr=float(c0100[b]), ci95=[float(np.quantile(b0100[:, b], .025)), float(np.quantile(b0100[:, b], .975))], pairs=int(c2.sum(0)[b])) for b in range(nt)}
    # ---- D8a-2: storm-wide anomaly, earlier vs later counties
    res = np.empty(n)
    for k in range(1, 6):
        for rg in np.unique(reg):
            tr, te_ = (fold != k) & (reg == rg), (fold == k) & (reg == rg)
            if te_.any():
                A = np.c_[np.ones(tr.sum()), score[tr]]; W = w[tr]
                beta = np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * lp[tr]))
                res[te_] = lp[te_] - (beta[0] + beta[1] * score[te_])

    def halves(order_fn, parts):
        E, L = np.zeros(len(systems)), np.zeros(len(systems))
        for si, q in enumerate(systems):
            ii = idx[q]; o = order_fn(ii); cut = np.array_split(o, parts)
            E[si] = np.average(res[ii][cut[0]], weights=w[ii][cut[0]]); L[si] = np.average(res[ii][cut[-1]], weights=w[ii][cut[-1]])
        return E, L

    def regcorr(E, L, sel):
        e, l_ = E[sel].copy(), L[sel].copy()          # remove regime means (regimes differ in bias)
        rs = np.array([sys_reg[systems[i]] for i in sel])
        for rg in np.unique(rs):
            e[rs == rg] -= e[rs == rg].mean(); l_[rs == rg] -= l_[rs == rg].mean()
        return float(np.corrcoef(e, l_)[0, 1])
    allsel = np.arange(len(systems))
    for parts in (2, 3):
        Et, Lt = halves(lambda ii: np.argsort(th[ii], kind="stable"), parts)
        rnd = [halves(lambda ii: rng.permutation(len(ii)), parts) for _ in range(200)]
        ct = regcorr(Et, Lt, allsel); cr = float(np.mean([regcorr(E_, L_, allsel) for E_, L_ in rnd]))
        bt_, br_ = [], []
        for d_ in draws:
            bt_.append(regcorr(Et, Lt, d_)); br_.append(np.mean([regcorr(E_, L_, d_) for E_, L_ in rnd[:20]]))
        bt_, br_ = np.array(bt_), np.array(br_)
        out[f"D8a2_parts{parts}"] = dict(time_ordered=[ct, float(np.quantile(bt_, .025)), float(np.quantile(bt_, .975))],
                                         random_split=[cr, float(np.quantile(br_, .025)), float(np.quantile(br_, .975))],
                                         difference=[ct - cr, float(np.quantile(bt_ - br_, .025)), float(np.quantile(bt_ - br_, .975))],
                                         median_time_gap_h=float(np.median([np.median(th[idx[q]][np.argsort(th[idx[q]])][-(len(idx[q]) // parts):]) - np.median(th[idx[q]][np.argsort(th[idx[q]])][:len(idx[q]) // parts]) for q in systems])))
        out[f"D8a2_parts{parts}"]["by_regime_time_ordered"] = {rg: regcorr(Et, Lt, np.array(v)) for rg, v in by_reg.items()}
    (RES / "problem_discovery_d8a.json").write_text(json.dumps(out, indent=1) + "\n")
    print("D8a-1 centred residual correlation, rows distance, columns host-time separation")
    for dk, row in out["D8a1"].items():
        print(f"  {dk:>10}: " + " | ".join(f"{t_} {v['corr']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] n{v['pairs']}" for t_, v in row.items()))
    for parts in (2, 3):
        x = out[f"D8a2_parts{parts}"]
        print(f"D8a-2 parts={parts}: time-ordered {x['time_ordered'][0]:+.3f} [{x['time_ordered'][1]:+.3f}, {x['time_ordered'][2]:+.3f}] | random {x['random_split'][0]:+.3f} "
              f"| diff {x['difference'][0]:+.3f} [{x['difference'][1]:+.3f}, {x['difference'][2]:+.3f}] | median gap {x['median_time_gap_h']:.0f} h | by regime", {k: round(v, 2) for k, v in x["by_regime_time_ordered"].items()})


if __name__ == "__main__":
    main()
