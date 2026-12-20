"""PH18-PH20 (notes/SCC_20261220_ZH.md, registered before running; descriptive, no verdicts change) on the J30 real-time origin.
  PH18 modelled design effect (C3's correlogram) against the design effect implied by IND coverage, per kind; predicted C3 coverage
  PH19 oracle correlogram: test totals with the correlogram refitted on the test period (uses test outcomes; an upper bound, not a
       method), calibrated by within-period cross-fitting over event-chain halves; compared with C3 and CONF1 under the same scheme
  PH20 two simpler correlograms with prospective calibration: b fixed at 0 (two constants), and the storm-weighted training fit
Seeds 0-2.   python rt_ph.py   -> results/v1/info_ceiling/rt_ph.json (and nfc_parts/RTP_{split}.npz)
"""
from __future__ import annotations

import json
import sys

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import rt_c3 as RC  # noqa: E402
import rt_eval as RE  # noqa: E402

E = RE.E
SEEDS = (0, 1, 2)
OUT = E.RES / "rt_ph.json"
E.SPEC.update({"C3O": ("C3RO", "stretch"), "C30": ("C3R0", "stretch"), "C3S": ("C3RS", "stretch")})


def fit_b0(cg):
    corr, cnt = np.asarray(cg["corr"]), np.asarray(cg["pairs"])
    a, l = least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-RC.MID / p[1]) - corr), x0=[0.5, 80.0], bounds=([0, 1], [0.99, 2000])).x
    return dict(a=float(a), l=float(l), b=0.0)


def build(sp):
    R, _ = RC.load(); Z = np.load(RC.GBM); P4 = Z[f"{sp}_pred"]; fold = Z[f"{sp}_fold"]; tr, te = RC.masks(R, sp)
    wobs = RC.WTS[0] + (np.clip(R[RC.RC].to_numpy(), 0, RC.RMAX) * RC.WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    xyz = RC.xyz_of(R.lat.to_numpy(), R.lon.to_numpy()); ci = R.ci.to_numpy(); sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy()
    trp, tep = np.flatnonzero(tr), np.flatnonzero(te)
    A_tr = RC.analogs(P4, tr, bcls, trp, fold, fold); A_te = RC.analogs(P4, tr, bcls, tep, np.full(len(R), -1), fold)
    X0 = RC.draws(A_tr, trp, sid, n, wobs, 0); z, _ = RC.pit_z(X0, y[trp], RC.SEED + 9); cg, _ = RC.correlogram(trp, z, xyz, ci, sid, fold)
    meta = json.loads((RC.PARTS / f"RTX_{sp}_meta.json").read_text()); assert abs(meta["correlogram"]["a"] - cg["a"]) < 1e-9
    cgs = {"C3R": cg, "C3R0": fit_b0(cg), "C3RS": dict(cg["storm_weighted"]), "C3RO": {k: meta["test_refit"][k] for k in "alb"}}
    print(sp, {k: {kk: round(v[kk], 3) for kk in "alb"} for k, v in cgs.items()}, flush=True)
    Dtr, Dte = R.iloc[trp].reset_index(drop=True), R.iloc[tep].reset_index(drop=True)
    Gtr = RC.groups(Dtr, RC.territory_for(range(RC.SPLITS[sp][0][0], RC.SPLITS[sp][0][1] + 1)))
    Gte = RC.groups(Dte, RC.territory_for(range(RC.SPLITS[sp][1][0], RC.SPLITS[sp][1][1] + 1)))
    store = {}
    for sd in SEEDS:
        Xtr = X0 if sd == 0 else RC.draws(A_tr, trp, sid, n, wobs, sd); Xte = RC.draws(A_te, tep, sid, n, wobs, sd)
        for per, D_, X_, rows_, G_, variants in (("train", Dtr, Xtr, trp, Gtr, ("C3R", "C3R0", "C3RS")), ("test", Dte, Xte, tep, Gte, ("C3R", "C3R0", "C3RS", "C3RO"))):
            for v in variants:
                res = RC.period_totals(D_, X_, y[rows_], n[rows_], xyz[rows_], ci[rows_], G_, cgs[v], sd, methods=("IND", "C3R"))
                for kind, r in res.items():
                    for f_ in ("n", "storm", "y", "T0", "time", "year", "chain"):
                        store.setdefault(f"{per}|{kind}|{f_}", r[f_])
                    if v == "C3R":
                        store[f"{per}|{kind}|DE|s{sd}"] = r["DE"]; store[f"{per}|{kind}|q_IND|s{sd}"] = r["q_IND"]
                    else:
                        store[f"{per}|{kind}|DEv_{v}|s{sd}"] = r["DE"]
                    store[f"{per}|{kind}|q_{v}|s{sd}"] = r["q_C3R"]
        print(f"  {sp} seed {sd} done", flush=True)
    np.savez_compressed(RC.PARTS / f"RTP_{sp}.npz", **store)
    return {k: {kk: float(v[kk]) for kk in "alb"} for k, v in cgs.items()}


def acc_cov(Pt, Ptr, Z, methods, rule):
    acc = {m: {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()} for m in methods}
    for sd in SEEDS:
        hmap = RE.chain_halves(Z, Pt, sd) if rule == "crossfit" else None
        for m in methods:
            ints = E.crossfit(Pt, m, sd, 0.10, hmap) if rule == "crossfit" else E.prospective(Pt, Ptr, m, sd, 0.10)[0]
            for kind, (l_, h_) in ints.items():
                yy = Pt.k[kind]["y"]; acc[m][kind][0] += ((l_ <= yy) & (yy <= h_)) / len(SEEDS); acc[m][kind][1] += E.winkler(l_, h_, yy, 0.10) / len(SEEDS)
    return acc


def te(acc, Pt, m):
    ks = [k for k in Pt.k if k != "cell2" and len(Pt.k[k]["y"])]; return float(np.mean([abs(acc[m][k][0].mean() - 0.90) for k in ks]))


def ph18(sp, J):
    """Kind-level: modelled DE (seed mean of C3's correlogram DE), IND-implied DE, predicted C3 coverage at the prospective factor."""
    Z = np.load(E.PARTS / f"RTX_{sp}.npz"); Pt, Ptr = E.P(Z, "test", tuple(range(10))), E.P(Z, "train", tuple(range(10))); out = {}
    for al in (0.10, 0.20):
        zq = ndtri(1 - al / 2); f = float(np.mean([E.prospective(Pt, Ptr, "C3", sd, al)[1] for sd in range(10)])); rows = {}
        for k, d in Pt.k.items():
            if not len(d["y"]):
                continue
            dem = np.mean([d["DE"][sd] for sd in range(10)], axis=0); pi = J[sp]["describe"]["by_alpha"][str(al)]["IND"][k]["cov"]
            pc = J[sp]["describe"]["by_alpha"][str(al)]["C3"][k]["cov"]; dei = float((zq / ndtri((1 + pi) / 2)) ** 2) if pi < 1 else float("nan")
            rows[k] = dict(DE_mod_mean=float(dem.mean()), DE_mod_median=float(np.median(dem)), DE_imp=dei, r=float(dem.mean() / dei), cov_IND=pi, cov_C3=pc,
                           cov_C3_pred=float(np.mean(2 * ndtr(f * zq * np.sqrt(dem / dei)) - 1)))
        ks = [k for k in rows if np.isfinite(rows[k]["r"])]
        out[str(al)] = dict(factor=f, kinds=rows, spearman_covC3_r=float(spearmanr([rows[k]["cov_C3"] for k in ks], [rows[k]["r"] for k in ks])[0]),
                            mean_abs_pred_err=float(np.mean([abs(rows[k]["cov_C3"] - rows[k]["cov_C3_pred"]) for k in ks])))
    return out


def main():
    J = json.loads((E.RES / "rt_c3.json").read_text()); out = {"design": "notes/SCC_20261220_ZH.md, PH18-PH20 (post hoc, registered before running)"}
    for sp in ("J4", "J11"):
        r = {"PH18": ph18(sp, J)}; r["correlograms"] = build(sp)
        Z = np.load(E.PARTS / f"RTP_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS); CH = RE.Chains(Z, Pt)
        cf = acc_cov(Pt, Ptr, Z, ("CONF1", "C3", "C3O", "C30", "C3S"), "crossfit")
        pr = acc_cov(Pt, Ptr, Z, ("CONF1", "C3", "C30", "C3S"), "prospective")
        r["PH19_crossfit"] = {m: dict(TE=te(cf, Pt, m), cov={k: float(v[0].mean()) for k, v in cf[m].items() if len(v[0])}) for m in cf}
        r["PH20_prospective"] = {m: dict(TE=te(pr, Pt, m), cov={k: float(v[0].mean()) for k, v in pr[m].items() if len(v[0])}) for m in pr}
        gains = {}
        for m in ("C30", "C3S"):
            gains[m] = {}
            for k in Pt.k:
                if not len(Pt.k[k]["y"]):
                    continue
                sM, _ = CH.sums(k, pr[m][k][1]); sC, _ = CH.sums(k, pr["C3"][k][1]); sF, _ = CH.sums(k, pr["CONF1"][k][1])
                bC = 1 - (CH.W @ sM) / (CH.W @ sC); bF = 1 - (CH.W @ sM) / (CH.W @ sF)
                gains[m][k] = dict(vs_C3=[float(1 - sM.sum() / sC.sum()), float(np.nanquantile(bC, .025)), float(np.nanquantile(bC, .975))],
                                   vs_CONF1=[float(1 - sM.sum() / sF.sum()), float(np.nanquantile(bF, .025)), float(np.nanquantile(bF, .975))])
        r["PH20_gains"] = gains
        out[sp] = r
        print(sp, "PH18 spearman", round(r["PH18"]["0.1"]["spearman_covC3_r"], 2), "| PH19 TE", {m: round(v["TE"], 4) for m, v in r["PH19_crossfit"].items()},
              "| PH20 TE", {m: round(v["TE"], 4) for m, v in r["PH20_prospective"].items()}, flush=True)
    OUT.write_text(json.dumps(out)); print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
