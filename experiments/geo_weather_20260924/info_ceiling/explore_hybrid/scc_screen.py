"""Exploratory screen (TX30, notes/SCC_20261220_ZH.md; unregistered, no verdicts). J4 training period 2018-22 only: folds 0-3 calibrate,
fold 4 plays the test; the J4 test years (fold 5, 2023-25) are dropped at load. Peak origin, scenario seed 0, 48 h workload.
Shared-clock conformal (scc.py) against IND (= SCC at rho 0) and the registered Mondrian conformal stretch (CONF, bins 5-6, 7-9, 10-14,
15+), on 2-degree regions (calibrated aggregate), 4-degree regions and whole storms (not calibrated). Diagnostics: per-size-bin
conformal rho, and the region score against region and storm size. Variants: V1 one pooled rho; V3 the largest per-bin rho.
  python explore_hybrid/scc_screen.py      -> explore_hybrid/out/scc_screen.json
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import joint_holdout as jh
import scc
from joint_field import regions
from joint_gap import EVAL, MDRAW, NMIN, SEED

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
R = jh.rows_h(0, False)
keep = R["fold"] < jh.TEST
R = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
assert (R["fold"] <= 4).all()
jev = [R["lags"].index(L) for L in EVAL]; Y4 = R["Y"][:, jev]; valid = np.isfinite(Y4).all(1); stock = R["stock"]
obs_wf = scc.WTS[0] + (np.nan_to_num(Y4) * np.array(scc.WTS[1:])).sum(1)
cal_rows = np.flatnonzero(valid & (R["fold"] <= 3)); pt_rows = np.flatnonzero(valid & (R["fold"] == 4))
qrows = np.r_[cal_rows, pt_rows]
A = scc.analog_sets(R, qrows, R["fold"] <= 3, fold_excl=True); Arow = np.full((len(R["g"]), scc.K_AN), -1); Arow[qrows] = A
assert (R["fold"][Arow[pt_rows]] <= 3).all() and (R["fold"][Arow[cal_rows]] != R["fold"][cal_rows][:, None]).all()
print(f"rows: calibration {len(cal_rows)} ({len(np.unique(R['g'][cal_rows]))} storms) | pseudo-test {len(pt_rows)} ({len(np.unique(R['g'][pt_rows]))} storms)", flush=True)

G = scc.RHO_GRID; NA = len(scc.ALPHAS)


def groups(v, kind):
    if kind == "cell2":
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + 7)); return members, r_storm
    gv = R["g"][v]
    if kind == "storm":
        rid = pd.factorize(pd.Series(gv))[0]
    else:
        lat = np.degrees(np.arcsin(R["xyz"][v, 2] / 6371.0)); lon = np.degrees(np.arctan2(R["xyz"][v, 1], R["xyz"][v, 0]))
        rid = pd.factorize(pd.MultiIndex.from_arrays([gv, np.floor(lon / 4.0).astype(int), np.floor(lat / 4.0).astype(int)]))[0]
    order = np.argsort(rid, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1, len(order)]
    members = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= NMIN]
    return members, np.array([gv[m[0]] for m in members])


def evaluate(v, kinds):
    """Per group kind: n, storm, storm size, observed total TY, T0, and the central intervals [groups, rho, alpha, 2] plus IND median."""
    out = {}
    gs = {k: groups(v, k) for k in kinds}
    loc = {r: i for i, r in enumerate(v)}
    storms = np.unique(R["g"][v]); ssize = {s: int((R["g"][v] == s).sum()) for s in storms}
    tot = {k: dict(iv=np.zeros((len(gs[k][0]), len(G), NA, 2)), med0=np.zeros(len(gs[k][0])), T0=np.zeros(len(gs[k][0])),
                   TY=np.zeros(len(gs[k][0])), n=np.array([len(m) for m in gs[k][0]]), storm=gs[k][1],
                   ssize=np.array([ssize[s] for s in gs[k][1]])) for k in kinds}
    by_storm = {k: {} for k in kinds}
    for k in kinds:
        for gi, s in enumerate(gs[k][1]):
            by_storm[k].setdefault(s, []).append(gi)
    for s in storms:
        if not any(s in by_storm[k] for k in kinds):
            continue
        rows_s = v[R["g"][v] == s]; n = len(rows_s); idx = {r: i for i, r in enumerate(rows_s)}
        D = scc.ind_draws(Arow[rows_s], s, 0, n); key = scc.wfrac(Y4[D]); ks = np.sort(key, axis=1) * stock[rows_s][:, None]
        W, eps = scc.latent(s, 0, n)
        Xg = []
        for rho in G:
            S = np.sqrt(rho) * W[None, :] + np.sqrt(1 - rho) * eps
            rk = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable")
            Xg.append(np.take_along_axis(ks, rk, axis=1))
        for k in kinds:
            for gi in by_storm[k].get(s, []):
                mm = np.array([idx[v[j]] for j in gs[k][0][gi]])
                T = np.stack([X[mm].sum(0) for X in Xg])                      # [rho, MDRAW]
                for a, al in enumerate(scc.ALPHAS):
                    lo, hi = scc.central(T, al); tot[k]["iv"][gi, :, a, 0] = lo; tot[k]["iv"][gi, :, a, 1] = hi
                tot[k]["med0"][gi] = np.median(T[0]); tot[k]["T0"][gi] = 48.0 * stock[rows_s[mm]].sum()
                tot[k]["TY"][gi] = (stock[rows_s[mm]] * obs_wf[rows_s[mm]]).sum()
    return tot


def scores(t):
    """Nested interval (union over rho' <= rho) and each group's smallest covering rho index per alpha (len(G) = never)."""
    lo = np.minimum.accumulate(t["iv"][..., 0], axis=1); hi = np.maximum.accumulate(t["iv"][..., 1], axis=1)
    cov = (lo <= t["TY"][:, None, None]) & (t["TY"][:, None, None] <= hi)
    first = np.where(cov.any(1), cov.argmax(1), len(G))                     # [groups, alpha]
    return lo, hi, first


def rho_of(first_idx, alpha):
    q = scc.conformal_q(first_idx, alpha)
    return min(int(q), len(G) - 1) if np.isfinite(q) else len(G) - 1


cal = evaluate(cal_rows, ("cell2",)); pt = evaluate(pt_rows, ("cell2", "cell4", "storm"))
c2 = cal["cell2"]; lo_c, hi_c, first_c = scores(c2)
res = dict(calibration_regions=int(len(c2["n"])), calibration_storms=int(len(np.unique(c2["storm"]))), grid=G.tolist())
# V1 pooled rho per alpha; per-bin rho (diagnostic); V3 = max per-bin rho
nb_c = scc.size_bin(c2["n"])
rho_v1 = {al: rho_of(first_c[:, a], al) for a, al in enumerate(scc.ALPHAS)}
rho_bin = {al: {b: (rho_of(first_c[nb_c == b, a], al) if (nb_c == b).sum() >= 10 else None) for b in range(len(scc.BINS))} for a, al in enumerate(scc.ALPHAS)}
rho_v3 = {al: max(x for x in rho_bin[al].values() if x is not None) for al in scc.ALPHAS}
res["rho_v1"] = {str(al): float(G[i]) for al, i in rho_v1.items()}
res["rho_bin"] = {str(al): {str(b): (float(G[i]) if i is not None else None) for b, i in d.items()} for al, d in rho_bin.items()}
res["rho_v3"] = {str(al): float(G[i]) for al, i in rho_v3.items()}
res["bin_counts_cal"] = {str(b): int((nb_c == b).sum()) for b in range(len(scc.BINS))}
# score vs size (alpha 0.1): Spearman with region size and storm size
from scipy.stats import spearmanr
a1 = scc.ALPHAS.index(0.10); fc = np.minimum(first_c[:, a1], len(G) - 1)
res["score_vs_size_spearman"] = dict(region_n=float(spearmanr(fc, c2["n"])[0]), storm_size=float(spearmanr(fc, c2["ssize"])[0]),
                                     never_covered=float(np.mean(first_c[:, a1] == len(G))))
# CONF: stretch factors from calibration IND (rho 0) intervals per CONF bin and alpha
def stretch(t, a):
    lo, hi = t["iv"][:, 0, a, 0], t["iv"][:, 0, a, 1]; md = t["med0"]; y = t["TY"]
    return np.maximum((md - y) / np.maximum(md - lo, 1e-9), (y - md) / np.maximum(hi - md, 1e-9))
cb_c = scc.size_bin(c2["n"], scc.CONF_BINS)
qconf = {al: {b: scc.conformal_q(stretch(c2, a)[cb_c == b], al) for b in range(len(scc.CONF_BINS))} for a, al in enumerate(scc.ALPHAS)}
res["conf_factors"] = {str(al): {str(b): q for b, q in d.items()} for al, d in qconf.items()}


def readout(t, kind):
    lo, hi, first = scores(t); nb = scc.size_bin(t["n"]); cb = scc.size_bin(t["n"], scc.CONF_BINS); out = {}
    for a, al in enumerate(scc.ALPHAS):
        y = t["TY"]; T0 = t["T0"]
        arms = {"IND": (t["iv"][:, 0, a, 0], t["iv"][:, 0, a, 1]),
                "SCC_V1": (lo[:, rho_v1[al], a], hi[:, rho_v1[al], a]),
                "SCC_V3": (lo[:, rho_v3[al], a], hi[:, rho_v3[al], a])}
        md = t["med0"]; f = np.array([qconf[al][b] for b in cb]); f = np.where(np.isfinite(f), f, np.nan)
        arms["CONF"] = (md + f * (t["iv"][:, 0, a, 0] - md), md + f * (t["iv"][:, 0, a, 1] - md))
        d = {}
        for arm, (l_, h_) in arms.items():
            cv = (l_ <= y) & (y <= h_); wd = (h_ - l_) / T0; wk = scc.winkler(l_, h_, y, al) / T0
            d[arm] = dict(coverage=float(np.nanmean(cv)), width=float(np.nanmean(wd)), winkler=float(np.nanmean(wk)),
                          by_bin={str(b): dict(n=int((nb == b).sum()), coverage=float(np.nanmean(cv[nb == b])) if (nb == b).any() else None,
                                                width=float(np.nanmean(wd[nb == b])) if (nb == b).any() else None,
                                                winkler=float(np.nanmean(wk[nb == b])) if (nb == b).any() else None) for b in range(len(scc.BINS))},
                          cost_weighted_winkler=float(np.nansum(scc.winkler(l_, h_, y, al)) / np.nansum(T0)))
        out[str(al)] = d
    return out


res["pseudo_test"] = {k: dict(groups=int(len(pt[k]["n"])), **readout(pt[k], k)) for k in pt}
(OUT / "scc_screen.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("calibration_regions", "calibration_storms", "rho_v1", "rho_v3", "rho_bin", "bin_counts_cal", "score_vs_size_spearman")}, indent=None), flush=True)
for k in pt:
    r = res["pseudo_test"][k]["0.1"]
    print(k, res["pseudo_test"][k]["groups"], {arm: (round(r[arm]["coverage"], 3), round(r[arm]["width"], 4), round(r[arm]["winkler"], 4),
          {b: (x["n"], None if x["coverage"] is None else round(x["coverage"], 2)) for b, x in r[arm]["by_bin"].items()}) for arm in r}, flush=True)
