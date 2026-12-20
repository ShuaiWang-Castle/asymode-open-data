"""Exploratory screen 2 (TX31, notes/SCC_20261220_ZH.md; unregistered, no verdicts). Same data as scc_screen.py (J4 training period
2018-22; folds 0-3 calibrate, fold 4 plays the test; fold 5 dropped at load). Peak origin, scenario seed 0, 48 h workload.
TX30 showed a storm-wide factor over-widens whole storms (dependence is local). Variants here, all keeping the analog county margin:
  IND      independent pairing
  CONF     Mondrian split-conformal stretch of IND totals (bins 5-6, 7-9, 10-14, 15+)
  CONF1    the same with one pooled factor (no bins)
  GLOB     storm-wide factor, rho by conformal (TX30's V1)
  SPC_l    spatial latent exp(-d / l), l in {50, 100, 200} km, amplitude rho by conformal on 2-degree regions
  DEC_int  design-effect conformal, interval form: CONF's stretch score divided by sqrt(DE_A), DE_A from the training correlogram
           rho(d) = a exp(-d / l) (+ b), county spreads from the IND draws; one conformal quantile
  DEC_scn  the correlogram as a Gaussian copula (whole trajectories re-paired by workload rank), then one conformal stretch of its totals
Readings on 2-degree regions (calibrated), 4-degree regions and whole storms (not calibrated): coverage, width, Winkler (normalized by
48 h x customers out at the origin), cost-weighted Winkler, coverage by size bin, share of misses below / above.
  python explore_hybrid/scc_screen2.py      -> explore_hybrid/out/scc_screen2.json
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtri
import joint_holdout as jh
import scc
from joint_field import regions
from joint_gap import EVAL, MDRAW, NMIN, SEED

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
R = jh.rows_h(0, False)
keep = R["fold"] < jh.TEST
R = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
assert (R["fold"] <= 4).all()
jev = [R["lags"].index(L) for L in EVAL]; Y4 = R["Y"][:, jev]; valid = np.isfinite(Y4).all(1); stock = R["stock"]; xyz = R["xyz"]
obs_wf = scc.WTS[0] + (np.nan_to_num(Y4) * np.array(scc.WTS[1:])).sum(1)
cal_rows = np.flatnonzero(valid & (R["fold"] <= 3)); pt_rows = np.flatnonzero(valid & (R["fold"] == 4)); qrows = np.r_[cal_rows, pt_rows]
A = scc.analog_sets(R, qrows, R["fold"] <= 3, fold_excl=True); Arow = np.full((len(R["g"]), scc.K_AN), -1); Arow[qrows] = A
G = np.clip(scc.RHO_GRID, 0, 1); NA = len(scc.ALPHAS); ELLS = (50.0, 100.0, 200.0)
rng0 = np.random.default_rng(SEED + 9)


def groups(v, kind):
    if kind == "cell2":
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + 7)); return members, r_storm
    gv = R["g"][v]
    if kind == "storm":
        rid = pd.factorize(pd.Series(gv))[0]
    else:
        lat = np.degrees(np.arcsin(xyz[v, 2] / 6371.0)); lon = np.degrees(np.arctan2(xyz[v, 1], xyz[v, 0]))
        rid = pd.factorize(pd.MultiIndex.from_arrays([gv, np.floor(lon / 4.0).astype(int), np.floor(lat / 4.0).astype(int)]))[0]
    order = np.argsort(rid, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1, len(order)]
    members = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= NMIN]
    return members, np.array([gv[m[0]] for m in members])


def storm_parts(rows_s, s):
    n = len(rows_s); D = scc.ind_draws(Arow[rows_s], s, 0, n); key = scc.wfrac(Y4[D])
    ks = np.sort(key, axis=1) * stock[rows_s][:, None]                         # sorted county workload draws (customer-hours)
    W, eps = scc.latent(s, 0, n); xi = np.random.default_rng([SEED, int(s) % (2 ** 31), 79]).standard_normal((n, MDRAW))
    d = np.linalg.norm(xyz[rows_s][:, None, :] - xyz[rows_s][None, :, :], axis=-1)
    return ks, W, eps, xi, d


def take(ks, S):
    return np.take_along_axis(ks, np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable"), axis=1)


# ---------------------------------------------------------------- 1. correlogram from calibration storms (normal scores of county PITs)
zc = np.full(len(R["g"]), np.nan); sig = np.full(len(R["g"]), np.nan)
for s in np.unique(R["g"][cal_rows]):
    rows_s = cal_rows[R["g"][cal_rows] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rows_s], s, 0, len(rows_s))])
    y = obs_wf[rows_s]; pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng0.random(len(rows_s))
    zc[rows_s] = ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW))
EDGES = np.r_[0, 10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300]
num, cnt = np.zeros(len(EDGES) - 1), np.zeros(len(EDGES) - 1)
zm, zv = np.nanmean(zc[cal_rows]), np.nanvar(zc[cal_rows])
for s in np.unique(R["g"][cal_rows]):
    rows_s = cal_rows[R["g"][cal_rows] == s]
    if len(rows_s) < 2:
        continue
    d = np.linalg.norm(xyz[rows_s][:, None, :] - xyz[rows_s][None, :, :], axis=-1); iu = np.triu_indices(len(rows_s), 1); dd = d[iu]
    pr = ((zc[rows_s][:, None] - zm) * (zc[rows_s][None, :] - zm))[iu] / zv; b = np.digitize(dd, EDGES) - 1; ok = (b >= 0) & (b < len(cnt))
    num += np.bincount(b[ok], pr[ok], minlength=len(cnt)); cnt += np.bincount(b[ok], minlength=len(cnt))
corr = num / np.maximum(cnt, 1); mid = 0.5 * (EDGES[:-1] + EDGES[1:])
f2 = least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-mid / p[1]) - corr), x0=[0.3, 60.0], bounds=([0, 1], [1, 2000]))
f3 = least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-mid / p[1]) + p[2] - corr), x0=[0.3, 60.0, 0.02], bounds=([0, 1, 0], [1, 2000, 0.5]))
a2, l2 = f2.x; a3, l3, b3 = f3.x
print("correlogram", dict(zip(mid.round(0).tolist(), corr.round(3).tolist())), "| fit2", (round(a2, 3), round(l2, 1)), "| fit3", (round(a3, 3), round(l3, 1), round(b3, 3)), flush=True)
RHO_D = lambda d: a3 * np.exp(-d / l3) + b3  # noqa: E731   correlogram used by DEC (3 constants; the 2-constant fit is reported)


# ---------------------------------------------------------------- 2. per-group interval bundles
def evaluate(v, kinds):
    gs = {k: groups(v, k) for k in kinds}; by_storm = {k: {} for k in kinds}
    for k in kinds:
        for gi, s in enumerate(gs[k][1]):
            by_storm[k].setdefault(s, []).append(gi)
    arms_grid = ["GLOB"] + [f"SPC_{int(l)}" for l in ELLS]
    tot = {k: dict(n=np.array([len(m) for m in gs[k][0]]), storm=gs[k][1], TY=np.zeros(len(gs[k][0])), T0=np.zeros(len(gs[k][0])),
                   grid={a: np.zeros((len(gs[k][0]), len(G), NA, 2)) for a in arms_grid}, ind=np.zeros((len(gs[k][0]), NA, 3)),
                   dscn=np.zeros((len(gs[k][0]), NA, 3)), DE=np.zeros(len(gs[k][0]))) for k in kinds}
    for s in np.unique(R["g"][v]):
        if not any(s in by_storm[k] for k in kinds):
            continue
        rows_s = v[R["g"][v] == s]; idx = {r: i for i, r in enumerate(rows_s)}; ks, W, eps, xi, d = storm_parts(rows_s, s); n = len(rows_s)
        X0 = take(ks, eps); sd_c = ks.std(1)
        Lc = {l: np.linalg.cholesky(np.exp(-d / l) + 1e-9 * np.eye(n)) for l in ELLS}; Zs = {l: Lc[l] @ xi for l in ELLS}
        C = RHO_D(d); np.fill_diagonal(C, 1.0); Xd = take(ks, np.linalg.cholesky(C + 1e-9 * np.eye(n)) @ xi)
        Xg = {"GLOB": [take(ks, np.sqrt(r) * W[None, :] + np.sqrt(1 - r) * eps) for r in G]}
        for l in ELLS:
            Xg[f"SPC_{int(l)}"] = [take(ks, np.sqrt(r) * Zs[l] + np.sqrt(1 - r) * eps) for r in G]
        for k in kinds:
            for gi in by_storm[k].get(s, []):
                mm = np.array([idx[v[j]] for j in gs[k][0][gi]]); t = tot[k]
                t["TY"][gi] = (stock[rows_s[mm]] * obs_wf[rows_s[mm]]).sum(); t["T0"][gi] = 48.0 * stock[rows_s[mm]].sum()
                T0_ = X0[mm].sum(0); Td = Xd[mm].sum(0); sm = sd_c[mm]; Cm = C[np.ix_(mm, mm)]
                t["DE"][gi] = float(sm @ Cm @ sm / max((sm ** 2).sum(), 1e-12))
                for a, al in enumerate(scc.ALPHAS):
                    t["ind"][gi, a] = [np.median(T0_), *scc.central(T0_, al)]; t["dscn"][gi, a] = [np.median(Td), *scc.central(Td, al)]
                for arm, Xl in Xg.items():
                    T = np.stack([X[mm].sum(0) for X in Xl])
                    for a, al in enumerate(scc.ALPHAS):
                        lo, hi = scc.central(T, al); t["grid"][arm][gi, :, a, 0] = lo; t["grid"][arm][gi, :, a, 1] = hi
    return tot


def first_cover(iv, y):
    lo = np.minimum.accumulate(iv[..., 0], axis=1); hi = np.maximum.accumulate(iv[..., 1], axis=1)
    cov = (lo <= y[:, None, None]) & (y[:, None, None] <= hi)
    return lo, hi, np.where(cov.any(1), cov.argmax(1), len(G))


def stretch_score(md, lo, hi, y, de=None):
    f = 1.0 if de is None else np.sqrt(de)
    return np.maximum((md - y) / np.maximum((md - lo) * f, 1e-9), (y - md) / np.maximum((hi - md) * f, 1e-9))


cal = evaluate(cal_rows, ("cell2",)); pt = evaluate(pt_rows, ("cell2", "cell4", "storm")); c2 = cal["cell2"]
res = dict(correlogram=dict(mid_km=mid.tolist(), corr=corr.tolist(), pairs=cnt.tolist(), fit2=[a2, l2], fit3=[a3, l3, b3]),
           calibration_regions=int(len(c2["n"])))
rho_hat, q = {}, {}
for a, al in enumerate(scc.ALPHAS):
    for arm in c2["grid"]:
        _, _, fc = first_cover(c2["grid"][arm], c2["TY"]); qq = scc.conformal_q(fc[:, a], al)
        rho_hat[(arm, al)] = min(int(qq), len(G) - 1) if np.isfinite(qq) else len(G) - 1
    md, lo, hi = c2["ind"][:, a, 0], c2["ind"][:, a, 1], c2["ind"][:, a, 2]; cb = scc.size_bin(c2["n"], scc.CONF_BINS)
    s_ind = stretch_score(md, lo, hi, c2["TY"])
    q[("CONF", al)] = {b: scc.conformal_q(s_ind[cb == b], al) for b in range(len(scc.CONF_BINS))}
    q[("CONF1", al)] = scc.conformal_q(s_ind, al)
    q[("DEC_int", al)] = scc.conformal_q(stretch_score(md, lo, hi, c2["TY"], c2["DE"]), al)
    q[("DEC_scn", al)] = scc.conformal_q(stretch_score(c2["dscn"][:, a, 0], c2["dscn"][:, a, 1], c2["dscn"][:, a, 2], c2["TY"]), al)
res["rho_hat"] = {f"{arm}|{al}": float(G[i]) for (arm, al), i in rho_hat.items()}
res["q"] = {f"{arm}|{al}": (v if not isinstance(v, dict) else {str(b): x for b, x in v.items()}) for (arm, al), v in q.items()}


def readout(t):
    nb = scc.size_bin(t["n"]); cb = scc.size_bin(t["n"], scc.CONF_BINS); out = {}; y = t["TY"]; T0 = t["T0"]
    for a, al in enumerate(scc.ALPHAS):
        md, lo0, hi0 = t["ind"][:, a, 0], t["ind"][:, a, 1], t["ind"][:, a, 2]
        arms = {"IND": (lo0, hi0)}
        fb = np.array([q[("CONF", al)][b] for b in cb]); arms["CONF"] = (md + fb * (lo0 - md), md + fb * (hi0 - md))
        f1 = q[("CONF1", al)]; arms["CONF1"] = (md + f1 * (lo0 - md), md + f1 * (hi0 - md))
        fd = q[("DEC_int", al)] * np.sqrt(t["DE"]); arms["DEC_int"] = (md + fd * (lo0 - md), md + fd * (hi0 - md))
        mdd, lod, hid = t["dscn"][:, a, 0], t["dscn"][:, a, 1], t["dscn"][:, a, 2]; fs = q[("DEC_scn", al)]
        arms["DEC_scn"] = (mdd + fs * (lod - mdd), mdd + fs * (hid - mdd))
        for arm, iv in t["grid"].items():
            lo, hi, _ = first_cover(iv, y); i = rho_hat[(arm, al)]; arms[arm] = (lo[:, i, a], hi[:, i, a])
        d = {}
        for arm, (l_, h_) in arms.items():
            cv = (l_ <= y) & (y <= h_); wd = (h_ - l_) / T0; wk = scc.winkler(l_, h_, y, al)
            d[arm] = dict(coverage=float(cv.mean()), width=float(wd.mean()), winkler=float((wk / T0).mean()), cw_winkler=float(wk.sum() / T0.sum()),
                          below=float((y < l_).mean()), above=float((y > h_).mean()),
                          by_bin={str(b): (int((nb == b).sum()), float(cv[nb == b].mean()) if (nb == b).any() else None) for b in range(len(scc.BINS))})
        out[str(al)] = d
    return out


res["pseudo_test"] = {k: dict(groups=int(len(pt[k]["n"])), **readout(pt[k])) for k in pt}
res["DE_median_by_bin"] = {k: {str(b): float(np.median(pt[k]["DE"][scc.size_bin(pt[k]["n"]) == b])) if (scc.size_bin(pt[k]["n"]) == b).any() else None
                               for b in range(len(scc.BINS))} for k in pt}
(OUT / "scc_screen2.json").write_text(json.dumps(res, indent=1))
print("rho_hat", {k: round(v, 3) for k, v in res["rho_hat"].items() if "|0.1" in k}, "| q", {k: v for k, v in res["q"].items() if "|0.1" in k}, flush=True)
print("DE median", res["DE_median_by_bin"], flush=True)
for k in pt:
    r = res["pseudo_test"][k]["0.1"]
    print(k, res["pseudo_test"][k]["groups"], {arm: (round(x["coverage"], 3), round(x["width"], 4), round(x["winkler"], 4), round(x["cw_winkler"], 4),
          round(x["below"], 3), round(x["above"], 3)) for arm, x in r.items()}, flush=True)
