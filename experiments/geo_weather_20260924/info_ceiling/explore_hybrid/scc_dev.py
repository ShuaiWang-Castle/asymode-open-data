"""Development screen (TX32, notes/SCC_20261220_ZH.md; unregistered, no verdicts). J4 training period 2018-22 only (fold 5 = 2023-25
dropped at load), five-fold rotation: each training fold plays the test once; the other four calibrate. Peak origin, scenario seed 0,
48 h workload. Analog county margins (K = 100) everywhere; a calibration row's analogs exclude its own fold and the test fold.
Arms (all keep the analog county margin):
  IND       independent pairing
  CONF      Mondrian split-conformal stretch of IND totals about the median (bins 5-6, 7-9, 10-14, 15+), symmetric score
  CONF1     the same with one pooled factor
  CONF2     Mondrian, two-sided (lower and upper factors at alpha / 2 each)
  DEC       design-effect conformal: CONF's stretch score divided by sqrt(DE_A), DE_A = s' C_A s / s's from the calibration
            correlogram rho(d) = a exp(-d / l) + b and the IND county spreads s; one pooled factor
  DEC2      the same, two-sided (two pooled factors)
  DECK      DEC with a storm-size amplitude: rho_s(d) = (N_s / N_ref)^gamma rho(d), gamma from the correlogram by storm-size class
  COPR      the correlogram as a Gaussian copula (whole trajectories re-paired by workload rank), no conformal step
  COPC      COPR's totals with one pooled conformal stretch (aggregate-level conformal on copula totals)
Readings: 2-degree regions (the calibrated aggregate), 4-degree regions, whole storms; coverage, width, Winkler (per 48 h x customers
out at the origin), cost-weighted Winkler, coverage by size bin; the staging LP (p = 10, t = 5) on test storms: pooled regret
(sum cost - oracle over sum oracle) and mean per-storm relative regret. Per-region arrays are saved for later description.
  python explore_hybrid/scc_dev.py      -> explore_hybrid/out/scc_dev.json, scc_dev_regions.npz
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
from joint_decision import C_STAGE, PRIMARY, realized, solve
from joint_field import regions
from joint_gap import EVAL, MDRAW, NMIN, SEED

OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
R = jh.rows_h(0, False)
keep = R["fold"] < jh.TEST
R = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
assert (R["fold"] <= 4).all()
jev = [R["lags"].index(L) for L in EVAL]; Y4 = R["Y"][:, jev]; valid = np.isfinite(Y4).all(1); stock = R["stock"]; xyz = R["xyz"]; fl = R["fold"]
obs_wf = scc.WTS[0] + (np.nan_to_num(Y4) * np.array(scc.WTS[1:])).sum(1)
NA = len(scc.ALPHAS); KINDS = ("cell2", "cell4", "storm"); EDGES = np.r_[0, 10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300]
MID = 0.5 * (EDGES[:-1] + EDGES[1:]); P, T = PRIMARY
ARMS = ("IND", "CONF", "CONF1", "CONF2", "DEC", "DEC2", "DECK", "COPR", "COPC")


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


def take(ks, S):
    return np.take_along_axis(ks, np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable"), axis=1)


def stretch_score(md, lo, hi, y, f=1.0):
    return np.maximum((md - y) / np.maximum((md - lo) * f, 1e-9), (y - md) / np.maximum((hi - md) * f, 1e-9))


def correlogram(rows, Arow, rng):
    """Normal scores of county workload PITs within their own IND draws; pair correlations by distance, overall and by storm-size class."""
    z = {}
    for s in np.unique(R["g"][rows]):
        rs_ = rows[R["g"][rows] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs_wf[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_)); z[s] = (rs_, ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW)))
    allz = np.concatenate([v[1] for v in z.values()]); zm, zv = allz.mean(), allz.var()
    nb = len(EDGES) - 1; num = np.zeros((4, nb)); cnt = np.zeros((4, nb)); sizes = {s: len(v[0]) for s, v in z.items()}
    qs = np.quantile(list(sizes.values()), [0.5, 0.8, 0.95])
    for s, (rs_, zz) in z.items():
        if len(rs_) < 2:
            continue
        cls = int(np.digitize(len(rs_), qs)); d = np.linalg.norm(xyz[rs_][:, None, :] - xyz[rs_][None, :, :], axis=-1); iu = np.triu_indices(len(rs_), 1)
        pr = ((zz[:, None] - zm) * (zz[None, :] - zm))[iu] / zv; b = np.digitize(d[iu], EDGES) - 1; ok = (b >= 0) & (b < nb)
        num[cls] += np.bincount(b[ok], pr[ok], minlength=nb); cnt[cls] += np.bincount(b[ok], minlength=nb)
    c_all, n_all = num.sum(0) / np.maximum(cnt.sum(0), 1), cnt.sum(0)
    f3 = least_squares(lambda p: np.sqrt(n_all) * (p[0] * np.exp(-MID / p[1]) + p[2] - c_all), x0=[0.3, 60.0, 0.02], bounds=([0, 1, 0], [1, 2000, 0.5])).x
    base = f3[0] * np.exp(-MID / f3[1]) + f3[2]
    kap = np.array([(cnt[c] * base * num[c] / np.maximum(cnt[c], 1)).sum() / max((cnt[c] * base ** 2).sum(), 1e-12) for c in range(4)])
    med_size = np.array([np.median([n for n in sizes.values() if int(np.digitize(n, qs)) == c]) for c in range(4)])
    ok = cnt.sum(1) > 0; gam = float(np.polyfit(np.log(med_size[ok]), np.log(np.maximum(kap[ok], 1e-3)), 1)[0]); nref = float(np.exp(np.mean(np.log(med_size[ok]))))
    kap_ref = float(np.exp(np.polyfit(np.log(med_size[ok]), np.log(np.maximum(kap[ok], 1e-3)), 1)[1]) * nref ** gam)
    return dict(a=float(f3[0]), l=float(f3[1]), b=float(f3[2]), corr=c_all.tolist(), pairs=n_all.tolist(), kappa_by_class=kap.tolist(),
                class_median_size=med_size.tolist(), gamma=gam, nref=nref, kappa_ref=kap_ref)


def bundle(v, Arow, cg, kinds):
    """Per kind: n, storm, storm size, TY, T0, DE (DEC, DECK), IND / COPR quantiles [groups, alpha, 3] and decision totals for cell2."""
    gs = {k: groups(v, k) for k in kinds}; bys = {k: {} for k in kinds}
    for k in kinds:
        for gi, s in enumerate(gs[k][1]):
            bys[k].setdefault(s, []).append(gi)
    out = {k: dict(n=np.array([len(m) for m in gs[k][0]]), storm=gs[k][1], ssize=np.zeros(len(gs[k][0]), int), TY=np.zeros(len(gs[k][0])),
                   T0=np.zeros(len(gs[k][0])), DE=np.zeros(len(gs[k][0])), DEK=np.zeros(len(gs[k][0])), ind=np.zeros((len(gs[k][0]), NA, 3)),
                   cop=np.zeros((len(gs[k][0]), NA, 3))) for k in kinds}
    dec = {}
    for s in np.unique(R["g"][v]):
        if not any(s in bys[k] for k in kinds):
            continue
        rs_ = v[R["g"][v] == s]; n = len(rs_); idx = {r: i for i, r in enumerate(rs_)}
        D = scc.ind_draws(Arow[rs_], s, 0, n); ks = np.sort(scc.wfrac(Y4[D]), axis=1) * stock[rs_][:, None]; W, eps = scc.latent(s, 0, n)
        X0 = take(ks, eps); sd_c = ks.std(1); d = np.linalg.norm(xyz[rs_][:, None, :] - xyz[rs_][None, :, :], axis=-1)
        C = cg["a"] * np.exp(-d / cg["l"]) + cg["b"]; np.fill_diagonal(C, 1.0)
        kap = min(cg["kappa_ref"] * (n / cg["nref"]) ** cg["gamma"], 1.0 / max(cg["a"] + cg["b"], 1e-9))
        CK = kap * (cg["a"] * np.exp(-d / cg["l"]) + cg["b"]); np.fill_diagonal(CK, 1.0)
        xi = np.random.default_rng([SEED, int(s) % (2 ** 31), 79]).standard_normal((n, MDRAW))
        Xc = take(ks, np.linalg.cholesky(C + 1e-9 * np.eye(n)) @ xi)
        for k in kinds:
            for gi in bys[k].get(s, []):
                mm = np.array([idx[v[j]] for j in gs[k][0][gi]]); o = out[k]; sm = sd_c[mm]
                o["TY"][gi] = (stock[rs_[mm]] * obs_wf[rs_[mm]]).sum(); o["T0"][gi] = 48.0 * stock[rs_[mm]].sum(); o["ssize"][gi] = n
                o["DE"][gi] = float(sm @ C[np.ix_(mm, mm)] @ sm / max((sm ** 2).sum(), 1e-12))
                o["DEK"][gi] = float(sm @ CK[np.ix_(mm, mm)] @ sm / max((sm ** 2).sum(), 1e-12))
                T0_, Tc = X0[mm].sum(0), Xc[mm].sum(0)
                for a, al in enumerate(scc.ALPHAS):
                    o["ind"][gi, a] = [np.median(T0_), *scc.central(T0_, al)]; o["cop"][gi, a] = [np.median(Tc), *scc.central(Tc, al)]
                if k == "cell2":
                    dec[(s, gi)] = (T0_, Tc)
    return out, dec


def factors(c):
    """Conformal factors per arm and alpha from calibration 2-degree regions."""
    F = {}; cb = scc.size_bin(c["n"], scc.CONF_BINS); y = c["TY"]
    for a, al in enumerate(scc.ALPHAS):
        md, lo, hi = c["ind"][:, a, 0], c["ind"][:, a, 1], c["ind"][:, a, 2]; s = stretch_score(md, lo, hi, y)
        F[("CONF", al)] = {b: scc.conformal_q(s[cb == b], al) for b in range(len(scc.CONF_BINS))}
        F[("CONF1", al)] = scc.conformal_q(s, al)
        lo_s, hi_s = (md - y) / np.maximum(md - lo, 1e-9), (y - md) / np.maximum(hi - md, 1e-9)
        F[("CONF2", al)] = {b: (scc.conformal_q(lo_s[cb == b], al / 2), scc.conformal_q(hi_s[cb == b], al / 2)) for b in range(len(scc.CONF_BINS))}
        F[("DEC", al)] = scc.conformal_q(stretch_score(md, lo, hi, y, np.sqrt(c["DE"])), al)
        F[("DEC2", al)] = (scc.conformal_q(lo_s / np.sqrt(c["DE"]), al / 2), scc.conformal_q(hi_s / np.sqrt(c["DE"]), al / 2))
        F[("DECK", al)] = scc.conformal_q(stretch_score(md, lo, hi, y, np.sqrt(c["DEK"])), al)
        mc, lc, hc = c["cop"][:, a, 0], c["cop"][:, a, 1], c["cop"][:, a, 2]; F[("COPC", al)] = scc.conformal_q(stretch_score(mc, lc, hc, y), al)
    return F


def mult(o, a, al, F):
    """Per arm: (median, lower factor, upper factor) applied to the base totals (IND or COP) of each group."""
    n = len(o["n"]); cb = scc.size_bin(o["n"], scc.CONF_BINS); one = np.ones(n)
    fb = np.array([F[("CONF", al)][b] for b in cb]); f2 = np.array([F[("CONF2", al)][b] for b in cb])
    return {"IND": ("ind", one, one), "CONF": ("ind", fb, fb), "CONF1": ("ind", F[("CONF1", al)] * one, F[("CONF1", al)] * one),
            "CONF2": ("ind", f2[:, 0], f2[:, 1]), "DEC": ("ind", F[("DEC", al)] * np.sqrt(o["DE"]), F[("DEC", al)] * np.sqrt(o["DE"])),
            "DEC2": ("ind", F[("DEC2", al)][0] * np.sqrt(o["DE"]), F[("DEC2", al)][1] * np.sqrt(o["DE"])),
            "DECK": ("ind", F[("DECK", al)] * np.sqrt(o["DEK"]), F[("DECK", al)] * np.sqrt(o["DEK"])),
            "COPR": ("cop", one, one), "COPC": ("cop", F[("COPC", al)] * one, F[("COPC", al)] * one)}


rec = {k: {arm: {al: dict(cv=[], wd=[], wk=[], wkraw=[], T0=[], n=[]) for al in scc.ALPHAS} for arm in ARMS} for k in KINDS}
regret = {arm: dict(cost=[], orc=[]) for arm in ARMS}; fold_info = []; save = {k: [] for k in KINDS}
for f in range(5):
    cal_rows = np.flatnonzero(valid & (fl != f)); te_rows = np.flatnonzero(valid & (fl == f)); q_ = np.r_[cal_rows, te_rows]
    Arow = np.full((len(R["g"]), scc.K_AN), -1)
    for g_ in range(5):                              # calibration rows of fold g: analogs from folds other than g and f
        rr = cal_rows[fl[cal_rows] == g_]
        if len(rr):
            Arow[rr] = scc.analog_sets(R, rr, (fl != f) & (fl != g_), fold_excl=False)
    Arow[te_rows] = scc.analog_sets(R, te_rows, fl != f, fold_excl=False)
    cg = correlogram(cal_rows, Arow, np.random.default_rng(SEED + 9 + f))
    cal, _ = bundle(cal_rows, Arow, cg, ("cell2",)); te, dec = bundle(te_rows, Arow, cg, KINDS); F = factors(cal["cell2"])
    fold_info.append(dict(fold=f, correlogram=cg, calibration_regions=int(len(cal["cell2"]["n"])), test_regions=int(len(te["cell2"]["n"])),
                          factors={f"{a}|{al}": v for (a, al), v in F.items()}))
    print(f"fold {f}: correlogram a {cg['a']:.3f} l {cg['l']:.1f} b {cg['b']:.3f} gamma {cg['gamma']:.2f} | cal regions {len(cal['cell2']['n'])} | "
          f"test regions {len(te['cell2']['n'])} | DEC q {F[('DEC', 0.1)]:.3f} COPC q {F[('COPC', 0.1)]:.3f} CONF {[round(x, 3) for x in F[('CONF', 0.1)].values()]}", flush=True)
    for k in KINDS:
        o = te[k]; y = o["TY"]
        for a, al in enumerate(scc.ALPHAS):
            for arm, (base, fl_, fu_) in mult(o, a, al, F).items():
                md, lo, hi = o[base][:, a, 0], o[base][:, a, 1], o[base][:, a, 2]; l_, h_ = md - fl_ * (md - lo), md + fu_ * (hi - md)
                r_ = rec[k][arm][al]; r_["cv"].append((l_ <= y) & (y <= h_)); r_["wd"].append(h_ - l_); r_["wkraw"].append(scc.winkler(l_, h_, y, al)); r_["T0"].append(o["T0"]); r_["n"].append(o["n"])
        save[k].append(dict(fold=np.full(len(y), f), n=o["n"], ssize=o["ssize"], TY=y, T0=o["T0"], DE=o["DE"], DEK=o["DEK"], ind=o["ind"], cop=o["cop"]))
    # decisions (alpha 0.1 factors) on test storms
    o = te["cell2"]; a1 = scc.ALPHAS.index(0.10); M = mult(o, a1, 0.10, F)
    for s in np.unique(o["storm"]):
        gi = np.flatnonzero(o["storm"] == s); Wo = o["TY"][gi]; orc = C_STAGE * Wo.sum()
        for arm, (base, fl_, fu_) in M.items():
            Ts = np.stack([dec[(s, g_)][0 if base == "ind" else 1] for g_ in gi]); md = np.median(Ts, 1, keepdims=True)
            fl2, fu2 = fl_[gi][:, None], fu_[gi][:, None]; Tadj = np.clip(np.where(Ts < md, md - fl2 * (md - Ts), md + fu2 * (Ts - md)), 0, None)
            x = solve(Tadj, P, T); regret[arm]["cost"].append(realized(x, Wo, P, T)); regret[arm]["orc"].append(orc)

res = dict(fold_info=fold_info, readings={}, decision={})
for k in KINDS:
    res["readings"][k] = {}
    for al in scc.ALPHAS:
        d = {}
        for arm in ARMS:
            r_ = rec[k][arm][al]; cv = np.concatenate(r_["cv"]); wd = np.concatenate(r_["wd"]); wk = np.concatenate(r_["wkraw"]); T0 = np.concatenate(r_["T0"]); n = np.concatenate(r_["n"])
            nb = scc.size_bin(n)
            d[arm] = dict(coverage=float(cv.mean()), width=float((wd / T0).mean()), winkler=float((wk / T0).mean()), cw_winkler=float(wk.sum() / T0.sum()),
                          by_bin={str(b): [int((nb == b).sum()), float(cv[nb == b].mean()) if (nb == b).any() else None,
                                           float((wk / T0)[nb == b].mean()) if (nb == b).any() else None] for b in range(len(scc.BINS))})
        res["readings"][k][str(al)] = d
        res["readings"][k]["groups"] = int(len(np.concatenate(rec[k]["IND"][al]["cv"])))
for arm in ARMS:
    c, o_ = np.array(regret[arm]["cost"]), np.array(regret[arm]["orc"])
    res["decision"][arm] = dict(pooled_regret=float((c - o_).sum() / o_.sum()), mean_relative_regret=float(((c - o_) / o_).mean()), storms=int(len(c)))
(OUT / "scc_dev.json").write_text(json.dumps(res, indent=1))
np.savez(OUT / "scc_dev_regions.npz", **{f"{k}_{f_}": np.concatenate([x[f_] for x in save[k]]) for k in KINDS for f_ in ("fold", "n", "ssize", "TY", "T0", "DE", "DEK", "ind", "cop")})
for k in KINDS:
    r = res["readings"][k]["0.1"]
    print(k, res["readings"][k]["groups"], {arm: (round(x["coverage"], 3), round(x["width"], 4), round(x["winkler"], 4), round(x["cw_winkler"], 4)) for arm, x in r.items()}, flush=True)
    print("   by bin cov", {arm: [x[1] if x[1] is None else round(x[1], 2) for x in r[arm]["by_bin"].values()] for arm in ARMS}, flush=True)
print("decision", {arm: (round(v["pooled_regret"], 4), round(v["mean_relative_regret"], 4)) for arm, v in res["decision"].items()}, flush=True)
