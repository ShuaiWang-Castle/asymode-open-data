"""TSW benchmark (notes/TSW_BENCHMARK_SCOPE_20261210_ZH.md): early warning of prolonged outages, the decision-task bar
for new kernels and components, modelled on TSW paper 5 (hotspot early detection, precision/recall/F1 against
classification baselines). Public panel D.

TSW-R: units out at the origin (+24/+48/+72/+96 h, N1 protocol), label = observed 90% restoration time > 24 h. Every
model's score gets a threshold chosen on the other four folds' held-out scores (maximum design-weighted F1); pooled
F1 / precision / recall / AUC / within-storm AUC; differences by family-cluster bootstrap within regime.

usage: python tsw_benchmark.py r
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from post_onset import b_block, boot_setup, direct_etr, emp_tables, etr, transfer
from probe import EVENT_PARAMS, EVENT_ROUNDS, OUT, RES, ROOT, folds, load_static

ORIGINS = (24, 48, 72, 96)
LONG_H = 24
CACHE = OUT / "tsw_cache"
RUNS = ROOT / "runs" / "geo_weather_20260924"
# name -> (run label, arm, burden, mode, dyn); seeds 1 and 2 carry the verdict, the rest are descriptive
ARMS = {"hostF_s0": ("v1r48_hostf_s0", "W+Cin", False, "real", False), "RKF_s0": ("v1r48_rkf_s0", "W+Cin+RK", True, "real", False),
        "hostF_s1": ("v1r48_hostf_s1", "W+Cin", False, "real", False), "RKF_s1": ("v1r48_rkf_s1", "W+Cin+RK", True, "real", False),
        "RKpF_s1": ("v1r48_rkpf_s1", "W+Cin+RK", True, "perm", False),
        "hostF_s2": ("v1r48_hostf_s2", "W+Cin", False, "real", False), "RKF_s2": ("v1r48_rkf_s2", "W+Cin+RK", True, "real", False),
        "RKpF_s2": ("v1r48_rkpf_s2", "W+Cin+RK", True, "perm", False), "RKuF_s2": ("v1r48_rkuf_s2", "W+Cin+RKu", True, "real", False),
        "RO": ("v1ro_rkf_s0", "W+Cin+RK", True, "real", False), "RKD": ("v1r48_rkd_s0", "W+Cin+RK", True, "real", True)}
BASELINES = ("SIZE", "EMPb", "LR", "GBM", "GBMd")


def complete(label):
    return all((RUNS / label / f"fold{k:02d}" / "DONE.json").exists() for k in range(1, 6))


def t90_pred(F0, name, d, n, y0):
    """Predicted 90% restoration time within 48 h of origin d (49 = not reached), cached per run and origin."""
    label, arm, bur, mode, dyn = ARMS[name]
    f = CACHE / f"{label}_d{d}.npy"
    if f.exists():
        return np.load(f)
    P = transfer(F0, label, arm, bur, d, n, mode, dyn)
    T = np.clip(etr(np.nan_to_num(P), y0, .1, 48), 1, 49)
    T[np.isnan(P[:, :48]).any(1)] = np.nan
    CACHE.mkdir(exist_ok=True); np.save(f, T)
    return T


def features(s, F0, Wh, wc, rings, d):
    import screen
    hist = screen.hist_features(F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool))
    summ = []
    for L in (24, 48):
        seg = Wh[:, d:d + L]
        summ += [seg[:, :, wc.index("gust")].max(1), seg[:, :, wc.index("wind_speed")].max(1), seg[:, :, wc.index("gust_excess_energy")].max(1),
                 seg[:, :, wc.index("precip")].sum(1), seg[:, :, wc.index("snowfall")].sum(1), seg[:, :, wc.index("t2m_c")].min(1)]
    return np.column_stack([b_block(s, hist), rings, np.stack(summ, 1)]).astype(np.float32)


def classifiers(X, lab, w, sel):
    """LR (standardised, L2) and LightGBM classification, event folds; held-out probabilities."""
    import lightgbm as lgb
    n = len(lab); ar = np.arange(n); pl, pg = np.full(n, np.nan), np.full(n, np.nan)
    for k, dev, outer in folds():
        tr, te = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
        mu = np.nanmean(X[tr], 0); Xi = np.where(np.isnan(X), mu, X)    # LR: training-fold mean imputation (LightGBM takes NaN)
        sd = Xi[tr].std(0) + 1e-6
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xi[tr] - mu) / sd, lab[tr], sample_weight=w[tr] / w[tr].mean())
        pl[te] = lr.predict_proba((Xi[te] - mu) / sd)[:, 1]
        bst = lgb.train(dict(EVENT_PARAMS, objective="binary", num_threads=2, verbose=-1), lgb.Dataset(X[tr], lab[tr].astype(float), weight=w[tr]), EVENT_ROUNDS)
        pg[te] = bst.predict(X[te])
    return pl, pg


def wf1(pred, lab, w):
    tp = (w * (pred & lab)).sum(); fp = (w * (pred & ~lab)).sum(); fn = (w * (~pred & lab)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1e-12)


def crossfit_pred(score, lab, w, ok):
    """Binary decision per fold: threshold (score >= t) that maximises weighted F1 on the other folds' units."""
    n = len(score); ar = np.arange(n); pred = np.zeros(n, bool); thr = {}
    for k, dev, outer in folds():
        te = np.isin(ar, outer) & ok; tr = ok & ~np.isin(ar, outer)
        cands = np.unique(score[tr]); best, bt = -1.0, cands[0]
        for t in cands:
            f = wf1(score[tr] >= t, lab[tr], w[tr])
            if f > best:
                best, bt = f, t
        pred[te] = score[te] >= bt; thr[k] = float(bt)
    return pred, thr


def wauc(score, lab, w):
    return float(roc_auc_score(lab, score, sample_weight=w)) if 0 < lab.sum() < len(lab) else np.nan


def storm_auc(score, lab, w, grp):
    vals, ns = [], []
    for g_ in np.unique(grp):
        i = grp == g_
        if 0 < lab[i].sum() < i.sum():
            vals.append(roc_auc_score(lab[i], score[i], sample_weight=w[i])); ns.append(i.sum())
    return float(np.average(vals, weights=ns)) if vals else np.nan


def run_r() -> None:
    import screen
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str)
    F0 = screen.load("v1D"); n = len(w); keys, g, counts = boot_setup(reg, fam)
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    arms = [a for a in ARMS if complete(ARMS[a][0])]
    print("arms with all five folds:", arms, flush=True)
    rows = []                                                         # per origin: dict of arrays
    for d in ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
        sel = (y0 >= .01) & (m[:, :48].sum(1) > 0); yobs = np.where(m > 0, y, np.inf)
        To = etr(yobs, y0, .1, 48); lab = To > LONG_H
        rings = np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(np.float32))
        bcls = np.digitize(rings[:, 1].astype(float), [.005, .05])
        X = features(s, F0, Wh, wc, rings, d)
        S = {"SIZE": y0.copy()}
        S["EMPb"], _ = emp_tables(To, y0, sel, bcls, reg, w)
        _, S["GBMd"] = direct_etr(To, y0, reg, w, X, sel)
        S["LR"], S["GBM"] = classifiers(X, lab, w, sel)
        for a in arms:
            S[a] = t90_pred(F0, a, d, n, y0)
        ok = sel & np.all([~np.isnan(v) for v in S.values()], 0)
        P = {k_: crossfit_pred(v, lab, w, ok)[0] for k_, v in S.items()}
        rows.append(dict(d=d, ok=ok, lab=lab, S=S, P=P))
        print(f"origin +{d} h: units {ok.sum()}, long share (weighted) {np.average(lab[ok], weights=w[ok]):.3f}", flush=True)
    names = list(rows[0]["S"])
    OK = np.concatenate([r["ok"] for r in rows]); LAB = np.concatenate([r["lab"] for r in rows])[OK]
    W4 = np.tile(w, 4)[OK]; G4 = np.tile(g, 4)[OK]; GRP = np.concatenate([np.char.add(fam, f"|{r['d']}") for r in rows])[OK]
    SC = {k_: np.concatenate([r["S"][k_] for r in rows])[OK] for k_ in names}
    PR = {k_: np.concatenate([r["P"][k_] for r in rows])[OK] for k_ in names}

    def csum(v):
        o = np.zeros(len(keys)); np.add.at(o, G4, W4 * v); return counts @ o

    def f1_boot(p):
        tp, fp, fn = csum(p & LAB), csum(p & ~LAB), csum(~p & LAB)
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)

    FB = {k_: f1_boot(PR[k_]) for k_ in names}
    res = {"units": int(OK.sum()), "long_share": float(np.average(LAB, weights=W4)), "arms": arms, "metrics": {}, "per_origin": {}}
    for k_ in names:
        p = PR[k_]; tp = (W4 * (p & LAB)).sum()
        res["metrics"][k_] = {"F1": wf1(p, LAB, W4), "precision": float(tp / max((W4 * p).sum(), 1e-12)),
                              "recall": float(tp / max((W4 * LAB).sum(), 1e-12)), "AUC": wauc(SC[k_], LAB, W4),
                              "storm_AUC": storm_auc(SC[k_], LAB, W4, GRP)}
    for r in rows:
        o = r["ok"]
        res["per_origin"][r["d"]] = {k_: {"F1": wf1(r["P"][k_][o], r["lab"][o], w[o]), "AUC": wauc(r["S"][k_][o], r["lab"][o], w[o])} for k_ in names}
    best = max(BASELINES, key=lambda b_: res["metrics"][b_]["F1"]); res["best_baseline"] = best

    def diff(a_, b_):
        dd = FB[a_] - FB[b_]
        return [res["metrics"][a_]["F1"] - res["metrics"][b_]["F1"], float(np.quantile(dd, .025)), float(np.quantile(dd, .975))]

    pairs = [(c, nul) for c, nul in (("RKF_s1", "RKpF_s1"), ("RKF_s2", "RKpF_s2")) if c in names and nul in names]
    pairs += [(c, best) for c in ("RKF_s0", "RKF_s1", "RKF_s2", "RKuF_s2", "RO", "RKD", "hostF_s0", "hostF_s1", "hostF_s2") if c in names]
    pairs += [(c, f"hostF_s{c[-1]}") for c in ("RKF_s1", "RKF_s2") if c in names]
    pairs += [(a_, "RKF_s2") for a_ in ("RKuF_s2",) if a_ in names] + [(b_, "hostF_s0") for b_ in BASELINES]
    res["F1_diff"] = {f"{a_}_vs_{b_}": diff(a_, b_) for a_, b_ in pairs}
    ok_seed = {sd: (f"RKF_{sd}_vs_RKpF_{sd}" in res["F1_diff"], f"RKF_{sd}_vs_{best}" in res["F1_diff"]) for sd in ("s1", "s2")}
    pn = all(res["F1_diff"][f"RKF_{sd}_vs_RKpF_{sd}"][1] > 0 for sd in ("s1", "s2")) if all(v[0] for v in ok_seed.values()) else None
    pb = all(res["F1_diff"][f"RKF_{sd}_vs_{best}"][1] > 0 for sd in ("s1", "s2")) if all(v[1] for v in ok_seed.values()) else None
    res["verdict"] = ("TSW bar passed" if pn and pb else "null only: information present, a direct classifier is the better decision tool"
                      if pn else "not passed")
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    print(f"pooled units {res['units']}, long share {res['long_share']:.3f}, best baseline {best}")
    for k_ in names:
        mm = res["metrics"][k_]
        print(f"  {k_:9s} F1 {mm['F1']:.3f}  P {mm['precision']:.3f}  R {mm['recall']:.3f}  AUC {mm['AUC']:.3f}  storm AUC {mm['storm_AUC']:.3f}")
    for k_, v in res["F1_diff"].items():
        print(f"  F1 {k_}: {f(v)}")
    print("verdict:", res["verdict"])
    (RES / "tsw_r.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"r": run_r}[sys.argv[1]]()
