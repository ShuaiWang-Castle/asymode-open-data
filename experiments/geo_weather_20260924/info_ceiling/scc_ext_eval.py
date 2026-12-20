"""Post hoc PH4-PH12 (notes/SCC_20261220_ZH.md, registered 2026-12-20 02:00; does not change J29's verdicts): offline evaluation of
scc_ext.py's stored quantiles -> results/v1/info_ceiling/scc_ext.json.
  PH4  prospective (training-period 2-degree regions), time-ordered online and ACI calibration
  PH5  calibration rules: pooled (registered), storm-weighted pooled CDF, one region per storm, kind-specific, simultaneous
  PH6  10 seeds x 50 random half-splits: coverage / Winkler means, spreads and seed-averaged paired gains
  PH7  irregular aggregates (states, compact vs corridor of equal size)
  PH8  pivotality: KS distance of score CDFs between 2-degree regions and other kinds, and the transfer bound 1 - alpha - KS
  PH9  one-sided newsvendor per aggregate at tau 0.75 / 0.90 / 0.95 (pinball loss / T0)
  PH10 energy and variogram scores of the vector of a storm's 2-degree regional totals (seeds 0-1)
  PH11 C3 with b at the development folds' extremes (seeds 0-1);  PH12 county calibration (from the run's meta)
  python scc_ext_eval.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import ks_2samp

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import scc  # noqa: E402
from joint_gap import SEED  # noqa: E402
from restoration_curves import RES  # noqa: E402

PARTS = RES.parents[4] / "runs/geo_weather_20260924/info_ceiling_20260930/nfc_parts"
OUT = RES / "scc_ext.json"
SPLITS = ("J4", "J11")
AL = {0.05: (0, 9), 0.10: (1, 8), 0.15: (2, 7), 0.20: (3, 6)}
MDI = 4
TAU = {0.75: 5, 0.90: 6, 0.95: 8}
NCAL = 20
NSPLIT = 50
B = 2000
BASE = ("IND", "CONF1", "CONF", "CQR", "COCQR", "DEC", "C3R", "C3", "C3P")
SPEC = {"IND": ("IND", None), "C3R": ("C3R", None), "CONF1": ("IND", "stretch"), "CONF": ("IND", "mondrian"), "CQR": ("IND", "add"),
        "COCQR": ("C3R", "add"), "DEC": ("IND", "de"), "C3": ("C3R", "stretch"), "C3P": ("C3P", "stretch"),
        "ATC": ("ATC", None), "ATCC": ("ATC", "mondrian"), "ATC1": ("ATC", "stretch"), "NFC": ("NFC", None), "NFC1": ("NFC", "stretch"),
        "C3b015": ("C3R_b0.015", "stretch"), "C3b039": ("C3R_b0.039", "stretch")}
EXTRA01 = ("ATC", "ATCC", "ATC1", "NFC", "NFC1", "C3b015", "C3b039")
SIM_KINDS = ("cell2", "cell4", "storm")


class P:
    """One period of one split: per kind the stored arrays."""

    def __init__(self, Z, per, seeds):
        self.k = {}
        kinds = sorted({key.split("|")[1] for key in Z.files if key.startswith(per + "|")})
        for kind in kinds:
            d = {f: Z[f"{per}|{kind}|{f}"] for f in ("n", "storm", "y", "T0", "time", "year")}
            d["DE"] = {sd: Z[f"{per}|{kind}|DE|s{sd}"] for sd in seeds}
            d["q"] = {}
            for key in Z.files:
                p_ = key.split("|")
                if p_[0] == per and p_[1] == kind and p_[2].startswith("q_"):
                    d["q"].setdefault(p_[2][2:], {})[int(p_[3][1:])] = Z[key].astype(np.float64)
            d["full"] = {}
            for key in Z.files:
                p_ = key.split("|")
                if p_[0] == per and p_[1] == kind and p_[2].startswith("full_"):
                    d["full"].setdefault(p_[2][5:], {})[int(p_[3][1:])] = Z[key].astype(np.float64)
            self.k[kind] = d
        self.U = np.unique(np.concatenate([d["storm"] for d in self.k.values()]))
        for d in self.k.values():
            d["si"] = np.searchsorted(self.U, d["storm"]); d["us"], d["inv"] = np.unique(d["storm"], return_inverse=True)
            d["ui"] = np.searchsorted(self.U, d["us"]); d["wst"] = 1.0 / np.bincount(d["inv"])[d["inv"]]


def bins_of(n):
    return np.searchsorted(scc.CONF_BINS, n, side="right") - 1


def score(kind_d, m, sd, al):
    base, typ = SPEC[m]; Q = kind_d["q"][base][sd]; y = kind_d["y"]; lo, hi = AL[al]; md = Q[:, MDI]; l_, h_ = Q[:, lo], Q[:, hi]
    if typ == "add":
        return np.maximum(l_ - y, y - h_)
    sc = np.sqrt(kind_d["DE"][sd]) if typ == "de" else 1.0
    return np.maximum((md - y) / np.maximum((md - l_) * sc, 1e-12), (y - md) / np.maximum((h_ - md) * sc, 1e-12))


def interval(kind_d, m, sd, al, f):
    base, typ = SPEC[m]; Q = kind_d["q"][base][sd]; lo, hi = AL[al]; md = Q[:, MDI]; l_, h_ = Q[:, lo], Q[:, hi]
    if typ is None:
        return l_, h_
    if typ == "add":
        return l_ - f, h_ + f
    sc = np.sqrt(kind_d["DE"][sd]) if typ == "de" else 1.0
    return md - f * sc * (md - l_), md + f * sc * (h_ - md)


def winkler(l_, h_, y, al):
    return (h_ - l_) + (2 / al) * np.clip(l_ - y, 0, None) + (2 / al) * np.clip(y - h_, 0, None)


def wq(s, w, K, al):
    """Storm-weighted pooled-CDF quantile: smallest s with sum_{s_i <= s} w_i / (K + 1) >= 1 - alpha (max score if unattainable)."""
    o = np.argsort(s); cs = np.cumsum(w[o]) / (K + 1); j = np.searchsorted(cs, 1 - al - 1e-12)
    return float(s[o][min(j, len(s) - 1)])


def factors(cal_s, cal_n, cal_storm, m, al, rule="pooled", rng=None):
    """Factor(s) from calibration scores: a float, or for Mondrian a per-bin array."""
    if SPEC[m][1] is None:
        return 1.0
    if rule == "storm_weighted":
        us, inv = np.unique(cal_storm, return_inverse=True); w = 1.0 / np.bincount(inv)[inv]; pooled = wq(cal_s, w, len(us), al)
    elif rule == "one_per_storm":
        o = np.lexsort((rng.random(len(cal_s)), cal_storm)); so = cal_storm[o]; pick = o[np.r_[True, so[1:] != so[:-1]]]
        pooled = scc.conformal_q(cal_s[pick], al); cal_s, cal_n = cal_s[pick], cal_n[pick]
    else:
        pooled = scc.conformal_q(cal_s, al)
    if SPEC[m][1] != "mondrian":
        return pooled
    b = bins_of(cal_n); return np.array([scc.conformal_q(cal_s[b == j], al) if (b == j).sum() >= NCAL else pooled for j in range(len(scc.CONF_BINS))])


def apply_f(kind_d, f, idx=None):
    n = kind_d["n"] if idx is None else kind_d["n"][idx]
    return f[bins_of(n)] if isinstance(f, np.ndarray) else np.full(len(n), f)


def halves_registered(Pt, sd):
    """J29's halves (J21): storms with 2-degree regions, rng [SEED, 21, sd]; storms without them get half 0 (array over Pt.U)."""
    us = np.unique(Pt.k["cell2"]["storm"]); half = np.zeros(len(us), int); half[np.random.default_rng([SEED, 21, sd]).permutation(len(us))[: len(us) // 2]] = 1
    out = np.zeros(len(Pt.U), int); out[np.searchsorted(Pt.U, us)] = half; return out


def halves_random(Pt, sd, j):
    half = np.zeros(len(Pt.U), int); half[np.random.default_rng([SEED, 121, sd, j]).permutation(len(Pt.U))[: len(Pt.U) // 2]] = 1
    return half


def crossfit(Pt, m, sd, al, hmap, rule="pooled", rng=None, kinds=None):
    """Per kind: (lower, upper) with each aggregate's factor from the other half's 2-degree regions."""
    c2 = Pt.k["cell2"]; s2 = score(c2, m, sd, al); h2 = hmap[c2["si"]]; out = {}
    fh = {h: factors(s2[h2 != h], c2["n"][h2 != h], c2["storm"][h2 != h], m, al, rule, rng) for h in (0, 1)}
    for kind in (kinds or Pt.k):
        d = Pt.k[kind]; hk = hmap[d["si"]]; f = np.empty(len(d["n"]))
        for h in (0, 1):
            ii = hk == h; f[ii] = apply_f(d, fh[h], ii)
        out[kind] = interval(d, m, sd, al, f)
    return out


def kind_specific(Pt, m, sd, al, hmap):
    out = {}
    for kind, d in Pt.k.items():
        s_ = score(d, m, sd, al); hk = hmap[d["si"]]; f = np.empty(len(s_))
        for h in (0, 1):
            fh = factors(s_[hk != h], d["n"][hk != h], d["storm"][hk != h], m, al); f[hk == h] = apply_f(d, fh, hk == h)
        out[kind] = interval(d, m, sd, al, f)
    return out


def simultaneous(Pt, m, sd, al, hmap):
    """Storm-level max score over the storm's 2-degree regions, 4-degree regions and whole storm; one factor (other half)."""
    S = np.full(len(Pt.U), -np.inf)
    for kind in SIM_KINDS:
        d = Pt.k[kind]; np.maximum.at(S, d["si"], score(d, m, sd, al))
    ok = np.isfinite(S); fh = {h: scc.conformal_q(S[ok & (hmap != h)], al) for h in (0, 1)}; out = {}
    for kind in Pt.k:
        d = Pt.k[kind]; hk = hmap[d["si"]]; out[kind] = interval(d, m, sd, al, np.where(hk == 0, fh[0], fh[1]))
    return out, fh


def storm_cover(Pt, ints):
    """Per storm with SIM_KINDS aggregates: all covered (bool) and number of misses."""
    allc = np.ones(len(Pt.U), bool); miss = np.zeros(len(Pt.U), int); has = np.zeros(len(Pt.U), bool)
    for kind in SIM_KINDS:
        d = Pt.k[kind]; l_, h_ = ints[kind]; cv = (l_ <= d["y"]) & (d["y"] <= h_)
        np.logical_and.at(allc, d["si"], cv); np.add.at(miss, d["si"], (~cv).astype(int)); has[d["si"]] = True
    return allc[has], miss[has]


def prospective(Pt, Ptr, m, sd, al):
    c2 = Ptr.k["cell2"]; s2 = score(c2, m, sd, al); f = factors(s2, c2["n"], c2["storm"], m, al)
    return {kind: interval(d, m, sd, al, apply_f(d, f)) for kind, d in Pt.k.items()}, f


def online(Pt, Ptr, m, sd, al, forward, aci_gamma=None):
    """Storms in time order; factor from training 2-degree scores plus earlier test storms' 2-degree scores (ACI: level adapts)."""
    if SPEC[m][1] in (None, "mondrian"):
        return None
    hist = list(score(Ptr.k["cell2"], m, sd, al)); c2 = Pt.k["cell2"]; s2 = score(c2, m, sd, al)
    T = np.full(len(Pt.U), np.inf)
    for d in Pt.k.values():
        np.minimum.at(T, d["si"], d["time"])
    order = Pt.U[np.argsort(T if forward else -T, kind="stable")].tolist(); fac = {}; a_t = al; idx2 = {}
    for i, st in enumerate(c2["storm"].tolist()):
        idx2.setdefault(st, []).append(i)
    for st in order:
        h = np.sort(np.asarray(hist))
        if aci_gamma is None:
            fac[st] = scc.conformal_q(h, al)
        else:
            lev = 1 - a_t
            fac[st] = float(h[-1]) * 10 if lev >= 1 else (float(np.quantile(h, max(lev, 0.0), method="higher")) if lev > 0 else 0.0)
        if st in idx2:
            new = s2[idx2[st]]
            if aci_gamma is not None:
                err = float((new > fac[st]).mean()); a_t = a_t + aci_gamma * (al - err)
            hist.extend(new.tolist())
    F = np.array([fac[int(s)] for s in Pt.U])
    return {kind: interval(d, m, sd, al, F[d["si"]]) for kind, d in Pt.k.items()}


def summarize(Pt, ints, al):
    out = {}
    for kind, (l_, h_) in ints.items():
        d = Pt.k[kind]; y = d["y"]; cv = (l_ <= y) & (y <= h_); wk = winkler(l_, h_, y, al)
        out[kind] = dict(cov=float(cv.mean()), cov_storm_w=float((cv * d["wst"]).sum() / len(d["us"])),
                         wid=float((h_ - l_).mean()), wk=float(wk.mean()), cw_wk=float((wk * d["T0"]).sum() / d["T0"].sum()), n=int(len(y)))
    return out


def per_storm_wk(Pt, ints, al, kind):
    """Per-storm Winkler sums placed on Pt.U (zeros elsewhere)."""
    d = Pt.k[kind]; l_, h_ = ints[kind]; out = np.zeros(len(Pt.U)); np.add.at(out, d["si"], winkler(l_, h_, d["y"], al)); return out


def boot_gain(x, y, seed):
    pt = 1 - x.sum() / y.sum(); rng = np.random.default_rng(seed); k = len(x); d = np.empty(B)
    for t in range(B):
        i = rng.integers(0, k, k); d[t] = 1 - x[i].sum() / y[i].sum()
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def boot_diff(x, seed):
    """mean of per-storm differences with a storm bootstrap."""
    rng = np.random.default_rng(seed); k = len(x); d = np.array([x[rng.integers(0, k, k)].mean() for _ in range(B)])
    return [float(x.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def mean_sd(vals):
    a = np.array(vals); return [float(a.mean()), float(a.std()), float(np.quantile(a, .025)), float(np.quantile(a, .975))]


def pinball(x, y, tau):
    return tau * np.clip(y - x, 0, None) + (1 - tau) * np.clip(x - y, 0, None)


def one_sided(kind_d, m, sd, tau, f):
    base, typ = SPEC[m]; Q = kind_d["q"][base][sd]; md, qt = Q[:, MDI], Q[:, TAU[tau]]
    if typ is None:
        return qt
    if typ == "add":
        return qt + f
    sc = np.sqrt(kind_d["DE"][sd]) if typ == "de" else 1.0
    return md + f * sc * (qt - md)


def one_sided_score(kind_d, m, sd, tau):
    base, typ = SPEC[m]; Q = kind_d["q"][base][sd]; md, qt = Q[:, MDI], Q[:, TAU[tau]]; y = kind_d["y"]
    if typ == "add":
        return y - qt
    sc = np.sqrt(kind_d["DE"][sd]) if typ == "de" else 1.0
    return (y - md) / np.maximum((qt - md) * sc, 1e-12)


def one_sided_factor(s_, n_, m, tau):
    if SPEC[m][1] is None:
        return 1.0
    pooled = scc.conformal_q(s_, 1 - tau)
    if SPEC[m][1] != "mondrian":
        return pooled
    b = bins_of(n_); return np.array([scc.conformal_q(s_[b == j], 1 - tau) if (b == j).sum() >= NCAL else pooled for j in range(len(scc.CONF_BINS))])


def energy_variogram(X, y):
    """X [M, d] scenarios, y [d]: energy score and variogram score (p = 0.5, unit weights)."""
    es = np.linalg.norm(X - y, axis=1).mean() - 0.5 * np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1).mean()
    i, j = np.triu_indices(len(y), 1); vs = ((np.abs(y[i] - y[j]) ** 0.5 - (np.abs(X[:, i] - X[:, j]) ** 0.5).mean(0)) ** 2).sum()
    return es, vs


def run_split(split):
    Z = np.load(PARTS / f"PHX_{split}.npz"); meta = json.loads((PARTS / f"PHX_{split}_meta.json").read_text()); seeds = meta["seeds_done"]
    Pt, Ptr = P(Z, "test", seeds), P(Z, "train", seeds); res = dict(groups_test=meta["groups_test"], groups_train=meta["groups_train"])
    kinds = list(Pt.k); fwd = split == "J4"
    # PH4 + PH6 + PH7: in-period random splits, prospective, online, ACI (all seeds)
    acc = {sch: {m: {str(al): {k: [] for k in kinds} for al in AL} for m in BASE} for sch in ("inperiod", "prospective", "online", "aci")}
    psw = {m: {str(al): {k: np.zeros(len(Pt.U)) for k in ("cell2", "storm", "state")} for al in AL} for m in BASE}; npsw = 0
    shape = {m: {str(al): {K: [] for K in (5, 10, 20)} for al in AL} for m in BASE}
    pf = {m: {str(al): [] for al in AL} for m in BASE}
    for sd in seeds:
        for al in AL:
            for m in BASE:
                for j in range(NSPLIT):
                    hm = halves_random(Pt, sd, j); ints = crossfit(Pt, m, sd, al, hm); sm = summarize(Pt, ints, al)
                    for k in kinds:
                        acc["inperiod"][m][str(al)][k].append(sm[k])
                    for k in ("cell2", "storm", "state"):
                        psw[m][str(al)][k] += per_storm_wk(Pt, ints, al, k)
                    for K in (5, 10, 20):
                        dc, dr = Pt.k.get(f"compact{K}"), Pt.k.get(f"corridor{K}")
                        if dc is None or not len(dc["n"]):
                            continue
                        cc = (ints[f"compact{K}"][0] <= dc["y"]) & (dc["y"] <= ints[f"compact{K}"][1]); cr = (ints[f"corridor{K}"][0] <= dr["y"]) & (dr["y"] <= ints[f"corridor{K}"][1])
                        assert np.array_equal(dc["storm"], dr["storm"])
                        shape[m][str(al)][K].append(cc.astype(float) - cr.astype(float))
                ints, f = prospective(Pt, Ptr, m, sd, al); sm = summarize(Pt, ints, al)
                for k in kinds:
                    acc["prospective"][m][str(al)][k].append(sm[k])
                pf[m][str(al)].append(f if not isinstance(f, np.ndarray) else f.tolist())
                for sch, g in (("online", None), ("aci", 0.005)):
                    o = online(Pt, Ptr, m, sd, al, fwd, g)
                    if o is not None:
                        sm = summarize(Pt, o, al)
                        for k in kinds:
                            acc[sch][m][str(al)][k].append(sm[k])
        print(f"  {split} seed {sd}: PH4/PH6/PH7 done", flush=True)
    tab = {}
    for sch, A_ in acc.items():
        tab[sch] = {m: {al: {k: ({f: mean_sd([x[f] for x in v]) for f in ("cov", "cov_storm_w", "wid", "wk", "cw_wk")} if v else None) for k, v in d2.items()}
                        for al, d2 in d1.items()} for m, d1 in A_.items()}
    res["PH4_PH6"] = tab; res["PH4_prospective_factors"] = pf
    gains = {}
    for al in AL:
        for k in ("cell2", "storm", "state"):
            sel = np.zeros(len(Pt.U), bool); sel[Pt.k[k]["ui"]] = True
            gains[f"{al}|{k}"] = {f"C3_vs_{m}": boot_gain(psw["C3"][str(al)][k][sel], psw[m][str(al)][k][sel], SEED + 141) for m in BASE if m != "C3"}
    res["PH6_seed_split_averaged_gains"] = gains
    res["PH7_compact_minus_corridor"] = {m: {al: {str(K): (boot_diff(np.mean(np.array(v), 0), SEED + 151) if v else None) for K, v in d2.items()}
                                             for al, d2 in d1.items()} for m, d1 in shape.items()}
    # PH5: calibration rules (random splits, alpha 0.10, C3 / DEC / CONF1 / CONF)
    rules = {}
    for m in ("C3", "DEC", "CONF1", "CONF", "C3P"):
        R_ = {r: {k: [] for k in kinds} for r in ("pooled", "storm_weighted", "one_per_storm", "kind_specific", "simultaneous")}; simcov, simfac, misses = [], [], []
        for sd in seeds:
            for j in range(NSPLIT):
                hm = halves_random(Pt, sd, j); rng = np.random.default_rng([SEED, 131, sd, j])
                for r in ("pooled", "storm_weighted", "one_per_storm"):
                    sm = summarize(Pt, crossfit(Pt, m, sd, 0.10, hm, r, rng), 0.10)
                    for k in kinds:
                        R_[r][k].append(sm[k])
                sm = summarize(Pt, kind_specific(Pt, m, sd, 0.10, hm), 0.10)
                for k in kinds:
                    R_["kind_specific"][k].append(sm[k])
                if SPEC[m][1] in ("stretch", "de"):
                    ints, fh = simultaneous(Pt, m, sd, 0.10, hm); sm = summarize(Pt, ints, 0.10); simfac.append(float(np.mean(list(fh.values()))))
                    for k in kinds:
                        R_["simultaneous"][k].append(sm[k])
                    ac, _ = storm_cover(Pt, ints); simcov.append(float(ac.mean()))
                    _, mi = storm_cover(Pt, crossfit(Pt, m, sd, 0.10, hm)); misses.append(np.bincount(np.minimum(mi, 5), minlength=6) / len(mi))
        rules[m] = {r: {k: ({f: mean_sd([x[f] for x in v]) for f in ("cov", "cov_storm_w", "wk")} if v else None) for k, v in d1.items()} for r, d1 in R_.items()}
        if simcov:
            rules[m]["simultaneous_all_covered"] = mean_sd(simcov); rules[m]["simultaneous_factor"] = mean_sd(simfac)
            rules[m]["pooled_misses_per_storm_0to5plus"] = np.mean(misses, 0).tolist()
    res["PH5_rules"] = rules
    # PH8: pivotality (KS between 2-degree and other kinds' scores), test (descriptive) and training (predictive)
    piv = {}
    for per, PP in (("test", Pt), ("train", Ptr)):
        for m in ("C3", "C3P", "DEC", "CONF1"):
            for al in (0.10,):
                ks = {k: [] for k in PP.k if k != "cell2"}
                for sd in seeds:
                    s2 = score(PP.k["cell2"], m, sd, al)
                    for k in ks:
                        if len(PP.k[k]["n"]) >= 20:
                            ks[k].append(ks_2samp(s2, score(PP.k[k], m, sd, al)).statistic)
                piv[f"{per}|{m}|{al}"] = {k: (mean_sd(v) if v else None) for k, v in ks.items()}
    res["PH8_KS"] = piv
    # PH9: one-sided newsvendor (registered halves per seed, and prospective)
    nv = {}
    for tau in TAU:
        for m in ("IND", "C3R", "CONF1", "CONF", "CQR", "COCQR", "DEC", "C3", "C3P"):
            for sch in ("inperiod", "prospective"):
                vals = {k: [] for k in kinds}; per_storm = {k: [] for k in ("cell2", "storm", "state")}
                for sd in seeds:
                    if sch == "inperiod":
                        hm = halves_registered(Pt, sd); c2 = Pt.k["cell2"]; s2 = one_sided_score(c2, m, sd, tau); h2 = hm[c2["si"]]
                        fh = {h: one_sided_factor(s2[h2 != h], c2["n"][h2 != h], m, tau) for h in (0, 1)}
                    else:
                        c2 = Ptr.k["cell2"]; s2 = one_sided_score(c2, m, sd, tau); fp = one_sided_factor(s2, c2["n"], m, tau)
                    for k, d in Pt.k.items():
                        if sch == "inperiod":
                            hk = hm[d["si"]]; f = np.empty(len(d["n"]))
                            for h in (0, 1):
                                f[hk == h] = apply_f(d, fh[h], hk == h)
                        else:
                            f = apply_f(d, fp)
                        x = one_sided(d, m, sd, tau, f); c = pinball(x, d["y"], tau)
                        vals[k].append(dict(cost=float(c.mean()), cw_cost=float((c * d["T0"]).sum() / d["T0"].sum()), cov=float((d["y"] <= x).mean())))
                        if k in per_storm:
                            per_storm[k].append(np.bincount(d["inv"], c, minlength=len(d["us"])))
                nv[f"{tau}|{m}|{sch}"] = {k: {f_: mean_sd([x[f_] for x in v]) for f_ in ("cost", "cw_cost", "cov")} for k, v in vals.items()}
                nv[f"{tau}|{m}|{sch}|_storm_costs"] = {k: np.mean(v, 0) for k, v in per_storm.items()}
    nvg = {}
    for tau in TAU:
        for sch in ("inperiod", "prospective"):
            for k in ("cell2", "storm", "state"):
                c3 = nv[f"{tau}|C3|{sch}|_storm_costs"][k]
                nvg[f"{tau}|{sch}|{k}"] = {f"C3_vs_{m}": boot_gain(c3, nv[f"{tau}|{m}|{sch}|_storm_costs"][k], SEED + 161) for m in ("IND", "CONF1", "CONF", "CQR", "COCQR", "DEC", "C3P")}
    res["PH9_newsvendor"] = {k: v for k, v in nv.items() if not k.endswith("_storm_costs")}; res["PH9_gains"] = nvg
    # PH10 / PH11 / extra baselines (seeds 0-1, registered halves)
    jt, ext = {}, {}
    s01 = [s for s in seeds if s in (0, 1)]
    for sd in s01:
        hm = halves_registered(Pt, sd); c2 = Pt.k["cell2"]
        for m in BASE + EXTRA01:
            for al in AL:
                sm = summarize(Pt, crossfit(Pt, m, sd, al, hm), al); ext.setdefault(m, {}).setdefault(str(al), []).append(sm)
        us = np.unique(c2["storm"]); fac = {}
        for m in ("C3", "C3P", "CONF", "ATCC"):
            s2 = score(c2, m, sd, 0.10); h2 = hm[c2["si"]]
            fac[m] = {h: factors(s2[h2 != h], c2["n"][h2 != h], c2["storm"][h2 != h], m, 0.10) for h in (0, 1)}
        sc_ = {}
        for st in us:
            ii = np.flatnonzero(c2["storm"] == st)
            if len(ii) < 2:
                continue
            y = c2["y"][ii]; h = int(hm[np.searchsorted(Pt.U, st)])
            for m in ("IND", "C3R", "C3", "C3P", "CONF", "ATC", "ATCC", "NFC"):
                base = SPEC[m][0]; X = c2["full"][base][sd][ii].T
                if SPEC[m][1] is not None:
                    f = fac[m][h]; f = f[bins_of(c2["n"][ii])] if isinstance(f, np.ndarray) else np.full(len(ii), f)
                    md = np.median(X, 0); X = md + f * (X - md)
                sc_.setdefault(m, []).append(energy_variogram(X, y))
        jt[str(sd)] = {m: np.array(v) for m, v in sc_.items()}
    if jt:
        jout = {}
        for m in jt[str(s01[0])]:
            E_ = np.mean([jt[str(sd)][m] for sd in s01], 0); jout[m] = dict(es=float(E_[:, 0].mean()), vs=float(E_[:, 1].mean()))
        C3j = np.mean([jt[str(sd)]["C3"] for sd in s01], 0)
        for m in jout:
            if m != "C3":
                O = np.mean([jt[str(sd)][m] for sd in s01], 0); jout[m]["C3_gain_es"] = boot_gain(C3j[:, 0], O[:, 0], SEED + 171); jout[m]["C3_gain_vs"] = boot_gain(C3j[:, 1], O[:, 1], SEED + 172)
        res["PH10_joint"] = jout
    res["PH10_11_extra_registered_halves"] = {m: {al: {k: {f: float(np.mean([x[k][f] for x in v])) for f in ("cov", "wk", "cw_wk", "wid")} for k in kinds} for al, v in d1.items()}
                                              for m, d1 in ext.items()}
    res["PH12_county"] = meta.get("county"); res["correlogram"] = meta["correlogram"]; res["test_refit"] = meta.get("test_refit"); res["test_pit"] = meta.get("test_pit")
    return res


def main():
    out = {"design": "notes/SCC_20261220_ZH.md (PH4-PH12, post hoc, registered 2026-12-20 02:00)"}
    for sp in (_ARGS or SPLITS):
        out[sp] = run_split(sp); print(f"{sp} done", flush=True)
    OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
