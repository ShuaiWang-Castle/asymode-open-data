"""Post hoc PH22-PH27 and PH29 (notes/SCC_20261220_ZH.md, registered 2026-12-20 04:02 before running; descriptive only, no verdict
of J29 or J30 changes). Stored arrays only: hindcast origin PHX_{split}.npz, daily origin RTX_{split}.npz; ten seeds; prospective
calibration on training-period 2-degree regions unless stated; storm bootstrap (hindcast) or event-chain bootstrap (daily), B = 2000,
seeds averaged first.
  PH22 ex-ante (training-only) design-effect law, against nominal and the in-sample check; noise floor; origin-level call
  PH23 size axis: whole storms by size class and all kinds pooled by aggregate size class
  PH24 storms with >= 30 counties: controls (C3P, DEC, CONF, MDE, KIND, new baselines) and C3 with b at 0.015 / 0.039 (hindcast)
  PH25 new same-family baselines: MDE (hindcast), CC and CCn (plug-in conditional calibration), WCP (covariate-shift weighted CP)
  PH26 TE with intervals, drift-robust TE_rel, aggregate-weighted TE_w, and the binomial noise floor
  PH27 kind-to-kind transfer matrix for CONF1, DEC and C3 with the ex-ante law prediction
  PH29 online calibration at the daily origin (J4 forward in time, J11 backward)
  python rt_ph3.py [smoke]   -> results/v1/info_ceiling/rt_ph3.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import binom, spearmanr

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import scc_ext_eval as E  # noqa: E402
import rt_eval as RE  # noqa: E402
from sklearn.linear_model import LogisticRegression, QuantileRegressor  # noqa: E402

OUT = E.RES / "rt_ph3.json"
SMOKE = bool(_ARGS) and _ARGS[0] == "smoke"
SEEDS = (0,) if SMOKE else tuple(range(10))
B = 50 if SMOKE else 2000
ALS = (0.10,) if SMOKE else (0.05, 0.10, 0.15, 0.20)
Z90 = float(ndtri(0.95))
BASE_H = ("IND", "CONF1", "CONF", "CQR", "COCQR", "DEC", "C3P", "C3")
BASE_D = BASE_H + ("SEC",)
NEW = ("MDE", "CC", "CCn", "WCP", "KIND")
BVAR = ("C3b015", "C3b039")
CAL = ("CONF1", "CONF", "MDE", "CQR", "COCQR", "CC", "CCn", "WCP", "KIND", "DEC", "C3P", "C3")
SIZE_STORM = (10, 30)
SIZE_ALL = (10, 20, 50)


# ---------------------------------------------------------------- new interval methods (PH25)
def _feat(d, sd, m):
    ln = np.log(d["n"].astype(float))
    return np.c_[np.ones(len(ln)), ln] if m == "CCn" else np.c_[np.ones(len(ln)), ln, np.log(np.maximum(d["DE"][sd], 1e-6))]


def _qr(X, s, q):
    return QuantileRegressor(quantile=q, alpha=0.0, fit_intercept=False, solver="highs").fit(X, s).coef_


_WCP_CACHE = {}


def _ratio(x_cal, x_tgt, key):
    """Density ratio target / calibration on standardized features by logistic regression (class-balance corrected)."""
    if key in _WCP_CACHE:
        return _WCP_CACHE[key]
    mu, sdv = x_cal.mean(0), x_cal.std(0) + 1e-9; a, b = (x_cal - mu) / sdv, (x_tgt - mu) / sdv
    X = np.r_[a, b]; y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(X, y); k = len(a) / max(len(b), 1)
    p_a, p_b = lr.predict_proba(a)[:, 1], lr.predict_proba(b)[:, 1]
    w_a = np.clip(p_a / np.maximum(1 - p_a, 1e-9), 1e-6, 1e6) * k; w_b = np.clip(p_b / np.maximum(1 - p_b, 1e-9), 1e-6, 1e6) * k
    _WCP_CACHE[key] = (w_a, w_b); return w_a, w_b


def _wq(s_cal, w_cal, w_test, al, cap=10.0):
    o = np.argsort(s_cal); s, c = s_cal[o], np.cumsum(w_cal[o]); tot = c[-1]
    j = np.searchsorted(c, (1 - al) * (tot + w_test) - 1e-12)
    return np.where(j < len(s), s[np.minimum(j, len(s) - 1)], cap)


def intervals(Pt, Ptr, m, sd, al, tag):
    if m in E.SPEC and m not in ("KIND", "MDE"):
        return E.prospective(Pt, Ptr, m, sd, al)[0]
    if m in ("KIND", "MDE"):
        return RE.intervals(Pt, Ptr, m, sd, al)
    c2 = Ptr.k["cell2"]; s2 = E.score(c2, "CONF1", sd, al); out = {}
    if m in ("CC", "CCn"):
        beta = _qr(_feat(c2, sd, m), s2, 1 - al)
        for kind, d in Pt.k.items():
            out[kind] = E.interval(d, "CONF1", sd, al, np.clip(_feat(d, sd, m) @ beta, 0.1, 10.0))
        return out
    if m == "WCP":
        xc = np.c_[np.log(c2["n"].astype(float)), np.log(np.maximum(c2["DE"][sd], 1e-6))]
        for kind, d in Pt.k.items():
            xt = np.c_[np.log(d["n"].astype(float)), np.log(np.maximum(d["DE"][sd], 1e-6))]
            w_c, w_t = _ratio(xc, xt, (tag, kind, sd, id(Pt)))
            out[kind] = E.interval(d, "CONF1", sd, al, _wq(s2, w_c, w_t, al))
        return out
    raise KeyError(m)


# ---------------------------------------------------------------- accumulation and bootstrap
def accumulate(Pt, Ptr, methods, al, tag, seeds=SEEDS):
    acc = {}
    for m in methods:
        live = [d for d in list(Pt.k.values()) + list(Ptr.k.values()) if len(d["y"])]
        sds = [sd for sd in seeds if all(sd in d["q"].get(E.SPEC.get(m, ("IND",))[0], {}) for d in live)]
        if not sds:
            continue
        a = {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()}
        for sd in sds:
            for kind, (l_, h_) in intervals(Pt, Ptr, m, sd, al, tag).items():
                y = Pt.k[kind]["y"]; a[kind][0] += ((l_ <= y) & (y <= h_)) / len(sds); a[kind][1] += E.winkler(l_, h_, y, al) / len(sds)
        acc[m] = a
        acc[m]["_seeds"] = sds
    return acc


class Clusters:
    def __init__(self, ids, seed):
        self.ids = ids; self.U = np.unique(np.concatenate([v for v in ids.values() if len(v)]))
        self.ix = {k: np.searchsorted(self.U, v) for k, v in ids.items()}
        rng = np.random.default_rng([E.SEED, 222, seed, len(self.U)])
        self.W = np.stack([np.bincount(rng.integers(0, len(self.U), len(self.U)), minlength=len(self.U)) for _ in range(B)]).astype(float)

    def mean_boot(self, kind, v, mask=None):
        ix = self.ix[kind] if mask is None else self.ix[kind][mask]; v = v if mask is None else v[mask]
        s = np.bincount(ix, v, minlength=len(self.U)); c = np.bincount(ix, minlength=len(self.U)).astype(float)
        den = self.W @ c
        return (self.W @ s) / np.where(den > 0, den, np.nan), float(s.sum() / max(c.sum(), 1))


def ci(b, p):
    return [float(p), float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975))]


def noise_floor(ns, p=0.90):
    out = []
    for n in ns:
        k = np.arange(n + 1); out.append(float((binom.pmf(k, n, p) * np.abs(k / n - p)).sum()))
    return float(np.mean(out))


# ---------------------------------------------------------------- readings
def table_cell(Pt, acc, CL, al):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]; c3 = acc["C3"]
    big = Pt.k["storm"]["n"] >= 30; res = {}
    for m, a in acc.items():
        cb = {k: CL.mean_boot(k, a[k][0]) for k in kinds}; wb = {k: CL.mean_boot(k, a[k][1]) for k in kinds}; wc = {k: CL.mean_boot(k, c3[k][1]) for k in kinds}
        te_b = np.nanmean(np.stack([np.abs(cb[k][0] - (1 - al)) for k in tk]), 0); te_p = float(np.mean([abs(cb[k][1] - (1 - al)) for k in tk]))
        rel_b = np.nanmean(np.stack([np.abs(cb[k][0] - cb["cell2"][0]) for k in tk]), 0); rel_p = float(np.mean([abs(cb[k][1] - cb["cell2"][1]) for k in tk]))
        nk = np.array([len(Pt.k[k]["y"]) for k in tk], float); tew = float((nk * np.array([abs(cb[k][1] - (1 - al)) for k in tk])).sum() / nk.sum())
        mn_b = np.nanmin(np.stack([cb[k][0] for k in kinds]), 0); mn_p = float(min(cb[k][1] for k in kinds))
        dw_b = np.nanmean(np.stack([wb[k][0] / wc[k][0] - 1 for k in kinds]), 0) * 100; dw_p = float(np.mean([wb[k][1] / wc[k][1] - 1 for k in kinds]) * 100)
        sb = CL.mean_boot("storm", a["storm"][0], big)
        res[m] = dict(TE=ci(te_b, te_p), TE_rel=ci(rel_b, rel_p), TE_w=tew, Min=ci(mn_b, mn_p), storm=float(cb["storm"][1]), storm30=ci(sb[0], sb[1]),
                      dW=ci(dw_b, dw_p), cov={k: float(cb[k][1]) for k in kinds}, wk={k: float(wb[k][1]) for k in kinds}, seeds=a["_seeds"])
    res["_noise_floor_TE"] = noise_floor([len(Pt.k[k]["y"]) for k in tk], 1 - al)
    res["_n"] = {k: int(len(Pt.k[k]["y"])) for k in kinds}; res["_n_storm30"] = int(big.sum())
    # paired storm>=30 differences
    s30 = {}
    for m in ("CONF", "CONF1", "DEC", "C3P", "MDE", "CC", "CCn", "WCP", "KIND"):
        if m in acc:
            d = acc["C3"]["storm"][0] - acc[m]["storm"][0]; b, p = CL.mean_boot("storm", d, big); s30[m] = ci(b, p)
    res["_storm30_C3_minus"] = s30
    return res


def de_imp(cov, al=0.10):
    cov = np.clip(cov, 1e-6, 1 - 1e-6); return (ndtri(1 - al / 2) / ndtri((1 + cov) / 2)) ** 2


def factor_of(Ptr, m, sd, al, kind="cell2"):
    d = Ptr.k[kind]; return float(E.factors(E.score(d, m, sd, al), d["n"], d["storm"], m, al))


def ph22(Pt, Ptr, acc_te, acc_tr, CL, al=0.10):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"]) and k in Ptr.k and len(Ptr.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]
    z = ndtri(1 - al / 2); out = {}
    pi_tr = {k: float(acc_tr["IND"][k][0].mean()) for k in kinds}; pi_te = {k: float(acc_te["IND"][k][0].mean()) for k in kinds}
    det, dee = {k: float(de_imp(pi_tr[k], al)) for k in kinds}, {k: float(de_imp(pi_te[k], al)) for k in kinds}
    for m in ("C3", "CONF1"):
        pred_L, pred_Ls = {}, {}
        for k in kinds:
            d = Pt.k[k]; vals, vals_s = [], []
            for sd in SEEDS:
                q = factor_of(Ptr, m, sd, al); dm = d["DE"][sd] if m == "C3" else np.ones(len(d["y"]))
                vals.append(np.mean(2 * ndtr(q * z * np.sqrt(dm / det[k])) - 1)); vals_s.append(np.mean(2 * ndtr(q * z * np.sqrt(dm / dee[k])) - 1))
            pred_L[k], pred_Ls[k] = float(np.mean(vals)), float(np.mean(vals_s))
        obs = {k: float(acc_te[m][k][0].mean()) for k in kinds}; n2 = {k: float(acc_tr[m][k][0].mean()) for k in kinds}
        n3 = obs["cell2"]
        preds = dict(L=pred_L, N1={k: 1 - al for k in kinds}, N2=n2, Lstar=pred_Ls, N3={k: n3 for k in kinds})
        cb = {k: CL.mean_boot(k, acc_te[m][k][0])[0] for k in tk}
        mae = {nm: float(np.mean([abs(obs[k] - p[k]) for k in tk])) for nm, p in preds.items()}
        mae_b = {nm: np.nanmean(np.stack([np.abs(cb[k] - p[k]) for k in tk]), 0) for nm, p in preds.items() if nm in ("L", "N1", "N2")}
        diffs = {f"L-{nm}": ci(mae_b["L"] - mae_b[nm], mae["L"] - mae[nm]) for nm in ("N1", "N2")}
        nf = float(np.mean([sum(binom.pmf(j, len(Pt.k[k]["y"]), obs[k]) * abs(j / len(Pt.k[k]["y"]) - obs[k]) for j in range(len(Pt.k[k]["y"]) + 1)) for k in tk]))
        te_pred_L = float(np.mean([abs(pred_L[k] - (1 - al)) for k in tk])); te_pred_N2 = float(np.mean([abs(n2[k] - (1 - al)) for k in tk]))
        out[m] = dict(obs=obs, pred=preds, MAE=mae, MAE_diff=diffs, noise_floor=nf, TE_pred_law=te_pred_L, TE_pred_insample=te_pred_N2,
                      TE_obs=float(np.mean([abs(obs[k] - (1 - al)) for k in tk])))
    out["DE_imp_train"], out["DE_imp_test"], out["IND_train"], out["IND_test"] = det, dee, pi_tr, pi_te
    out["call"] = dict(law=("C3" if out["C3"]["TE_pred_law"] < out["CONF1"]["TE_pred_law"] else "CONF1"),
                       insample=("C3" if out["C3"]["TE_pred_insample"] < out["CONF1"]["TE_pred_insample"] else "CONF1"),
                       observed=("C3" if out["C3"]["TE_obs"] < out["CONF1"]["TE_obs"] else "CONF1"))
    return out


def size_class(n, edges):
    return np.searchsorted(np.asarray(edges), n, side="right")


def ph23(Pt, Ptr, acc_te, acc_tr, al=0.10):
    z = ndtri(1 - al / 2); out = {}
    q3 = {sd: factor_of(Ptr, "C3", sd, al) for sd in SEEDS}
    def block(sel_te, sel_tr):
        if sum(int(s.sum()) for s in sel_te.values()) == 0:
            return dict(n=0)
        r = {}
        for m, a in acc_te.items():
            v = np.concatenate([a[k][0][s] for k, s in sel_te.items()]); r[m] = float(v.mean()) if len(v) else None
        ind_te = r.get("IND"); ind_tr = np.concatenate([acc_tr["IND"][k][0][s] for k, s in sel_tr.items()])
        ind_tr = float(ind_tr.mean()) if len(ind_tr) else None
        dm = np.mean([np.concatenate([Pt.k[k]["DE"][sd][s] for k, s in sel_te.items()]).mean() for sd in SEEDS])
        res = dict(cov=r, n=int(sum(int(s.sum()) for s in sel_te.values())), IND_test=ind_te, IND_train=ind_tr, DEmod=float(dm))
        for nm, pi in (("post", ind_te), ("ante", ind_tr)):
            if pi is None:
                continue
            de = float(de_imp(pi, al)); res[f"DEimp_{nm}"] = de; res[f"rbar_{nm}"] = float(dm / de)
            res[f"predC3_{nm}"] = float(np.mean([np.mean(2 * ndtr(q3[sd] * z * np.sqrt(np.concatenate([Pt.k[k]["DE"][sd][s] for k, s in sel_te.items()]) / de)) - 1)
                                                for sd in SEEDS]))
        return res
    cs_te = size_class(Pt.k["storm"]["n"], SIZE_STORM); cs_tr = size_class(Ptr.k["storm"]["n"], SIZE_STORM)
    out["storm_by_size"] = {lab: block({"storm": cs_te == j}, {"storm": cs_tr == j}) for j, lab in enumerate(("<10", "10-29", ">=30"))}
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"]) and k in Ptr.k]
    out["all_by_size"] = {}
    for j, lab in enumerate(("5-9", "10-19", "20-49", ">=50")):
        out["all_by_size"][lab] = block({k: size_class(Pt.k[k]["n"], SIZE_ALL) == j for k in kinds}, {k: size_class(Ptr.k[k]["n"], SIZE_ALL) == j for k in kinds})
    return out


def ph27(Pt, Ptr, al=0.10):
    z = ndtri(1 - al / 2); kinds = [k for k in Pt.k if len(Pt.k[k]["y"]) and k in Ptr.k and len(Ptr.k[k]["y"]) >= 20]
    ind_tr = {}
    for k in kinds:
        v = []
        for sd in SEEDS:
            l_, h_ = E.interval(Ptr.k[k], "IND", sd, al, 1.0); v.append(((l_ <= Ptr.k[k]["y"]) & (Ptr.k[k]["y"] <= h_)).mean())
        ind_tr[k] = float(np.mean(v))
    det = {k: float(de_imp(ind_tr[k], al)) for k in kinds}; out = {"kinds": kinds}
    for m in ("CONF1", "DEC", "C3"):
        C, P, N2 = np.zeros((len(kinds), len(kinds))), np.zeros((len(kinds), len(kinds))), np.zeros((len(kinds), len(kinds)))
        for sd in SEEDS:
            for i, kc in enumerate(kinds):
                q = factor_of(Ptr, m, sd, al, kc)
                for j, kt in enumerate(kinds):
                    d, dt = Pt.k[kt], Ptr.k[kt]
                    l_, h_ = E.interval(d, m, sd, al, q); C[i, j] += ((l_ <= d["y"]) & (d["y"] <= h_)).mean() / len(SEEDS)
                    l2, h2 = E.interval(dt, m, sd, al, q); N2[i, j] += ((l2 <= dt["y"]) & (dt["y"] <= h2)).mean() / len(SEEDS)
                    dm = np.ones(len(d["y"])) if m == "CONF1" else d["DE"][sd]
                    P[i, j] += np.mean(2 * ndtr(q * z * np.sqrt(dm / det[kt])) - 1) / len(SEEDS)
        off = ~np.eye(len(kinds), dtype=bool)
        out[m] = dict(C=C.tolist(), P=P.tolist(), N2=N2.tolist(), spearman_P_C=float(spearmanr(P[off], C[off])[0]),
                      spearman_N2_C=float(spearmanr(N2[off], C[off])[0]), MAE_P=float(np.abs(P - C)[off].mean()),
                      MAE_nominal=float(np.abs(C - (1 - al))[off].mean()), MAE_N2=float(np.abs(N2 - C)[off].mean()))
    out["DE_imp_train"] = det
    return out


def ph24b(Pt, al=0.10):
    """PH24 amendment (registered before running): the b = 0.015 / 0.039 variants have no training arrays, so they and C3, CONF and
    CONF1 are compared under within-period cross-fitting on the registered halves (seeds 0-1), as in PH11; storms with >= 30 counties."""
    big = Pt.k["storm"]["n"] >= 30; out = {}
    for m in ("C3", "C3b015", "C3b039", "CONF", "CONF1"):
        v = []
        for sd in (0, 1):
            ints = E.crossfit(Pt, m, sd, al, E.halves_registered(Pt, sd)); l_, h_ = ints["storm"]; y = Pt.k["storm"]["y"]
            v.append((((l_ <= y) & (y <= h_))[big]).mean())
        out[m] = float(np.mean(v))
    out["n_storm30"] = int(big.sum())
    return out


def ph29(Pt, Ptr, forward, al=0.10):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]; out = {}
    for m in ("CONF1", "DEC", "C3", "CQR"):
        cov = {k: 0.0 for k in kinds}
        for sd in SEEDS:
            ints = E.online(Pt, Ptr, m, sd, al, forward)
            for k in kinds:
                l_, h_ = ints[k]; y = Pt.k[k]["y"]; cov[k] += ((l_ <= y) & (y <= h_)).mean() / len(SEEDS)
        out[m] = dict(cov=cov, TE=float(np.mean([abs(cov[k] - (1 - al)) for k in tk])), cell2=float(cov["cell2"]))
    return out


def main():
    out = {"design": "notes/SCC_20261220_ZH.md PH22-PH29 (registered 2026-12-20 04:02 before running; descriptive; no verdict changes)"}
    t0 = time.time()
    for origin, fn in (("hindcast", "PHX"), ("daily", "RTX")):
        for sp in (("J4",) if SMOKE else ("J4", "J11")):
            Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS)
            if origin == "hindcast":
                CL = Clusters({k: d["storm"] for k, d in Pt.k.items()}, 1); base = BASE_H
            else:
                CL = Clusters({k: Z[f"test|{k}|chain"] for k in Pt.k}, 2); base = BASE_D
            tag = f"{origin}{sp}"; r = {}
            meths = base + NEW
            acc = {al: accumulate(Pt, Ptr, meths if al == 0.10 else base + NEW, al, tag) for al in ALS}
            acc_tr = accumulate(Ptr, Ptr, ("IND", "C3", "CONF1"), 0.10, tag + "tr")
            r["table"] = {str(al): table_cell(Pt, acc[al], CL, al) for al in ALS}
            if SMOKE:
                print(origin, sp, "methods", sorted(acc[0.10]), "kinds", len(Pt.k), f"{time.time() - t0:.0f}s", flush=True); continue
            r["PH22"] = ph22(Pt, Ptr, acc[0.10], acc_tr, CL)
            r["PH23"] = ph23(Pt, Ptr, acc[0.10], accumulate(Ptr, Ptr, ("IND",), 0.10, tag + "tr2"))
            r["PH27"] = ph27(Pt, Ptr)
            if origin == "daily":
                r["PH29"] = ph29(Pt, Ptr, forward=(sp == "J4"))
            else:
                r["PH24b"] = ph24b(Pt)
            out.setdefault(origin, {})[sp] = r
            print(origin, sp, f"done {time.time() - t0:.0f}s", flush=True)
    if not SMOKE:
        OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
        print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
