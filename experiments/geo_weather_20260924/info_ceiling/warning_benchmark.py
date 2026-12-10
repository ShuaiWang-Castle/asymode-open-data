"""N4 (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): pre-storm severe-outage warning benchmark, registered
origin, severe = observed window peak >= 10%. Descriptive; existing held-out predictions only."""
from __future__ import annotations

import json

import numpy as np

from geo_evidence import fold_of_unit
from probe import OUT, RES, load_static
from score_dose import collect


def wauc(s, y, w):
    """Design-weighted Mann-Whitney AUC (ties count one half)."""
    pos, neg = y > 0, y == 0
    if not pos.any() or not neg.any():
        return np.nan
    o = np.argsort(s, kind="stable"); s_, y_, w_ = s[o], y[o], w[o]
    uniq, inv = np.unique(s_, return_inverse=True)
    wn = np.bincount(inv, weights=w_ * (y_ == 0)); wp = np.bincount(inv, weights=w_ * (y_ > 0))
    below = np.concatenate([[0], np.cumsum(wn)[:-1]])
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def main() -> None:
    s = load_static(); n = len(s["w"])
    w, reg, sysv, peak = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    sev = (peak >= .10).astype(float)
    ev = np.load(OUT / "event_oof.npz")
    scores = {"host": collect("v1_host_s0", n)[0], "hostF": collect("v1_hostf_s0", n)[0], "Zhu": collect("v1_zhu_s0", n)[0]}
    scores = {k: np.nanmax(v, 1) for k, v in scores.items()}
    scores["GBM_M1"], scores["GBM_M5"] = ev["M1_prob"].astype(float), ev["M5_prob"].astype(float)
    regs = sorted(set(reg))
    clim = np.zeros(n); fold = fold_of_unit(n)
    for k in range(1, 6):                                            # regime climatology: share severe in the other folds
        for r in regs:                                               # (constant within storm; informative for pooled AUC only)
            te, tr = (fold == k) & (reg == r), (fold != k) & (reg == r)
            if te.any():
                clim[te] = np.average(sev[tr], weights=w[tr])
    scores["CLIM"] = clim
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[idx[q][0]] for q in systems}
    rng = np.random.default_rng(20261210)
    by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    ok_all = np.all([np.isfinite(v) for v in scores.values()], 0)

    def stats(sc, sel_storms):
        ii = np.concatenate([idx[systems[q]] for q in sel_storms]); ii = ii[ok_all[ii]]
        res = {"auc": wauc(sc[ii], sev[ii], w[ii])}
        num, den, tp, fl, sv = 0.0, 0.0, 0.0, 0.0, 0.0
        for q in sel_storms:
            jj = idx[systems[q]]; jj = jj[ok_all[jj]]
            if sev[jj].any() and (sev[jj] == 0).any():
                a = wauc(sc[jj], sev[jj], w[jj]); num += a * len(jj); den += len(jj)
            k = int(np.ceil(0.1 * len(jj))); top = jj[np.argsort(-sc[jj], kind="stable")[:k]]
            tp += (w[top] * sev[top]).sum(); fl += w[top].sum(); sv += (w[jj] * sev[jj]).sum()
        res.update(within_storm_auc=num / den if den else np.nan, precision_top10=tp / fl if fl else np.nan, recall_top10=tp / sv if sv else np.nan)
        return res
    out = {"severe_units": int(sev.sum()), "units": int(ok_all.sum()), "arms": {}}
    allq = np.arange(len(systems))
    for name, sc in scores.items():
        pt = stats(sc, allq); bs = [stats(sc, d_) for d_ in draws[:1000]]
        row = {k: [float(pt[k]), float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))] for k in pt}
        if name.startswith("GBM") or name == "CLIM":
            row["brier"] = float(np.average((sc[ok_all] - sev[ok_all]) ** 2, weights=w[ok_all]))
        out["arms"][name] = row
        print(f"{name:7s} AUC {row['auc'][0]:.3f} [{row['auc'][1]:.3f},{row['auc'][2]:.3f}] | within-storm AUC {row['within_storm_auc'][0]:.3f} "
              f"[{row['within_storm_auc'][1]:.3f},{row['within_storm_auc'][2]:.3f}] | top-10% precision {row['precision_top10'][0]:.3f} recall {row['recall_top10'][0]:.3f}"
              + (f" | Brier {row['brier']:.4f}" if "brier" in row else ""), flush=True)
    base_rate = float(np.average(sev[ok_all], weights=w[ok_all])); out["severe_rate_weighted"] = base_rate
    print(f"weighted severe rate {base_rate:.4f}")
    (RES / "warning_benchmark.json").write_text(json.dumps(out, indent=1) + "\n")




def vh0() -> None:
    """VH0: host predicted peak + pre-frame outage history, two-stage weighted logistic regression, event folds."""
    from scipy.optimize import minimize
    from geo_evidence import fold_of_unit
    s = load_static(); n = len(s["w"])
    w, reg, sysv, peak = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    sev = (peak >= .10).astype(float); fold = fold_of_unit(n)
    hp = np.log(np.clip(np.nanmax(collect("v1_host_s0", n)[0], 1), 0, None) + 1e-3)
    R1 = (reg[:, None] == np.array(sorted(set(reg)))[None, :]).astype(float)
    Hr, Hn = np.log1p(np.clip(s["H"].astype(float), 0, None)), np.log1p(np.clip(s["Hp"].astype(float), 0, None))
    def with_missing(Hm):                       # missing history (no record, or no fraction columns): indicator columns,
        ind = np.c_[np.isnan(Hm[:, 0]), np.isnan(Hm[:, -1]) & ~np.isnan(Hm[:, 0])].astype(float)   # values imputed per fold
        return np.c_[Hm, ind]
    designs = {"BASE": np.c_[hp, R1], "VH": np.c_[hp, R1, with_missing(Hr)], "NULL": np.c_[hp, R1, with_missing(Hn)]}

    def fit_predict(X):
        P = np.zeros(n)
        for k in range(1, 6):
            tr, te = fold != k, fold == k
            Xk = np.where(np.isnan(X), np.nanmean(X[tr], 0)[None, :], X)                       # training-fold mean imputation (per fold)
            mu, sd = Xk[tr].mean(0), Xk[tr].std(0) + 1e-9; Z = (Xk - mu) / sd; Z[:, 1:1 + R1.shape[1]] = Xk[:, 1:1 + R1.shape[1]]
            A = np.c_[np.ones(n), Z]
            def nll(b):
                eta = A[tr] @ b; return (w[tr] * (np.logaddexp(0, eta) - sev[tr] * eta)).sum() / w[tr].sum() + 1e-3 * (b[1:] ** 2).sum()
            def grad(b):
                eta = A[tr] @ b; p_ = 1 / (1 + np.exp(-eta)); g = A[tr].T @ (w[tr] * (p_ - sev[tr])) / w[tr].sum(); g[1:] += 2e-3 * b[1:]; return g
            b = minimize(nll, np.zeros(A.shape[1]), jac=grad, method="L-BFGS-B").x
            P[te] = 1 / (1 + np.exp(-(A[te] @ b)))
        return P
    preds = {k: fit_predict(X) for k, X in designs.items()}
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[idx[q][0]] for q in systems}
    rng = np.random.default_rng(20261210)
    by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(1000)]

    def within(sc, sel, ww):
        num = den = 0.0
        for q in sel:
            jj = idx[systems[q]]
            if sev[jj].any() and (sev[jj] == 0).any():
                num += wauc(sc[jj], sev[jj], ww[jj]) * len(jj); den += len(jj)
        return num / den
    one = np.ones(n); allq = np.arange(len(systems)); out = {"arms": {}, "differences": {}}
    for k, P in preds.items():
        num = tp = fl = sv = 0.0
        for q in allq:
            jj = idx[systems[q]]; kk = int(np.ceil(.1 * len(jj))); top = jj[np.argsort(-P[jj], kind="stable")[:kk]]
            tp += (w[top] * sev[top]).sum(); fl += w[top].sum(); sv += (w[jj] * sev[jj]).sum()
        out["arms"][k] = dict(within_auc_w=within(P, allq, w), within_auc_u=within(P, allq, one), auc_w=wauc(P, sev, w),
                              precision_top10=tp / fl, recall_top10=tp / sv, brier=float(np.average((P - sev) ** 2, weights=w)))
    for a_, b_ in (("VH", "BASE"), ("VH", "NULL"), ("NULL", "BASE")):
        for lab, ww in (("w", w), ("u", one)):
            pt = within(preds[a_], allq, ww) - within(preds[b_], allq, ww)
            bs = [within(preds[a_], d_, ww) - within(preds[b_], d_, ww) for d_ in draws]
            out["differences"][f"{a_}_vs_{b_}_within_auc_{lab}"] = [float(pt), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    # supplementary (added after VH0 was reported, registered 2026-12-10): customer-outage-hours in each storm's top 10%
    import pandas as pd
    from probe import FEAT, ROOT
    cust = pd.read_parquet(ROOT / "data" / "interim" / "eaglei_county_customers_2024.parquet")["customers"]
    cust.index = cust.index.astype(str).str.zfill(5)
    fips = np.load(FEAT, allow_pickle=False)["fips"].astype(str)
    CH = np.nan_to_num(cust.reindex(fips).to_numpy(float) * (s["m"].astype(float) * np.nan_to_num(s["y"].astype(float))).sum(1))

    def cov(sc, sel):
        c, t = [], []
        for q in sel:
            jj = idx[systems[q]]
            if CH[jj].sum() <= 0:
                continue
            kk = int(np.ceil(.1 * len(jj))); top = jj[np.argsort(-sc[jj], kind="stable")[:kk]]
            c.append(CH[top].sum() / CH[jj].sum()); t.append(CH[jj].sum())
        c, t = np.array(c), np.array(t)
        return np.array([c.mean(), (c * t).sum() / t.sum()])
    out["customer_hours_top10"] = {k: dict(zip(("storm_mean", "customer_hour_weighted"), map(float, cov(P, allq)))) for k, P in preds.items()}
    for a_, b_ in (("VH", "BASE"),):
        pt = cov(preds[a_], allq) - cov(preds[b_], allq); bs = np.array([cov(preds[a_], d_) - cov(preds[b_], d_) for d_ in draws])
        out["customer_hours_top10"][f"{a_}_minus_{b_}"] = {lab: [float(pt[j]), float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975))]
                                                         for j, lab in enumerate(("storm_mean", "customer_hour_weighted"))}
    print("customer-hours top 10%:", json.dumps(out["customer_hours_top10"]))
    dw = out["differences"]
    out["verdict"] = "proceed to VH1" if all(dw[f"VH_vs_{b}_within_auc_w"][0] >= .02 and dw[f"VH_vs_{b}_within_auc_w"][1] > 0 for b in ("BASE", "NULL")) else "stop"
    for k, r in out["arms"].items():
        print(k, {kk: round(v, 4) for kk, v in r.items()})
    for k, v in dw.items():
        print(k, [round(x, 4) for x in v])
    print("verdict:", out["verdict"])
    (RES / "warning_vh0.json").write_text(json.dumps(out, indent=1) + "\n")


def vh0c() -> None:
    """VH0c (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): history beyond the host's own six county-context
    inputs (log customers, RUCC, log population density, co-op share, log1p utilities, log1p SAIDI)."""
    import pandas as pd
    import screen
    from scipy.optimize import minimize
    from geo_evidence import fold_of_unit
    from probe import FEAT, ROOT
    s = load_static(); n = len(s["w"])
    w, reg, sysv, peak = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    sev = (peak >= .10).astype(float); fold = fold_of_unit(n)
    F = screen.load("v1D"); names = list(F["recovery_features"].astype(str))
    cj = [names.index(c) for c in ("log_cust", "rucc", "log_pop_density", "coop_share", "log1p_n_utilities", "log1p_saidi")]
    Cx = F["xr"][:, 0, cj].astype(float)
    hp = np.log(np.clip(np.nanmax(collect("v1_host_s0", n)[0], 1), 0, None) + 1e-3)
    R1 = (reg[:, None] == np.array(sorted(set(reg)))[None, :]).astype(float)
    Hr = np.log1p(np.clip(s["H"].astype(float), 0, None))
    ind = np.c_[np.isnan(Hr[:, 0]), np.isnan(Hr[:, -1]) & ~np.isnan(Hr[:, 0])].astype(float)
    designs = {"BASE": np.c_[hp, R1], "BASE_C": np.c_[hp, R1, Cx], "VH_C": np.c_[hp, R1, Cx, Hr, ind]}

    def fit_predict(X):
        P = np.zeros(n)
        for k in range(1, 6):
            tr, te = fold != k, fold == k
            Xk = np.where(np.isnan(X), np.nanmean(X[tr], 0)[None, :], X)
            mu, sd = Xk[tr].mean(0), Xk[tr].std(0) + 1e-9; Z = (Xk - mu) / sd; Z[:, 1:1 + R1.shape[1]] = Xk[:, 1:1 + R1.shape[1]]
            A = np.c_[np.ones(n), Z]

            def nll(b):
                eta = A[tr] @ b; return (w[tr] * (np.logaddexp(0, eta) - sev[tr] * eta)).sum() / w[tr].sum() + 1e-3 * (b[1:] ** 2).sum()

            def grad(b):
                eta = A[tr] @ b; p_ = 1 / (1 + np.exp(-eta)); g = A[tr].T @ (w[tr] * (p_ - sev[tr])) / w[tr].sum(); g[1:] += 2e-3 * b[1:]; return g
            b = minimize(nll, np.zeros(A.shape[1]), jac=grad, method="L-BFGS-B").x
            P[te] = 1 / (1 + np.exp(-(A[te] @ b)))
        return P
    preds = {k: fit_predict(X) for k, X in designs.items()}
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[idx[q][0]] for q in systems}
    rng = np.random.default_rng(20261210); by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(1000)]
    cust = pd.read_parquet(ROOT / "data" / "interim" / "eaglei_county_customers_2024.parquet")["customers"]
    cust.index = cust.index.astype(str).str.zfill(5)
    fips = np.load(FEAT, allow_pickle=False)["fips"].astype(str)
    CH = np.nan_to_num(cust.reindex(fips).to_numpy(float) * (s["m"].astype(float) * np.nan_to_num(s["y"].astype(float))).sum(1))

    def within(sc, sel, ww):
        num = den = 0.0
        for q in sel:
            jj = idx[systems[q]]
            if sev[jj].any() and (sev[jj] == 0).any():
                num += wauc(sc[jj], sev[jj], ww[jj]) * len(jj); den += len(jj)
        return num / den

    def cov(sc, sel):
        c, t = [], []
        for q in sel:
            jj = idx[systems[q]]
            if CH[jj].sum() <= 0:
                continue
            kk = int(np.ceil(.1 * len(jj))); top = jj[np.argsort(-sc[jj], kind="stable")[:kk]]
            c.append(CH[top].sum() / CH[jj].sum()); t.append(CH[jj].sum())
        c, t = np.array(c), np.array(t)
        return np.array([c.mean(), (c * t).sum() / t.sum()])
    one = np.ones(n); allq = np.arange(len(systems)); out = {"arms": {}, "differences": {}}
    for k, P in preds.items():
        cv = cov(P, allq)
        out["arms"][k] = dict(within_auc_w=within(P, allq, w), within_auc_u=within(P, allq, one), auc_w=wauc(P, sev, w),
                              brier=float(np.average((P - sev) ** 2, weights=w)), customer_hours_top10_storm_mean=float(cv[0]),
                              customer_hours_top10_weighted=float(cv[1]))
    for a_, b_ in (("VH_C", "BASE_C"), ("BASE_C", "BASE")):
        for lab, ww in (("w", w), ("u", one)):
            pt = within(preds[a_], allq, ww) - within(preds[b_], allq, ww)
            bs = [within(preds[a_], d_, ww) - within(preds[b_], d_, ww) for d_ in draws]
            out["differences"][f"{a_}_vs_{b_}_within_auc_{lab}"] = [float(pt), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        pt = cov(preds[a_], allq) - cov(preds[b_], allq); bs = np.array([cov(preds[a_], d_) - cov(preds[b_], d_) for d_ in draws])
        out["differences"][f"{a_}_vs_{b_}_customer_hours"] = {lab: [float(pt[j]), float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975))]
                                                            for j, lab in enumerate(("storm_mean", "weighted"))}
    d = out["differences"]["VH_C_vs_BASE_C_within_auc_w"]
    out["verdict"] = "history carries vulnerability beyond size and context" if d[0] >= .02 and d[1] > 0 else "VH0 gain = county context the host does not use"
    for k, r in out["arms"].items():
        print(k, {kk: round(v, 4) for kk, v in r.items()})
    for k, v in out["differences"].items():
        print(k, [round(x, 4) for x in v] if isinstance(v, list) else {kk: [round(x, 4) for x in vv] for kk, vv in v.items()})
    print("verdict:", out["verdict"])
    (RES / "warning_vh0c.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    {"bench": main, "vh0": vh0, "vh0c": vh0c}[sys.argv[1] if len(sys.argv) > 1 else "bench"]()
