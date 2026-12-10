"""Double dissociation of spatial scale (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md). Public panel D.

At origin +48 h, the same two information blocks - L, the county's own pre-frame outage history (local), and R, the
regional outage burden in three distance rings before the origin (regional) - are added to the same kind of base
(hostF's held-out forecast + regime) on two flows: damage (later severe onset of counties not yet out) and restoration
(speed of counties already out).  python dissociation.py  -> results/v1/info_ceiling/dissociation.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from geo_evidence import fold_of_unit
from probe import EXP, FEAT, RES, ROOT, load_static
from restoration_field import coords, dist
from score_dose import collect
from warning_benchmark import wauc

sys.path.insert(0, str(EXP))
SHIFT, HZ = 48, 96
SEED, NB, L2 = 20261210, 1000, 1e-3


def with_missing(Hm):
    ind = np.c_[np.isnan(Hm[:, 0]), np.isnan(Hm[:, -1]) & ~np.isnan(Hm[:, 0])].astype(float)
    return np.c_[Hm, ind]


def crossfit(X, t, w, fold, kind):
    """L2-penalised logistic (kind 'logit') or ridge (kind 'ridge') regression, event folds; per-fold mean imputation
    and standardisation; returns out-of-fold predictions."""
    from scipy.optimize import minimize
    P = np.zeros(len(t))
    for k in range(1, 6):
        tr, te = fold != k, fold == k
        Xk = np.where(np.isnan(X), np.nanmean(X[tr], 0)[None, :], X)
        Xk = np.nan_to_num(Xk)                                            # a column missing in the whole training fold
        mu, sd = Xk[tr].mean(0), Xk[tr].std(0); sd[sd < 1e-9] = 1.0
        A = np.c_[np.ones(len(t)), (Xk - mu) / sd]; wt = w[tr] / w[tr].sum()
        if kind == "ridge":
            pen = np.eye(A.shape[1]) * L2; pen[0, 0] = 0
            b = np.linalg.solve(A[tr].T @ (wt[:, None] * A[tr]) + pen, A[tr].T @ (wt * t[tr]))
            P[te] = A[te] @ b
        else:
            def nll(b):
                eta = A[tr] @ b; return (wt * (np.logaddexp(0, eta) - t[tr] * eta)).sum() + L2 * (b[1:] ** 2).sum()

            def grad(b):
                eta = A[tr] @ b; g = A[tr].T @ (wt * (1 / (1 + np.exp(-eta)) - t[tr])); g[1:] += 2 * L2 * b[1:]; return g
            b = minimize(nll, np.zeros(A.shape[1]), jac=grad, method="L-BFGS-B").x
            P[te] = 1 / (1 + np.exp(-(A[te] @ b)))
    return P


def main() -> None:
    import screen
    s = load_static(); n = len(s["w"])
    w, reg, sysv = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str)
    fold = fold_of_unit(n); fips = np.load(FEAT, allow_pickle=False)["fips"].astype(str)
    F0 = screen.load("v1D"); Fs = screen.shift_origin(F0, SHIFT)
    y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
    P = collect("v1r48_hostf_s0", n)[0][:, :HZ]
    R1 = (reg[:, None] == np.array(sorted(set(reg)))[None, :]).astype(float)
    # blocks
    Hm = np.log1p(np.clip(s["H"].astype(float), 0, None))
    L = with_missing(Hm)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); assert np.array_equal(zb["fips"].astype(str), fips)
    R = np.log1p(100 * np.nan_to_num(zb["rings"][:, int(zb["col_origin"]) + SHIFT - 1, :].astype(float)))
    u, first, inv = np.unique(fips, return_index=True, return_inverse=True)
    la, lo = coords(u); D = dist(la, lo, la, lo); K = np.exp(-D / 150.0) * ((D >= 50) & (D <= 150))
    Hc = Hm[first]; ok = ~np.isnan(Hc)
    Rh_c = np.where(K @ ok > 0, (K @ np.nan_to_num(Hc)) / np.maximum(K @ ok, 1e-12), np.nan)
    Rh = Rh_c[inv]
    G = s["G"].astype(float)
    blocks = {"L": L, "R": R, "LR": np.c_[L, R], "Rhist": Rh, "Ggeo": G}
    # rows
    obs96 = m[:, :HZ].sum(1) > 0
    quiet = (y0 < .01) & obs96 & ~np.isnan(P).any(1)
    zdam = (np.where(m[:, :HZ] > 0, y[:, :HZ], 0).max(1) >= .10).astype(float)
    n24 = m[:, :24].sum(1); out_ = (y0 >= .01) & (n24 >= 12) & ~np.isnan(P).any(1)
    r24 = (m[:, :24] * y[:, :24]).sum(1) / np.maximum(n24, 1) / np.maximum(y0, 1e-9)
    r24h = (m[:, :24] * P[:, :24]).sum(1) / np.maximum(n24, 1) / np.maximum(y0, 1e-9)
    lg = lambda v: np.log((0.01 + 0.98 * np.minimum(v, 1)) / (1 - 0.01 - 0.98 * np.minimum(v, 1)))  # noqa: E731
    rows = {"damage": dict(sel=quiet, t=zdam, kind="logit", base=np.c_[np.log(np.nanmax(P, 1) + 1e-3), R1]),
            "restoration": dict(sel=out_, t=lg(r24), kind="ridge", base=np.c_[lg(r24h), np.log(np.maximum(y0, 1e-9)), R1])}
    systems = np.unique(sysv); sidx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[sidx[q][0]] for q in systems}
    gsys = np.searchsorted(systems, sysv)
    rng = np.random.default_rng(SEED); by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(NB)]
    C = np.array([np.bincount(d_, minlength=len(systems)) for d_ in draws]).astype(float)
    out = {"design": "notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md", "rows": {}}
    for rname, rw in rows.items():
        sel = rw["sel"]; ix = np.where(sel)[0]; t = rw["t"][ix]; ww = w[ix]; f = fold[ix]
        preds = {"base": crossfit(rw["base"][ix], t, ww, f, rw["kind"])}
        for bn, Bk in blocks.items():
            preds[bn] = crossfit(np.c_[rw["base"][ix], Bk[ix]], t, ww, f, rw["kind"])
        if rw["kind"] == "logit":
            loss = {k: -(t * np.log(np.clip(p, 1e-9, 1)) + (1 - t) * np.log(np.clip(1 - p, 1e-9, 1))) for k, p in preds.items()}
        else:
            loss = {k: (t - p) ** 2 for k, p in preds.items()}
        per = {k: np.bincount(gsys[ix], weights=ww * v, minlength=len(systems)) for k, v in loss.items()}
        res = {"units": int(len(ix)), "storms": int(len(set(sysv[ix]))), "score": {k: float(np.average(v, weights=ww)) for k, v in loss.items()}, "reduction_vs_base": {}}
        if rw["kind"] == "logit":
            res["positives"] = int(t.sum()); res["positive_storms"] = int(len(set(sysv[ix][t > 0])))
        for k in blocks:
            pt = 1 - per[k].sum() / per["base"].sum(); bs = 1 - (C @ per[k]) / (C @ per["base"])
            res["reduction_vs_base"][k] = [float(pt), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        if rw["kind"] == "logit":                                                    # secondary: within-storm AUC
            loc = {q: np.where(sysv[ix] == q)[0] for q in systems}

            def within(sc, sel_s):
                num = den = 0.0
                for si in sel_s:
                    jj = loc[systems[si]]
                    if len(jj) and t[jj].any() and (t[jj] == 0).any():
                        num += wauc(sc[jj], t[jj], ww[jj]) * len(jj); den += len(jj)
                return num / den
            allq = np.arange(len(systems)); res["within_auc"] = {k: float(within(p, allq)) for k, p in preds.items()}
            res["within_auc_minus_base"] = {}
            for k in ("L", "R", "LR"):
                bs = [within(preds[k], d_) - within(preds["base"], d_) for d_ in draws]
                res["within_auc_minus_base"][k] = [res["within_auc"][k] - res["within_auc"]["base"], float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        out["rows"][rname] = res
        print(f"== {rname}: units {res['units']} storms {res['storms']}" + (f" positives {res['positives']} in {res['positive_storms']} storms" if 'positives' in res else ""), flush=True)
        for k, v in res["reduction_vs_base"].items():
            print(f"   {k:>6}: {100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]", flush=True)
        if "within_auc" in res:
            print("   within-storm AUC", {k: round(v, 3) for k, v in res["within_auc"].items()}, {k: [round(x, 3) for x in v] for k, v in res["within_auc_minus_base"].items()}, flush=True)
    d_, r_ = out["rows"]["damage"]["reduction_vs_base"], out["rows"]["restoration"]["reduction_vs_base"]
    c1 = d_["L"][1] > 0
    c2 = d_["R"][1] <= 0 <= d_["R"][2] or d_["R"][0] < d_["L"][0] / 3
    c3 = r_["R"][1] > 0
    c4 = r_["L"][1] <= 0 <= r_["L"][2] or r_["L"][0] < r_["R"][0] / 3
    out["criteria"] = {"1_damage_L_helps": bool(c1), "2_damage_R_not": bool(c2), "3_restoration_R_helps": bool(c3), "4_restoration_L_not": bool(c4)}
    out["verdict"] = "double dissociation" if all(out["criteria"].values()) else "not a double dissociation"
    print(out["criteria"], "->", out["verdict"])
    (RES / "dissociation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
