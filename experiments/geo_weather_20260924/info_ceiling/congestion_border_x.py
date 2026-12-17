"""BDX (registered in notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md before any fit): does the origin-fixed burden
association, the part the clock uses, respect state lines? Other-state neighbours serve as a negative-control exposure.

Reads the BD step table (sample F). Each county-episode's ring parts at its first step are held fixed over the episode
(*_g columns). dy is regressed on them with the controls of fe_fit (own log stock, since-peak bins); fixed effects =
county + storm x 6 h (no county-episode effects, which would absorb the origin-fixed parts); CR1 errors by storm.
  python congestion_border_x.py smoke   -> shapes and sample sizes only, no coefficients
  python congestion_border_x.py         -> results/v1/info_ceiling/congestion_border_x.json
  python congestion_border_x.py large   -> post hoc BDX-L (county peak >= 25%) -> congestion_border_x_large.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_border import BSTEPS, PSEUDO_SEEDS, part_mats
from congestion_fe import demean
from congestion_replication import EPS, SINCE, county_table, haversine
from probe import RES

PARTS = ["s0", "o0", "s1", "o1", "r2", "r3"] + [f"{p}0_{s}" for s in PSEUDO_SEEDS for p in ("sp", "op")]
XA = ["s0_g", "so0_g", "s1_g", "so1_g", "r2_g", "r3_g"]          # coefficient on s0_g = Delta0
XD = ["s0_g", "o0_g", "s1_g", "o1_g", "r2_g", "r3_g"]            # direct: beta_S0, beta_O0


def origin_fixed(A: pd.DataFrame) -> pd.DataFrame:
    A = A.sort_values(["ep", "since"], kind="stable").reset_index(drop=True)
    g = A.groupby("ep", sort=False)[PARTS].transform("first")
    for p in PARTS:
        A[f"{p}_g"] = g[p].to_numpy()
    A["so0_g"] = A["s0_g"] + A["o0_g"]
    A["so1_g"] = A["s1_g"] + A["o1_g"]
    return A


def cr1v(y, X, cl):
    """OLS with CR1 errors clustered by cl (as congestion_structure.cr1) and the full covariance."""
    M = X.T @ X; b = np.linalg.solve(M, X.T @ y); e = y - X @ b
    _, g = np.unique(cl, return_inverse=True); G = g.max() + 1
    U = np.zeros((G, X.shape[1])); np.add.at(U, g, X * e[:, None]); S = U.T @ U
    N, K = len(y), X.shape[1]
    Mi = np.linalg.inv(M); V = Mi @ S @ Mi * (G / (G - 1)) * ((N - 1) / (N - K))
    return b, V, stats.t.ppf(.975, G - 1)


def fit_g(S: pd.DataFrame, xcols, ratio=None, unit="cty") -> dict:
    """dy on xcols + own log stock + since bins; fixed effects unit (county, or "ep" = county-episode as in BD)
    + storm x 6 h; CR1 by storm. ratio = (numerator, denominator) column names: their coefficient ratio with a
    delta-method 95% interval."""
    since = S["since"].to_numpy()
    ctrl = np.c_[S["ls"].to_numpy(), np.stack([(since >= s_) for s_ in SINCE], 1).astype(float)]
    cty = np.unique(S[unit].to_numpy().astype(np.int64), return_inverse=True)[1]
    st6 = np.unique(S["clA"].to_numpy().astype(np.int64) * 100000 + S["tabs"].to_numpy().astype(np.int64) // 6, return_inverse=True)[1]
    X = np.c_[S[list(xcols)].to_numpy(float), ctrl]
    Z = demean(np.c_[S["dy"].to_numpy(float), X], [cty, st6], np.ones(len(S)))
    n0 = np.linalg.norm(X - X.mean(0), axis=0); n1 = np.linalg.norm(Z[:, 1:], axis=0)
    keep = n1 > 1e-6 * np.maximum(n0, 1e-300)
    b, V, q = cr1v(Z[:, 0], Z[:, 1:][:, keep], S["clA"].to_numpy())
    pos = np.cumsum(keep) - 1
    res = {}
    for i, c_ in enumerate(xcols):
        if keep[i]:
            se = float(np.sqrt(V[pos[i], pos[i]])); res[c_] = [float(b[pos[i]]), float(b[pos[i]] - q * se), float(b[pos[i]] + q * se)]
        else:
            res[c_] = None
    if ratio is not None and all(res[c_] is not None for c_ in ratio):
        i, j = pos[xcols.index(ratio[0])], pos[xcols.index(ratio[1])]
        bn, bd = b[i], b[j]; r = bn / bd
        grad = np.array([1.0 / bd, -bn / bd ** 2]); Vij = V[np.ix_([i, j], [i, j])]
        se = float(np.sqrt(grad @ Vij @ grad)); res["ratio"] = [float(r), float(r - q * se), float(r + q * se)]
    res["n_steps"] = int(len(S)); res["n_episodes"] = int(S["ep"].nunique()); res["n_storms"] = int(S["clA"].nunique())
    res["n_counties"] = int(S["cty"].nunique())
    return res


def main(smoke: bool) -> None:
    A = origin_fixed(pd.read_parquet(BSTEPS))
    c = A["cty"].to_numpy().astype(np.int64)
    both = (A["cs0"] > 0) & (A["co0"] > 0)
    q0 = A["co0"] / (A["cs0"] + A["co0"]).where(lambda s: s > 0)
    Sb = A[both & (q0 >= .5)].reset_index(drop=True)
    Sc = A[both & (A["do0"] <= A["ds0"])].reset_index(drop=True)
    fips, la, lo, cust = county_table()
    _, pc, _ = part_mats(fips, la, lo, cust, haversine(la, lo, la, lo))
    Sp = {}
    for sd in PSEUDO_SEEDS:
        csp, cop = pc[f"sp0_{sd}"][c], pc[f"op0_{sd}"][c]
        bp = (csp > 0) & (cop > 0)
        Sp[sd] = A[bp & (cop / np.where(bp, csp + cop, 1) >= .5)].reset_index(drop=True)
    sizes = {"a": len(A), "b": len(Sb), "c": len(Sc), **{f"p{sd}": len(Sp[sd]) for sd in PSEUDO_SEEDS}}
    nf = int((~np.isfinite(A[[f"{p}_g" for p in PARTS]].to_numpy())).sum())
    if smoke:
        print("smoke: rows", sizes, "| episodes", A["ep"].nunique(), "| non-finite origin cells", nf,
              "| origin parts constant within episode:", bool((A.groupby("ep")["s0_g"].nunique() == 1).all()), flush=True)
        return
    f_ = lambda v: "absorbed" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"  # noqa: E731
    fits = {"a": fit_g(A, XA), "a_direct": fit_g(A, XD, ratio=("o0_g", "s0_g")),
            "b": fit_g(Sb, XA), "b_direct": fit_g(Sb, XD, ratio=("o0_g", "s0_g")),
            "c": fit_g(Sc, XA), "c_direct": fit_g(Sc, XD, ratio=("o0_g", "s0_g"))}
    for sd in PSEUDO_SEEDS:
        xp = [f"sp0_{sd}_g", f"op0_{sd}_g", "o0_g", "s1_g", "so1_g", "r2_g", "r3_g"]
        fits[f"p{sd}"] = fit_g(Sp[sd], xp, ratio=(f"op0_{sd}_g", f"sp0_{sd}_g"))
    bb = fits["b_direct"]
    okS = bb["s0_g"] is not None and bb["s0_g"][1] > 0
    okR = "ratio" in bb and bb["ratio"][2] < 0.5
    rp = [fits[f"p{sd}"].get("ratio", [np.nan])[0] for sd in PSEUDO_SEEDS]
    okP = sum(1 for v in rp if np.isfinite(v) and v >= 0.5) >= 2
    blind = "ratio" in bb and bb["ratio"][0] >= 0.5 and bb["o0_g"] is not None and bb["o0_g"][1] > 0
    verdict = ("origin-fixed association respects state lines" if (okS and okR and okP) else
               "origin-fixed association does not respect state lines" if blind else "unclear")
    out = {"design": "registered (notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md, BDX)", "fits": fits, "sizes": sizes,
           "readings": {"BDX_b_beta_S0_CI_above_0": okS, "BDX_b_R_upper_below_half": okR, "BDX_p_Rp": rp,
                        "BDX_p_two_seeds_Rp_at_least_half": okP, "verdict": verdict}}
    (RES / "congestion_border_x.json").write_text(json.dumps(out, indent=1))
    for k in ("a", "b", "c"):
        d = fits[f"{k}_direct"]
        print(f"BDX-{k}: Delta0 {f_(fits[k]['s0_g'])} | beta_S0 {f_(d['s0_g'])} | beta_O0 {f_(d['o0_g'])} | R {f_(d.get('ratio'))}"
              f" | beta_S1 {f_(d['s1_g'])} beta_O1 {f_(d['o1_g'])} | {d['n_steps']} steps, {d['n_episodes']} episodes, {d['n_storms']} storms", flush=True)
    for sd in PSEUDO_SEEDS:
        d = fits[f"p{sd}"]
        print(f"BDX-p seed {sd}: near {f_(d[f'sp0_{sd}_g'])} | far {f_(d[f'op0_{sd}_g'])} | R_p {f_(d.get('ratio'))} | {d['n_steps']} steps", flush=True)
    print("BDX verdict:", verdict, flush=True)


def large() -> None:
    """Post hoc BDX-L (plan in the note before running): episodes whose county peak share is >= 25%."""
    A = origin_fixed(pd.read_parquet(BSTEPS))
    peak = A.groupby("ep")["ls"].transform("first")
    L = A[peak >= np.log(0.25 + EPS)].reset_index(drop=True)
    both = (L["cs0"] > 0) & (L["co0"] > 0)
    q0 = L["co0"] / (L["cs0"] + L["co0"]).where(lambda s: s > 0)
    Lb = L[both & (q0 >= .5)].reset_index(drop=True)
    xd = ["s0", "o0", "s1", "o1", "r2", "r3"]
    fits = {"BDX_a_L": fit_g(L, XD, ratio=("o0_g", "s0_g")), "BDX_b_L": fit_g(Lb, XD, ratio=("o0_g", "s0_g")),
            "BD_a_L": fit_g(L, xd, ratio=("o0", "s0"), unit="ep"), "BD_b_L": fit_g(Lb, xd, ratio=("o0", "s0"), unit="ep")}
    r = fits["BDX_b_L"].get("ratio")
    reading = ("unclear" if r is None else "origin association mostly same-state in the largest outages" if r[2] < 0.5 else
               "not organized by state lines in the largest outages either" if r[1] <= 1.0 <= r[2] else "unclear")
    out = {"design": "post hoc BDX-L (notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md); does not change BD or BDX",
           "threshold_peak_share": 0.25, "fits": fits, "reading": reading}
    (RES / "congestion_border_x_large.json").write_text(json.dumps(out, indent=1))
    f_ = lambda v: "absorbed" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"  # noqa: E731
    for k, (bs, bo) in (("BDX_a_L", ("s0_g", "o0_g")), ("BDX_b_L", ("s0_g", "o0_g")), ("BD_a_L", ("s0", "o0")), ("BD_b_L", ("s0", "o0"))):
        d = fits[k]
        print(f"{k}: beta_S0 {f_(d[bs])} | beta_O0 {f_(d[bo])} | R {f_(d.get('ratio'))} | {d['n_steps']} steps, "
              f"{d['n_episodes']} episodes, {d['n_storms']} storms", flush=True)
    print("BDX-L reading:", reading, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "large":
        large()
    else:
        main(smoke=bool(_ARGS) and _ARGS[0] == "smoke")
