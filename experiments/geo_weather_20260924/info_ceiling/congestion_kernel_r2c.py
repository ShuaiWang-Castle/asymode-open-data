"""R2C (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): is the regional slowdown's spatial profile (burden rings 0-50,
50-150, 150-300 km at the peak) different in sparse and dense counties? Within-storm OLS on the R2R rows (66k independent
county-episodes, EAGLE-I 2018-2025), storm-cluster bootstrap. No neural training, no panel data.
  python congestion_kernel_r2c.py        -> results/v1/info_ceiling/congestion_kernel_r2c.json
"""
from __future__ import annotations

import sys

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]                 # imported modules parse sys.argv

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from probe import RES  # noqa: E402
from regional_restoration_r2 import ROWS  # noqa: E402

B, SEED = 2000, 20261219
RINGS = ("g0", "g1", "g2")
STATICS = RES.parents[2] / "data_v1" / "geography" / "county_statics_v1.parquet"


def design():
    D = pd.read_parquet(ROWS); D = D[D.a24.notna()].reset_index(drop=True)
    st = pd.read_parquet(STATICS); st["fips"] = st.fips.astype(str).str.zfill(5)
    D = D.merge(st[["fips", "log_cust_density"]], left_on="county", right_on="fips", how="left")
    ok = D.log_cust_density.notna().to_numpy(); D = D[ok].reset_index(drop=True)
    dz = ((D.log_cust_density - D.log_cust_density.mean()) / D.log_cust_density.std()).to_numpy()
    h = 2 * np.pi * D.hour.to_numpy() / 24
    G = D[list(RINGS)].to_numpy(float)
    cols = ["logpeak", "logcust", "hsin", "hcos", "dz", *RINGS, *(f"{r}_x_dz" for r in RINGS)]
    X = np.column_stack([D.logpeak, D.logcust, np.sin(h), np.cos(h), dz, G, G * dz[:, None]])
    return D, X, D.a24.to_numpy(float), D.storm.to_numpy(), cols, dz, int((~ok).sum())


def fe_parts(y, X, g):
    _, gi = np.unique(g, return_inverse=True); NG = gi.max() + 1
    n = np.bincount(gi, minlength=NG).astype(float)
    def demean(a):
        s = np.zeros((NG,) + a.shape[1:]); np.add.at(s, gi, a)
        return a - (s / n.reshape((-1,) + (1,) * (a.ndim - 1)))[gi]
    yd, Xd = demean(y), demean(X)
    XX = np.zeros((NG, X.shape[1], X.shape[1])); Xy = np.zeros((NG, X.shape[1]))
    np.add.at(XX, gi, Xd[:, :, None] * Xd[:, None, :]); np.add.at(Xy, gi, Xd * yd[:, None])
    return XX, Xy, NG


def main() -> None:
    D, X, y, g, cols, dz, n_drop = design()
    XX, Xy, NG = fe_parts(y, X, g)
    solve = lambda w: np.linalg.solve(np.tensordot(w, XX, 1), np.tensordot(w, Xy, 1))  # noqa: E731
    rng = np.random.default_rng(SEED)
    est = solve(np.ones(NG)); draws = np.array([solve(np.bincount(rng.integers(0, NG, NG), minlength=NG).astype(float)) for _ in range(B)])
    ix = {c: i for i, c in enumerate(cols)}
    q = lambda v, a=.025: [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]  # noqa: E731

    def profile(b, z):                                   # ring effects at density z (in SD) and the share from beyond 50 km
        e = np.array([b[..., ix[r]] + b[..., ix[f"{r}_x_dz"]] * z for r in RINGS])
        return e, (e[1] + e[2]) / (e[0] + e[1] + e[2])
    res = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (R2C)", "rows": int(len(y)), "storms": int(NG),
           "rows_without_density": n_drop, "coef": {c: [float(est[i]), *q(draws[:, i])] for c, i in ix.items()}}
    gam = [ix[f"{r}_x_dz"] for r in RINGS]
    res["C1_any_interaction_bonferroni"] = {RINGS[k]: [float(est[i]), *q(draws[:, i], .025 / 3)] for k, i in enumerate(gam)}
    res["C1"] = bool(any(v[1] > 0 or v[2] < 0 for v in res["C1_any_interaction_bonferroni"].values()))
    for z, nm in ((-1.0, "sparse_minus1sd"), (1.0, "dense_plus1sd")):
        e, s = profile(est, z); eb, sb = profile(draws, z)
        res[nm] = {"ring_effects": {r: [float(e[k]), *q(eb[k])] for k, r in enumerate(RINGS)}, "share_beyond_50km": [float(s), *q(sb)]}
    _, s_lo = profile(est, -1.0); _, s_hi = profile(est, 1.0); _, sb_lo = profile(draws, -1.0); _, sb_hi = profile(draws, 1.0)
    res["C2_share_sparse_minus_dense"] = [float(s_lo - s_hi), *q(sb_lo - sb_hi)]
    res["C2"] = bool(res["C2_share_sparse_minus_dense"][1] > 0 or res["C2_share_sparse_minus_dense"][2] < 0)
    terc = np.digitize(dz, np.quantile(dz, [1 / 3, 2 / 3])); res["by_density_tercile"] = {}
    base_cols = [i for c, i in ix.items() if not c.endswith("_x_dz") and c != "dz"]
    for t, nm in enumerate(("low", "mid", "high")):
        m = terc == t
        XXt, Xyt, NGt = fe_parts(y[m], X[m][:, base_cols], g[m])
        sv = lambda w: np.linalg.solve(np.tensordot(w, XXt, 1), np.tensordot(w, Xyt, 1))  # noqa: E731
        et = sv(np.ones(NGt)); dt = np.array([sv(np.bincount(rng.integers(0, NGt, NGt), minlength=NGt).astype(float)) for _ in range(500)])
        bc = [c for c, i in ix.items() if i in base_cols]
        res["by_density_tercile"][nm] = {"rows": int(m.sum()), **{r: [float(et[bc.index(r)]), *q(dt[:, bc.index(r)])] for r in RINGS}}
    fmt = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"  # noqa: E731
    print("rows", res["rows"], "storms", NG, "| dropped (no density)", n_drop)
    for c in cols:
        print(f"  {c:10s} {fmt(res['coef'][c])}")
    for nm in ("sparse_minus1sd", "dense_plus1sd"):
        print(f"  {nm}: rings", {r: fmt(v) for r, v in res[nm]["ring_effects"].items()}, "| share beyond 50 km", fmt(res[nm]["share_beyond_50km"]))
    print("C1 (Bonferroni)", {r: fmt(v) for r, v in res["C1_any_interaction_bonferroni"].items()}, "->", res["C1"])
    print("C2 share sparse - dense", fmt(res["C2_share_sparse_minus_dense"]), "->", res["C2"])
    for nm, v in res["by_density_tercile"].items():
        print(f"  tercile {nm} ({v['rows']}):", {r: fmt(v[r]) for r in RINGS})
    (RES / "congestion_kernel_r2c.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
