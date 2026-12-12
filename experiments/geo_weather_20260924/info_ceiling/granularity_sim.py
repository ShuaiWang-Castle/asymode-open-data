"""SIM (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, SIM section): what the 15-min arrival shape measures, by simulation.
A county-episode is K failures with lognormal customer counts (sigma = size heterogeneity), arriving uniformly over an
onset of D hours; repairs start 2 h after the last failure and come as a Poisson process of lam repairs per hour,
largest failure first (or in random order). The utility's outage map is refreshed every `cad` minutes and sampled every
15 min (as EAGLE-I). From the sampled series: J1 (largest 15-min rise / peak, as R2G) and T50 / T90.
  SIM1  rank correlation of J1 with the true largest-failure share, by reporting cadence
  SIM2  the absorption test of R2G (share of the burden's effect on log T50 absorbed by J1) in three synthetic worlds:
        G  the regional burden raises the number of failures, the repair rate is fixed            (granularity)
        C  the burden lowers the repair rate, the number of failures does not depend on it        (congestion)
        M  both, half of the log-T50 effect each
  python granularity_sim.py   -> results/v1/info_ceiling/granularity_sim.json
  SIM2d the same absorption metric on sample I (log T50 on the burden log1p(100 b150), then adding J1 and J1^2; with and
        without the own-size/calendar controls P), storm-cluster bootstrap; compared with the three synthetic worlds
  python granularity_sim.py data   -> results/v1/info_ceiling/granularity_sim_data.json
"""
from __future__ import annotations

import json

import numpy as np

from probe import RES

SEED = 20261212
DT = 0.25


def episode(rng, K, sigma, D, lam, cad, order="large"):
    s = rng.lognormal(0.0, sigma, K); s = s / s.sum()                 # customer shares of the K failures
    ta = np.sort(rng.uniform(0, D, K)) if K > 1 else np.array([rng.uniform(0, D)])
    idx = np.argsort(-s) if order == "large" else rng.permutation(K)
    tr = D + 2.0 + np.cumsum(rng.exponential(1.0 / lam, K))            # repair times, in priority order
    rep = np.empty(K); rep[idx] = tr
    rep = np.maximum(rep, ta + DT)                                     # a failure is repaired after it happens
    tmax = rep.max() + 2.0
    tg = np.arange(0.0, tmax + DT, DT)
    tc = np.floor(tg / (cad / 60.0)) * (cad / 60.0)                    # the map shows the state at its last refresh
    out = ((ta[None, :] <= tc[:, None]) & (rep[None, :] > tc[:, None])) @ s
    pk = out.max(); ip = int(np.argmax(out)); inc = np.diff(out[:ip + 1])
    J1 = inc.max() / pk if len(inc) and inc.max() > 0 else 1.0
    post = out[ip:] / pk; t = tg[ip:] - tg[ip]
    T50 = t[np.argmax(post <= .5)]; T90 = t[np.argmax(post <= .1)]
    return J1, s.max(), T50, T90


def sim1(rng):
    res = {}
    for cad in (15, 30, 60):
        J, M, Ks = [], [], []
        for _ in range(4000):
            K = int(rng.choice([1, 2, 4, 8, 16, 32, 64, 128])); sigma = float(rng.choice([.5, 1.0, 1.5])); D = float(rng.choice([1, 3, 6, 12]))
            j, m, _, _ = episode(rng, K, sigma, D, 2.0, cad); J.append(j); M.append(m); Ks.append(K)
        J, M, Ks = map(np.asarray, (J, M, Ks))
        rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
        res[f"cadence_{cad}min"] = {"spearman_J1_largest_share": float(np.corrcoef(rk(J), rk(M))[0, 1]),
                                    "spearman_J1_K": float(np.corrcoef(rk(J), rk(Ks))[0, 1]),
                                    "mean_J1_by_K": {int(k): float(J[Ks == k].mean()) for k in np.unique(Ks)}}
    return res


def world(rng, kind, n=6000):
    """Synthetic county-episodes with a regional burden b in [0, 1]; returns b, J1, log T50."""
    b = rng.uniform(0, 1, n); J = np.empty(n); L = np.empty(n)
    for i in range(n):
        k0 = rng.lognormal(np.log(4), 1.0)                            # county-level number of failures without burden
        lam0 = rng.lognormal(np.log(2), .5)
        if kind == "G":
            K, lam = k0 * np.exp(2.5 * b[i]), lam0
        elif kind == "C":
            K, lam = k0, lam0 * np.exp(-2.0 * b[i])
        else:
            K, lam = k0 * np.exp(1.25 * b[i]), lam0 * np.exp(-1.0 * b[i])
        j, _, t50, _ = episode(rng, int(np.clip(round(K), 1, 400)), float(rng.choice([.5, 1.0, 1.5])), float(rng.choice([1, 3, 6, 12])), lam, 15)
        J[i] = j; L[i] = np.log(max(t50, DT))
    return b, J, L


def absorbed(b, J, L):
    """1 - (burden coefficient with J1 and its square) / (burden coefficient alone), OLS."""
    X1 = np.c_[np.ones_like(b), b]; X2 = np.c_[X1, J, J ** 2]
    c1 = np.linalg.lstsq(X1, L, rcond=None)[0][1]; c2 = np.linalg.lstsq(X2, L, rcond=None)[0][1]
    return float(1 - c2 / c1), float(c1), float(c2)


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (SIM)", "SIM1": sim1(rng), "SIM2": {}}
    for kind in ("G", "C", "M"):
        b, J, L = world(rng, kind)
        a, c1, c2 = absorbed(b, J, L)
        out["SIM2"][kind] = {"absorbed_share": a, "burden_coef_alone": c1, "burden_coef_with_J1": c2,
                             "corr_J1_burden": float(np.corrcoef(J, b)[0, 1])}
    s1 = out["SIM1"]
    out["SIM1_reading"] = bool(s1["cadence_15min"]["spearman_J1_largest_share"] >= .7 and s1["cadence_30min"]["spearman_J1_largest_share"] >= .7)
    out["SIM2_reading"] = bool(out["SIM2"]["G"]["absorbed_share"] >= .6 and out["SIM2"]["C"]["absorbed_share"] <= .2)
    print(json.dumps(out, indent=1))
    (RES / "granularity_sim.json").write_text(json.dumps(out, indent=1) + "\n")


def data_analogue(B=2000) -> None:
    import sys
    import pandas as pd
    from probe import ROOT
    geom = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache" / "regional_geometry_rows.parquet"
    D = pd.read_parquet(geom)
    D = D[D.logT50.notna() & D.J1.notna()].reset_index(drop=True)
    b = np.log1p(100 * D.b150.to_numpy(float)); J = D.J1.to_numpy(float); L = D.logT50.to_numpy(float)
    P = D[["logpeak", "logcust", "hour", "msin", "mcos", "year"]].to_numpy(float)
    _, gi = np.unique(D.storm.to_numpy(), return_inverse=True); NG = gi.max() + 1
    sim = json.loads((RES / "granularity_sim.json").read_text())["SIM2"]
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (SIM2d)", "rows": int(len(D)), "storms": int(NG),
           "sim_worlds": {k: v["absorbed_share"] for k, v in sim.items()}}
    rng = np.random.default_rng(SEED + 7)
    W = [np.bincount(rng.integers(0, NG, NG), minlength=NG).astype(float) for _ in range(B)]
    for name, ctrl in (("no_controls", np.empty((len(D), 0))), ("with_P", P)):
        X1 = np.c_[np.ones(len(D)), b, ctrl]; X2 = np.c_[X1, J, J ** 2]
        def grams(X):
            G = np.zeros((NG, X.shape[1], X.shape[1])); h = np.zeros((NG, X.shape[1]))
            np.add.at(G, gi, X[:, :, None] * X[:, None, :]); np.add.at(h, gi, X * L[:, None])
            return G, h
        G1, h1 = grams(X1); G2, h2 = grams(X2)
        coef = lambda G, h, w: np.linalg.solve(np.einsum("g,gij->ij", w, G), w @ h)[1]  # noqa: E731
        one = np.ones(NG); c1, c2 = coef(G1, h1, one), coef(G2, h2, one)
        bs = [1 - coef(G2, h2, w) / coef(G1, h1, w) for w in W]
        out[name] = {"absorbed_share": float(1 - c2 / c1), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                     "burden_coef_alone": float(c1), "burden_coef_with_J1": float(c2)}
        lo, hi = out[name]["ci"]; m = out["sim_worlds"]["M"]
        out[name]["reading"] = "closer to the granularity world than the half-half world" if lo > m else (
            "not granularity-dominant" if hi < m else "between")
    print(json.dumps(out, indent=1)); sys.stdout.flush()
    (RES / "granularity_sim_data.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    data_analogue() if sys.argv[1:2] == ["data"] else main()
