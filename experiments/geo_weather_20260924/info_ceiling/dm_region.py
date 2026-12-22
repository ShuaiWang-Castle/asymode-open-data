"""Data mining for the design (exploratory, public US data 2018-2025): split the neighbours' outage into what it tells (all neighbours by distance,
whatever crews serve them) and what it does (the load of the neighbours that share the county's crews), in one regression.

If the split is right, the crew-region coefficient is the same whether we compare hours within one episode (severity held fixed) or episodes of one
county (severity varies), while the distance-ring coefficients are large only between episodes. Steps, outcome and controls: congestion_border.py.

Outcome: the made-up regions behave like the real ones, so this is distance, not crews. What stands without borders: the ring coefficients are about
three times larger between episodes than within one.

usage: python dm_region.py utility|state|both|pseudo0|pseudo1|pseudo2 all|mix|near [50]   crew region = neighbours within 150 km, or within 50 km
pseudo = made-up regions (k-means of the county centres, same state only): a border that divides no crews
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
from congestion_border import part_mats
from congestion_replication import SINCE, county_table, haversine
from dm_utility import fast_demean, mats, table, utilities
from probe import RES

RAW = lambda v: np.expm1(np.asarray(v, float)) / 100  # noqa: E731


def ols(S, cols, unit):
    """dy on cols with own stock, time since the peak, unit and storm x 6 h effects; coefficients, storm influence values and storm ids."""
    since = S.since.to_numpy(); X = np.c_[S[cols].to_numpy(float), S.ls.to_numpy(), np.stack([(since >= s) for s in SINCE], 1).astype(float)]
    g = [np.unique(S[unit].to_numpy().astype(np.int64), return_inverse=True)[1], np.unique(S.clA.to_numpy().astype(np.int64) * 100000 + S.tabs.to_numpy().astype(np.int64) // 6, return_inverse=True)[1]]
    Z = fast_demean(np.c_[S.dy.to_numpy(float), X], g, None); y, X = Z[:, 0], Z[:, 1:]; Mi = np.linalg.inv(X.T @ X); b = Mi @ (X.T @ y); e = y - X @ b; ids, k = np.unique(S.clA.to_numpy(), return_inverse=True)
    U = np.zeros((len(ids), X.shape[1])); np.add.at(U, k, X * e[:, None]); G, n, K = len(ids), len(y), X.shape[1]; return b, U @ Mi * np.sqrt(G / (G - 1) * (n - 1) / (n - K)), G


def main(split, sub, reach="150"):
    A = table(); c = A.cty.to_numpy().astype(np.int64); fips, la, lo, cust = county_table(); _, pu, du, _ = mats(); D = haversine(la, lo, la, lo); K, ps, dist = part_mats(fips, la, lo, cust, D)
    if split.startswith("pseudo"):
        z = split[-1]; a, b = f"sp0_{z}", f"op0_{z}"; far = {k: np.asarray(K[k].multiply(D) @ cust).ravel() for k in (a, b)}; g = A.groupby("ep", sort=False)[[a, b]].transform("first"); A[a + "_g"], A[b + "_g"] = g[a], g[b]
    own = {"utility": ("su0", "su1", pu, "ou0"), "state": ("s0", "s1", ps, "o0"), "both": ("ss", None, pu, None)}.get(split) or (a, None, ps, b); own = own if reach == "150" else (own[0], None) + own[2:]; n0 = own[2][own[0]][c]; n1 = own[2][own[1]][c] if own[1] else 0
    out = {}
    for pre, g in (("within", ""), ("between", "_g")):
        load = RAW(A[own[0] + g]) * n0 + (RAW(A[own[1] + g]) * n1 if own[1] else 0); A["reg" + g] = np.log1p(100 * load / np.maximum(n0 + n1, 1))
    keep = n0 > 0
    if sub != "all" and own[3]:
        co = own[2][own[3]][c]; q = co / np.maximum(co + n0, 1); keep &= co > 0
        keep &= ((q > .3) & (q < .7)) if sub == "mix" else ((dist["o0"][c] <= dist["s0"][c]) if split == "state" else (far[b][c] / np.maximum(co, 1) <= far[a][c] / np.maximum(n0, 1)) if split.startswith("pseudo") else (du["ou0"][c] / np.maximum(co, 1) <= du["su0"][c] / np.maximum(n0, 1)))
    S = A[keep].reset_index(drop=True); speed = -S.dy.mean(); q = stats.t.ppf(.975, S.clA.nunique() - 1); B = {}
    for pre, g, unit in (("within", "", "ep"), ("between", "_g", "cty")):
        cols = ["reg" + g] + [f"r{k}{g}" if f"r{k}{g}" in S else None for k in range(4)]
        if None in cols:                                     # rings 0 and 1 at the start of the episode are not in the table: take the first step of each episode
            for k in (0, 1):
                S[f"r{k}_g"] = S.groupby("ep", sort=False)[f"r{k}"].transform("first")
            cols = ["reg" + g] + [f"r{k}{g}" for k in range(4)]
        b, I, G = ols(S, cols, unit); se = np.sqrt((I ** 2).sum(0)); w = np.r_[0, 1, 1, 1, 1, np.zeros(len(b) - 5)]; B[pre] = (b, I)
        out[pre] = dict(region=[b[0], b[0] - q * se[0], b[0] + q * se[0]], rings=[[b[k], b[k] - q * se[k], b[k] + q * se[k]] for k in range(1, 5)], ring_sum=[w @ b] + [w @ b + s * q * np.sqrt(((I @ w) ** 2).sum()) for s in (-1, 1)])
    d = B["between"][0][0] - B["within"][0][0]; se = np.sqrt(((B["between"][1][:, 0] - B["within"][1][:, 0]) ** 2).sum()); out["region_between_minus_within"] = [d, d - q * se, d + q * se]
    out["fit"] = {}                                             # share of the variance left after the effects that each part explains
    for g, unit in (("_g", "cty"),):
        full = [f"reg{g}"] + [f"r{k}{g}" for k in range(4)]; since = S.since.to_numpy(); Z = fast_demean(np.c_[S.dy.to_numpy(float), S[full].to_numpy(float), S.ls.to_numpy(), np.stack([(since >= s) for s in SINCE], 1).astype(float)], [np.unique(S[unit].to_numpy().astype(np.int64), return_inverse=True)[1], np.unique(S.clA.to_numpy().astype(np.int64) * 100000 + S.tabs.to_numpy().astype(np.int64) // 6, return_inverse=True)[1]], None)
        r2 = lambda k: 1 - float(((Z[:, 0] - Z[:, k] @ np.linalg.lstsq(Z[:, k], Z[:, 0], rcond=None)[0]) ** 2).sum() / (Z[:, 0] ** 2).sum()); al = list(range(1, Z.shape[1])); out["fit"] = dict(all=r2(al), without_region=r2([k for k in al if k != 1]), without_rings=r2([k for k in al if k not in (2, 3, 4, 5)]), neither=r2(al[5:]))  # noqa: E731
    w = np.r_[0, 1, 1, 1, 1, np.zeros(len(b) - 5)]; d = w @ (B["between"][0] - B["within"][0]); se = np.sqrt((((B["between"][1] - B["within"][1]) @ w) ** 2).sum()); out["rings_between_minus_within"] = [d, d - q * se, d + q * se]
    out.update(steps=len(S), storms=int(S.clA.nunique()), mean_3h_log_decline=float(speed)); f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    print(f"{split}, {sub}, crews within {reach if own[1] else 50} km: {len(S)} steps, {out['storms']} storms, mean 3 h log decline {speed:.3f}\n   crew region's load: within {f(out['within']['region'])} | between {f(out['between']['region'])} | difference {f(out['region_between_minus_within'])} | relative slowdown per unit {out['within']['region'][0] / speed:.2f} / {out['between']['region'][0] / speed:.2f}\n   all neighbours by distance, sum of four rings: within {f(out['within']['ring_sum'])} | between {f(out['between']['ring_sum'])} | difference {f(out['rings_between_minus_within'])}\n   R2 between episodes: both parts {out['fit']['all']:.4f}, no crew load {out['fit']['without_region']:.4f}, no rings {out['fit']['without_rings']:.4f}, neither {out['fit']['neither']:.4f}", flush=True)
    (RES / f"dm_region_{split}_{sub}_{reach if own[1] else 50}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*_ARGS)
