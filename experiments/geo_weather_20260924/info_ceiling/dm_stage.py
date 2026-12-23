"""Headroom check for the staging tasks (exploratory, public US county outages 2018-2025; no model, no training).

Pace law: a region recovers at a rate proportional to crews / (what the storm broke there), so the hours spent waiting for crews grow with A^2 / m
(A = customers hit in the region, m = crews). Then the best split of a fixed number of crews is proportional to the root mean square of A over
storms, and two regions that share crews save 1 - |A1 + A2|^2 / (|A1| + |A2|)^2 of their waiting (|.| = root mean square over storms),
or 1 - (|A1 + A2|^2 / (n1 + n2)) / (|A1|^2 / n1 + |A2|^2 / n2) when each keeps crews in proportion to its customers n.

split   regions = states; crews set on the storms of some years, waiting measured on the storms of the other years;
        every state keeps at least a tenth of its share by customers
pairs   partners for mutual aid: chosen on some years, gain measured on the others
match   all states paired at once (minimum total waiting, partners within 800 km or none): pairs by distance, by past storms, by past storms with a
        worst-case margin (every storm may hit each state harder by a share of its customers; margin set by leaving one past year out), and in hindsight
law     the pace of recovery on the neighbours' outage with county effects, own peak and season-hour held
scale   constant returns: at the same share of customers out, do regions with more customers (and so more crews) recover at the same pace?
usage: python dm_stage.py split | pairs | match | match_old | law | scale
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import pandas as pd

from congestion_border import BSTEPS
from congestion_replication import EPS, T_ABS0, county_table, haversine
from dm_utility import fast_demean
from probe import RES, ROOT


def storms(path=BSTEPS):
    fips, la, lo, cust = county_table(); A = pd.read_parquet(path, columns=["ep", "clA", "tabs", "dy", "ls", "since", "cty", "r0", "r1", "r2"]).sort_values(["ep", "since"], kind="stable"); g = A.groupby("ep"); E = pd.DataFrame(dict(cl=g.clA.first(), cty=g.cty.first().astype(int), share=np.exp(g.ls.first()) - EPS, t=g.tabs.first(), n=g.size(), fall=-g.dy.sum(), r1=g.r1.max()))
    E["out"] = E.share.clip(0, 1) * cust[E.cty]; E["state"] = [fips[c][:2] for c in E.cty]; E["year"] = (T_ABS0 + pd.to_timedelta(E.t, unit="h")).dt.year.to_numpy(); return E, fips, la, lo, cust


def matrix(E):
    P = E.pivot_table(index="state", columns="cl", values="out", aggfunc="sum", fill_value=0.0); yr = E.groupby("cl").year.min().reindex(P.columns).to_numpy(); return P, yr


def split():
    E, fips, la, lo, cust = storms(); P, yr = matrix(E); X = P.to_numpy(); n = pd.Series(cust, index=[f[:2] for f in fips]).groupby(level=0).sum().reindex(P.index).to_numpy(); rng = np.random.default_rng(5); out = {}; ev = np.unique(yr)
    for nm, tr in (("set on 2018-21, tested on 2022-25", yr <= 2021), ("set on 2022-25, tested on 2018-21", yr >= 2022)):
        te = ~tr; rms = lambda m: np.sqrt((X[:, m] ** 2).mean(1)); R = {"customers served": n, "mean storm": X[:, tr].mean(1), "largest storm": X[:, tr].max(1), "root mean square": rms(tr)}  # noqa: E731
        best = []                                                          # radius of the ball around the past storms, relative to customers served, by leaving one training year out
        for e in (0, .001, .003, .01, .03, .1, .3):
            v = 0.0
            for y in np.unique(yr[tr]):
                a, b = tr & (yr != y), tr & (yr == y); m = rms(a) + e * n * np.sqrt(np.mean((X[:, a].sum(0) / n.sum()) ** 2)) * 10; m = np.maximum(m / m.sum(), .1 * n / n.sum()); v += ((X[:, b] ** 2).sum(1) / (m / m.sum())).sum()
            best.append((v, e))
        e = min(best)[1]; R["root mean square + radius (robust)"] = rms(tr) + e * n * np.sqrt(np.mean((X[:, tr].sum(0) / n.sum()) ** 2)) * 10; Z = X[:, te] ** 2; k = Z.shape[1]; o = {}
        W = rng.multinomial(k, np.ones(k) / k, 1000).astype(float); S0, Sb = Z.sum(1), Z @ W.T; orc, orb = np.sqrt(S0).sum() ** 2, np.sqrt(Sb).sum(0) ** 2
        for r, m in R.items():
            m = np.maximum(m / m.sum(), .1 * n / n.sum()); q = m / m.sum(); o[r] = [float((S0 / q).sum() / orc), *np.quantile((Sb / q[:, None]).sum(0) / orb, [.025, .975]).tolist()]
        out[nm] = dict(waiting_over_best_possible=o, radius=e); print(f"{nm}: waiting relative to the best possible split: " + " | ".join(f"{r} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for r, v in o.items()) + f" | radius {e}", flush=True)
    s = np.sort((X.sum(0)) ** 2)[::-1]; out["storms that hold half of the squared damage"] = int(np.searchsorted(np.cumsum(s), .5 * s.sum()) + 1); print("storms that hold half of the summed squared damage:", out["storms that hold half of the squared damage"], "of", len(s)); return out


def pairs():
    E, fips, la, lo, cust = storms(); P, yr = matrix(E); X = P.to_numpy(); st = np.array([f[:2] for f in fips]); la_, lo_ = [np.array([np.average(v[st == s], weights=cust[st == s]) for s in P.index]) for v in (la, lo)]; D = haversine(la_, lo_, la_, lo_); n = cust_sum(P, st, cust); out = {}; I, J = np.triu_indices(len(D), 1); near = D[I, J] <= 800; I, J = I[near], J[near]
    sq = lambda k, m: (X[k][:, m] ** 2).sum(1); both = lambda m: ((X[I][:, m] + X[J][:, m]) ** 2).sum(1)  # noqa: E731
    waits = {"crews by customers served": lambda m: 1 - both(m) / (n[I] + n[J]) / np.maximum(sq(I, m) / n[I] + sq(J, m) / n[J], 1e-9), "crews split as well as possible": lambda m: 1 - both(m) / np.maximum((np.sqrt(sq(I, m)) + np.sqrt(sq(J, m))) ** 2, 1e-9)}
    for how, gain in waits.items():
        for nm, tr in (("chosen on 2018-21, measured on 2022-25", yr <= 2021), ("chosen on 2022-25, measured on 2018-21", yr >= 2022)):
            g0, g1 = gain(tr), gain(~tr); r = {}; rows = []; K = [np.flatnonzero((I == s) | (J == s)) for s in range(len(D))]; K = [k for k in K if len(k) > 1]
            pick = {"nearest partner": -D[I, J], "largest partner": n[I] + n[J], "largest gain on past storms": g0}; V = {lab: np.array([g1[k[np.argmax(sc[k])]] for k in K]) for lab, sc in pick.items()}; V["average partner"] = np.array([g1[k].mean() for k in K]); V["best partner"] = np.array([g1[k].max() for k in K])
            Z = np.flatnonzero(~tr); rng = np.random.default_rng(7); B = []                                   # storms of the test years drawn again
            for _ in range(300):
                w = rng.multinomial(len(Z), np.ones(len(Z)) / len(Z)); keep = w > 0; q = np.sqrt(w[keep]); Xb = X[:, Z[keep]] * q; s2 = (Xb ** 2).sum(1); b2 = s2[I] + s2[J] + 2 * np.einsum("ij,ij->i", Xb[I], Xb[J]); gb = 1 - b2 / (n[I] + n[J]) / np.maximum(s2[I] / n[I] + s2[J] / n[J], 1e-9) if how.startswith("crews by") else 1 - b2 / np.maximum((np.sqrt(s2[I]) + np.sqrt(s2[J])) ** 2, 1e-9); B.append(np.mean([gb[k[np.argmax(g0[k])]] - gb[k[np.argmin(D[I, J][k])]] for k in K]))
            r = {k: float(v.mean()) for k, v in V.items()}; r["past storms minus nearest"] = [r["largest gain on past storms"] - r["nearest partner"], *np.quantile(B, [.025, .975]).tolist()]; r["rank correlation of the gain across periods"] = float(pd.Series(g0).corr(pd.Series(g1), method="spearman")); out[f"{how}; {nm}"] = r; d = r["past storms minus nearest"]
            print(f"{how}; {nm}: waiting saved by sharing, mean over {len(K)} states: " + " | ".join(f"{k} {v:.1%}" for k, v in r.items() if isinstance(v, float) and "rank" not in k) + f" | past storms minus nearest {d[0]:+.1%} [{d[1]:+.1%}, {d[2]:+.1%}] | rank correlation {r['rank correlation of the gain across periods']:.2f}", flush=True)
    return out


def match_old():
    """Registered (notes/SHARING_PAIRS_SCOPE_20261222_ZH.md): states paired on the storms of 2018-2025, waiting measured on the storms of 2014-2017."""
    from congestion_structure import EVIDENCE_CACHE
    E, *rest = storms(); O = storms(EVIDENCE_CACHE / "scaling_steps_2014_2017.parquet")[0]; O["cl"] += E.cl.max() + 1; return match((pd.concat([E, O], ignore_index=True), *rest), lambda yr: [("paired on 2018-25, measured on 2014-17", yr >= 2018)])


def match(data=None, folds=lambda yr: [("paired on 2018-21, measured on 2022-25", yr <= 2021), ("paired on 2022-25, measured on 2018-21", yr >= 2022)]):
    from scipy.optimize import Bounds, LinearConstraint, milp
    E, fips, la, lo, cust = data or storms(); P, yr = matrix(E); X = P.to_numpy(); st = np.array([f[:2] for f in fips]); la_, lo_ = [np.array([np.average(v[st == s], weights=cust[st == s]) for s in P.index]) for v in (la, lo)]; D = haversine(la_, lo_, la_, lo_); n = cust_sum(P, st, cust); I, J = np.triu_indices(len(D), 1); near = D[I, J] <= 800; I, J = I[near], J[near]; k = len(n); A = np.zeros((k, len(I) + k)); A[I, np.arange(len(I))] = 1; A[J, np.arange(len(I))] = 1; A[np.arange(k), len(I) + np.arange(k)] = 1; out = {}
    solve = lambda c: np.round(milp(c / c.max(), constraints=LinearConstraint(A, 1, 1), integrality=np.ones(len(c)), bounds=Bounds(0, 1)).x).astype(bool)  # noqa: E731
    share = np.sqrt(np.mean((X.sum(0) / n.sum()) ** 2))                      # typical storm, share of all customers out
    def cost(Z, w=None, e=0.0):
        W = np.ones(Z.shape[1]) if w is None else w; s2 = (Z ** 2) @ W / W.sum(); c2 = s2[I] + s2[J] + 2 * np.array([(Z[a] * Z[b]) @ W for a, b in zip(I, J)]) / W.sum(); r = e * share; return np.r_[(np.sqrt(np.maximum(c2, 0)) + r * np.hypot(n[I], n[J])) ** 2 / (n[I] + n[J]), (np.sqrt(s2) + r * n) ** 2 / n]
    for nm, tr in folds(yr):
        grid = (0, .3, 1, 3, 10, 30); cv = []
        for e in grid: cv.append(sum(cost(X[:, tr & (yr == y)])[solve(cost(X[:, tr & (yr != y)], e=e))].sum() * (tr & (yr == y)).sum() for y in np.unique(yr[tr])))
        e = grid[int(np.argmin(cv))]; far = np.r_[D[I, J], np.full(k, 1e4)]; plans = {"nearest": solve(far), "past storms": solve(cost(X[:, tr])), "past storms, worst case": solve(cost(X[:, tr], e=e))}; Z = X[:, ~tr]; c = cost(Z); alone = c[len(I):].sum(); best = c[solve(c)].sum(); r = {p: float(1 - c[x].sum() / alone) for p, x in plans.items()}; r["hindsight"] = float(1 - best / alone); rng = np.random.default_rng(11); B = []
        for _ in range(300):
            cb = cost(Z, rng.multinomial(Z.shape[1], np.ones(Z.shape[1]) / Z.shape[1]).astype(float)); B.append([1 - cb[x].sum() / cb[len(I):].sum() for x in plans.values()])
        B = np.array(B); q = lambda a, b: [float(r[a] - r[b]), *np.quantile(B[:, list(plans).index(a)] - B[:, list(plans).index(b)], [.025, .975]).tolist()]; r["past storms minus nearest"] = q("past storms", "nearest"); r["worst case minus nearest"] = q("past storms, worst case", "nearest"); r["worst case minus past storms"] = q("past storms, worst case", "past storms"); r["margin"] = e; r["storms measured"] = int(Z.shape[1]); r["pairs"] = {p: [[P.index[a], P.index[b]] for a, b in zip(I[x[:len(I)]], J[x[:len(I)]])] for p, x in plans.items()}; out[nm] = r; f = lambda v: f"{v[0]:+.1%} [{v[1]:+.1%}, {v[2]:+.1%}]"  # noqa: E731
        print(f"{nm}: waiting saved over no sharing: " + " | ".join(f"{p} {r[p]:.1%}" for p in (*plans, "hindsight")) + f" | past - nearest {f(r['past storms minus nearest'])} | worst case - nearest {f(r['worst case minus nearest'])} | worst case - past {f(r['worst case minus past storms'])} | margin {e}", flush=True)
    return out


def cust_sum(P, st, cust):
    return pd.Series(cust, index=st).groupby(level=0).sum().reindex(P.index).to_numpy()


def law():
    E, *_ = storms(); E["pace"] = E.fall / (3 * E.n); E = E[(E.pace > 0)].copy(); E["nb"] = np.expm1(E.r1); out = {}
    for nm, lo_, hi_ in (("0.1-1%", .1, 1), ("1-3%", 1, 3), ("3-10%", 3, 10), ("above 10%", 10, 1e3), ("above 3%", 3, 1e3)):
        S = E[(E.nb >= lo_) & (E.nb < hi_)]; S = S[S.groupby("cty").cty.transform("size") > 1]; ts = T_ABS0 + pd.to_timedelta(S.t, unit="h"); cl = (ts.dt.quarter * 8 + ts.dt.hour // 3).to_numpy(); V = np.c_[np.log(S.pace), np.log(S.nb), np.log(S.share.clip(1e-4))]; Z = fast_demean(V, [np.unique(S.cty, return_inverse=True)[1], np.unique(cl, return_inverse=True)[1]], None)
        y, X = Z[:, 0], Z[:, 1:]; Mi = np.linalg.inv(X.T @ X); b = Mi @ X.T @ y; e = y - X @ b; k = np.unique(S.cl, return_inverse=True)[1]; U = np.zeros((k.max() + 1, 2)); np.add.at(U, k, X * e[:, None]); se = np.sqrt(np.diag(Mi @ (U.T @ U) @ Mi)); out[nm] = dict(neighbours=[float(b[0]), float(b[0] - 1.96 * se[0]), float(b[0] + 1.96 * se[0])], own_peak=[float(b[1]), float(b[1] - 1.96 * se[1]), float(b[1] + 1.96 * se[1])], episodes=len(S)); W = Mi @ (U.T @ U) @ Mi; q = float(np.sqrt(W.sum())); out[nm]["both"] = [float(b.sum()), float(b.sum() - 1.96 * q), float(b.sum() + 1.96 * q)]; v = out[nm]; print(f"    everything 1% larger, neighbours {nm}: pace {v['both'][0]:+.2f} [{v['both'][1]:+.2f}, {v['both'][2]:+.2f}] | storms {k.max() + 1}"); print(f"neighbours {nm} out: pace on the neighbours' outage {v['neighbours'][0]:+.2f} [{v['neighbours'][1]:+.2f}, {v['neighbours'][2]:+.2f}], on the county's own peak {v['own_peak'][0]:+.2f} [{v['own_peak'][1]:+.2f}, {v['own_peak'][2]:+.2f}] | {len(S)} episodes", flush=True)
    return out


def scale():
    E, fips, la, lo, cust = storms(); D = haversine(la, lo, la, lo); size = ((D > 0) & (D <= 150)).astype(float) @ cust; land = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1"); land.columns = [c.strip() for c in land.columns]; dens = cust / np.maximum(land.set_index("GEOID").ALAND.reindex(fips).to_numpy(float) / 1e6, 1e-3); E["pace"] = E.fall / (3 * E.n); E = E[E.pace > 0].copy(); E["nb"] = np.expm1(E.r1); out = {}
    for nm, a, b in (("1-3%", 1, 3), ("above 3%", 3, 1e3)):
        S = E[(E.nb >= a) & (E.nb < b)]; ts = T_ABS0 + pd.to_timedelta(S.t, unit="h"); cl = (ts.dt.quarter * 8 + ts.dt.hour // 3).to_numpy()
        for tag, extra in (("", []), (", density and size of the county held", [np.log(dens[S.cty]), np.log(cust[S.cty])])):
            V = np.column_stack([np.log(S.pace), np.log(S.nb), np.log(size[S.cty]), np.log(S.share.clip(1e-4)), *extra]); Z = fast_demean(V, [np.unique(cl, return_inverse=True)[1], np.zeros(len(S), int)], None); y, X = Z[:, 0], Z[:, 1:]; Mi = np.linalg.inv(X.T @ X); q = Mi @ X.T @ y; e = y - X @ q; k = np.unique(S.cl, return_inverse=True)[1]; U = np.zeros((k.max() + 1, X.shape[1])); np.add.at(U, k, X * e[:, None]); se = np.sqrt(np.diag(Mi @ (U.T @ U) @ Mi)); v = lambda c: [float(q[c]), float(q[c] - 1.96 * se[c]), float(q[c] + 1.96 * se[c])]  # noqa: E731
            out[nm + tag] = dict(share_out=v(0), customers_in_region=v(1), episodes=len(S)); f = lambda r: f"{r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]"; print(f"neighbours {nm} out{tag}: pace on the share out {f(v(0))}, on the number of customers in the region {f(v(1))} | {len(S)} episodes", flush=True)  # noqa: E731
    return out


if __name__ == "__main__":
    a = _ARGS[0]; res = globals()[a](); (RES / f"dm_stage_{a}.json").write_text(json.dumps(res, indent=1) + "\n")
