"""Data mining for the design (exploratory, public US county outages 2018-2025, cached step table; no model): what is one more repair crew worth?

Theory: if repair is a queue, customer-hours W(A, m) = m W(A / m, 1), so 1% more crews saves (elasticity of the mean time out to all damage)%. The mean
time out is measured from each county's peak on; "all damage" is the county's own peak and the outage in the four rings around it, all 1% larger.
Counties are compared with themselves across storms (county effects, season x hour effects, errors by storm).

  value   the elasticity by the neighbours' outage; what 10% more crews would have saved; the part that a county-by-county reading misses
  shape   one saturating load, 1 + k0 own + k1 neighbours, against logs: does one pair of constants give the slowdown at every storm size?
Limits: if large storms are also harder to repair, the value is overstated; if outside help grows with the storm, it is understated.

  later   the same from 12 and 24 h after the peak on; passed: only where the storm is over at the county's peak

usage: python dm_value.py value | later | passed | shape | build_old | replicate
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import pandas as pd

import congestion_border as cb
from congestion_border import BSTEPS
from congestion_structure import EVIDENCE_CACHE
from congestion_replication import EPS, T_ABS0, county_table
from dm_utility import fast_demean
from probe import RES

BINS = [("below 0.1%", 0, .1), ("0.1-1%", .1, 1), ("1-3%", 1, 3), ("3-10%", 3, 10), ("above 10%", 10, 1e3)]


OLD = EVIDENCE_CACHE / "scaling_steps_2014_2017.parquet"                                # not in git
SRC = [BSTEPS]                                                                          # which step table is read


def build_old():
    """The same step table for the years 2014 (from November) to 2017: same code and rules as 2018-2025."""
    cb.DATA_START = pd.Timestamp("2014-01-01"); A = cb.build([2014, 2015, 2016, 2017]); A.to_parquet(OLD); print(f"{len(A)} steps, {A.ep.nunique()} episodes, {A.clA.nunique()} storms, {A.cty.nunique()} counties")


def replicate():
    """Registered (notes/SCALING_TEST_SCOPE_20261222_ZH.md): the reading on 2014-2017, constants of the one load frozen at their 2018-2025 values."""
    SRC[0] = OLD; out = value(); out["R1, large minus small storms"] = gap(); out["R4, large minus small storms once the storm has passed"] = gap(True); print("once the storm has passed:"); out["passed"] = value(0, False, True)
    w = np.array([out[n]["share_of_customer_hours"] for n, *_ in BINS]); q = np.array([out[n]["all_damage"] for n, *_ in BINS]); se = (q[:, 2] - q[:, 0]) / 1.96; c = np.clip(q[:, 0], 0, 1); g = float(np.sqrt(((w * se) ** 2).sum())); out["R2, waiting share"] = [float((w * c).sum()), float((w * c).sum() - 1.96 * g), float((w * c).sum() + 1.96 * g)]
    E = episodes(); load = .01 * E.own + .3 * E.b1; el = load / (1 + load); out["R3, one load with frozen constants"] = [dict(neighbours=n, measured=out[n]["all_damage"], predicted=float(el[(E.b1 >= lo) & (E.b1 < hi)].mean())) for n, lo, hi in BINS]
    for k in ("R1, large minus small storms", "R4, large minus small storms once the storm has passed"): print(k + ": %.2f [%.2f, %.2f]" % tuple(out[k]))
    print("R2, waiting share: %.0f%% [%.0f, %.0f]" % tuple(100 * x for x in out["R2, waiting share"])); print("R3, frozen one-load prediction / measured: " + " | ".join(f"{r['neighbours']}: {r['predicted']:.2f} / {r['measured'][0]:.2f} [{r['measured'][1]:.2f}, {r['measured'][2]:.2f}]" for r in out["R3, one load with frozen constants"])); return out


def episodes(start=0, over=False):
    """start: hours after the county's peak from which the time out is measured. over: keep only episodes in which the storm has passed at the county's
    peak: neither the county nor the area within 150 km rises again by more than 5%."""
    cust = county_table()[3]; A = pd.read_parquet(SRC[0], columns=["ep", "clA", "tabs", "dy", "ls", "since", "cty", "r0", "r1", "r2", "r3"]).sort_values(["ep", "since"], kind="stable"); A = A[A.since >= start]; A["f"] = np.exp(A.ls) - EPS; A["up"] = (A.f - A.groupby("ep").f.shift(1)).clip(lower=0); g = A.groupby("ep"); rise = lambda k: np.expm1(g[f"r{k}"].max()) / np.maximum(np.expm1(g[f"r{k}"].first()), .05) - 1  # noqa: E731
    E = pd.DataFrame(dict(cl=g.clA.first(), cty=g.cty.first().astype(int), own=100 * g.f.first(), t=g.tabs.first(), sum=g.f.sum(), n=g.size(), fall=-g.dy.sum(), passed=(g.up.sum() / g.f.first() < .05) & (rise(0) < .05) & (rise(1) < .05), **{f"b{k}": np.expm1(g[f"r{k}"].max()) for k in range(4)})); E = E[(E.fall > 0) & (E.passed | (not over))].copy()
    E["H"] = 3 * E["sum"] / (E.own / 100); E["W"] = cust[E.cty] * 3 * E["sum"]; ts = T_ABS0 + pd.to_timedelta(E.t, unit="h"); E["clock"] = (ts.dt.quarter * 8 + ts.dt.hour // 3).to_numpy(); return E.reset_index(drop=True)


def ols(y, X, cl):
    Mi = np.linalg.pinv(X.T @ X); b = Mi @ (X.T @ y); e = y - X @ b; k = np.unique(cl, return_inverse=True)[1]; U = np.zeros((k.max() + 1, X.shape[1])); np.add.at(U, k, X * e[:, None]); return b, Mi @ (U.T @ U) @ Mi, 1 - (e ** 2).sum() / (y ** 2).sum()


def value(start=0, full=True, over=False):
    E = episodes(start, over); out = {}; L = lambda v: np.log(np.maximum(v, .01))  # noqa: E731
    tot = E.W.sum(); eta, var, miss, w = [], [], [], []
    for nm, lo, hi in BINS:
        S = E[(E.b1 >= lo) & (E.b1 < hi)]; share = float(S.W.sum() / tot); S = S[S.groupby("cty").cty.transform("size") > 1]; V = fast_demean(np.c_[np.log(S.H), L(S.own), L(S.b0), L(S.b1), L(S.b2), L(S.b3)], [np.unique(S.cty, return_inverse=True)[1], np.unique(S.clock, return_inverse=True)[1]], None); b, C, _ = ols(V[:, 0], V[:, 1:], S.cl.to_numpy())
        one = np.ones(5); e, s = float(b.sum()), float(np.sqrt(one @ C @ one)); o, so = float(b[0]), float(np.sqrt(C[0, 0])); out[nm] = dict(all_damage=[e, e - 1.96 * s, e + 1.96 * s], own_only=[o, o - 1.96 * so, o + 1.96 * so], rings=b[1:].tolist(), episodes=len(S), storms=int(S.cl.nunique()), share_of_customer_hours=share, mean_hours_out=float(np.average(S.H, weights=S.W / S.H)))
        eta.append(e); var.append(s ** 2); miss.append(o); w.append(share); print(f"neighbours {nm}: 1% more crews saves {e:.2f}% [{e - 1.96 * s:.2f}, {e + 1.96 * s:.2f}] | through the county's own damage only {o:.2f}% [{o - 1.96 * so:.2f}, {o + 1.96 * so:.2f}] | rings {np.round(b[1:], 2).tolist()} | {share:.0%} of the customer-hours, {len(S)} episodes, {S.cl.nunique()} storms", flush=True)
    eta, var, miss, w = map(np.array, (eta, var, miss, w)); c = np.clip(eta, 0, 1); f = lambda m, x: float((w * x * (1 - 1 / m)).sum()); out["waiting share of the hours"] = float((w * c).sum()); print(f"share of the customer-hours that is waiting: {(w * c).sum():.0%}")  # noqa: E731
    if not full: return out
    for m in (1.1, 1.25, 1.5, 2.0):                                                     # waiting falls as 1 / m, repair does not change
        g = w * (1 - 1 / m) * ((eta > 0) & (eta < 1)); se = float(np.sqrt((g ** 2 * var).sum())); v = f(m, c); out[f"crews x {m}"] = dict(saves=v, ci=[v - 1.96 * se, v + 1.96 * se], own_only=f(m, np.clip(miss, 0, 1))); print(f"crews x {m}: saves {v:.1%} [{v - 1.96 * se:.1%}, {v + 1.96 * se:.1%}] of the customer-hours after the peak; read county by county {out[f'crews x {m}']['own_only']:.1%} (elasticities held within 0-1)")
    E["big"] = E.b1 >= 3; print(f"storm-counties with neighbours at least 3% out: {E.big.mean():.1%} of the episodes, {E.W[E.big].sum() / tot:.0%} of the customer-hours"); out["customer_hours"] = float(tot); out["episodes"] = len(E); return out


def later():
    """The same reading from 12 and 24 h after the county's peak on."""
    out = {}
    for h in (12, 24):
        print(f"from {h} h after the peak on"); out[f"from {h} h"] = value(h, False)
    return out


def gap(over=False):
    """Elasticity where the neighbours are at least 3% out minus where they are 0.1-1% out."""
    E = episodes(over=over); d = []
    for m in (E.b1 >= 3, (E.b1 >= .1) & (E.b1 < 1)):
        S = E[m]; S = S[S.groupby("cty").cty.transform("size") > 1]; L = lambda v: np.log(np.maximum(v, .01)); V = fast_demean(np.c_[np.log(S.H), L(S.own), L(S.b0), L(S.b1), L(S.b2), L(S.b3)], [np.unique(S.cty, return_inverse=True)[1], np.unique(S.clock, return_inverse=True)[1]], None); b, C, _ = ols(V[:, 0], V[:, 1:], S.cl.to_numpy()); d.append((float(b.sum()), float(np.ones(5) @ C @ np.ones(5))))  # noqa: E731
    v = d[0][0] - d[1][0]; s = float(np.sqrt(d[0][1] + d[1][1])); return [v, v - 1.96 * s, v + 1.96 * s]


def passed():
    """The same reading in episodes in which the storm has passed at the county's peak."""
    out = value(0, False, True); out["large minus small storms"] = gap(True); print("large minus small storms: %.2f [%.2f, %.2f]" % tuple(out["large minus small storms"])); return out


def shape():
    E = episodes(); E = E[E.groupby("cty").cty.transform("size") > 1].reset_index(drop=True); G = [np.unique(E.cty, return_inverse=True)[1], np.unique(E.clock, return_inverse=True)[1]]; y = np.log(E.H.to_numpy()); own, nb = E.own.to_numpy(), E.b1.to_numpy(); cl = E.cl.to_numpy(); dy = fast_demean(y[:, None], G, None)[:, 0]; out = {}; best = []
    for k0 in (0, .003, .01, .03, .1, .3):
        ks = (0, .03, .1, .3, 1, 3, 10); X = fast_demean(np.stack([np.log1p(k0 * own + k1 * nb) for k1 in ks], 1), G, None, 1e-6)
        for k1, x in zip(ks, X.T):
            r = dy - x; best.append((float((r ** 2).sum()), k0, k1, 1 - float((r ** 2).sum() / (dy ** 2).sum())))
    best.sort(); s, k0, k1, r2 = best[0]; z = fast_demean(np.c_[np.log(np.maximum(own, .01)), np.log(np.maximum(nb, .01))], G, None, 1e-6); b, _, rl = ols(dy, z, cl); load = k0 * own + k1 * nb; el = load / (1 + load); out["saturating load"] = dict(k0=k0, k1=k1, r2=r2); out["logs"] = dict(own=float(b[0]), neighbours=float(b[1]), r2=float(rl))
    print(f"one saturating load: k0 {k0}, k1 {k1} per 1% out, within-county R2 {r2:.3f} (coefficient fixed at 1) | logs of both, free coefficients: R2 {rl:.3f}"); v = json.loads((RES / "dm_value_value.json").read_text()); rows = []
    for nm, lo, hi in BINS:
        m = (nb >= lo) & (nb < hi); rows.append(dict(neighbours=nm, measured=v[nm]["all_damage"][0], from_one_load=float(el[m].mean()))); print(f"   neighbours {nm}: slowdown per 1% more damage, measured {rows[-1]['measured']:.2f}, from the one load {rows[-1]['from_one_load']:.2f}")
    out["bins"] = rows; return out


if __name__ == "__main__":
    a = _ARGS[0]; res = globals()[a]()
    if res is not None: (RES / f"dm_value_{a}.json").write_text(json.dumps(res, indent=1) + "\n")
