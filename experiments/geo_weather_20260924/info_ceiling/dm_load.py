"""Data mining for the design (exploratory, public US county outages 2018-2025): which neighbour load sets the pace of recovery, the customers still
out now, or the damage the storm has done so far?

If crews work through a fixed number of faults per hour and customers of large faults come back first, the pace in customers is set by the storm's
total work, not by the customers still out. Steps, outcome and controls: congestion_border.py (county and storm x 6 h effects, errors by storm).
  now       the four distance rings at the start of the step
  so far    the largest value of each ring since the county's own peak (a net count can only show the damage as its running maximum)
  at start  each ring at the first step of the episode

coming  when a county has just peaked, how much of the neighbours' load is still to come, and does the pace follow the load at that moment or the
          largest load reached later? The later value is not known at that moment, so this is the most a forecast of the load could add.

usage: python dm_load.py race | pace | coming
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy import stats

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import pandas as pd

from congestion_border import BSTEPS
from congestion_replication import SINCE
from dm_utility import fast_demean
from probe import RES

R = ["r0", "r1", "r2", "r3"]


def steps():
    A = pd.read_parquet(BSTEPS, columns=["ep", "clA", "tabs", "dy", "ls", "since", "cty", *R]).sort_values(["ep", "since"], kind="stable").reset_index(drop=True); g = A.groupby("ep", sort=False)[R]; return A.join(g.cummax().add_suffix("_m")).join(g.transform("first").add_suffix("_g"))


def fit(S, blocks, unit="cty"):
    since = S.since.to_numpy(); ctl = np.c_[S.ls.to_numpy(), np.stack([(since >= s) for s in SINCE], 1).astype(float)]; cols = [c for b in blocks.values() for c in b]
    g = [np.unique(S[unit].to_numpy().astype(np.int64), return_inverse=True)[1], np.unique(S.clA.to_numpy().astype(np.int64) * 100000 + S.tabs.to_numpy().astype(np.int64) // 6, return_inverse=True)[1]]; Z = fast_demean(np.c_[S.dy.to_numpy(float), S[cols].to_numpy(float), ctl], g, None); y, X = Z[:, 0], Z[:, 1:]
    Mi = np.linalg.pinv(X.T @ X); b = Mi @ (X.T @ y); e = y - X @ b; ids, k = np.unique(S.clA.to_numpy(), return_inverse=True); U = np.zeros((len(ids), X.shape[1])); np.add.at(U, k, X * e[:, None]); G = len(ids); I = U @ Mi * np.sqrt(G / (G - 1)); q = stats.t.ppf(.975, G - 1); out = {"r2": float(1 - (e ** 2).sum() / (y ** 2).sum())}; c = 0
    for nm, v in blocks.items():
        w = np.zeros(X.shape[1]); w[c:c + len(v)] = 1; c += len(v); s = float(np.sqrt(((I @ w) ** 2).sum())); out[nm] = [float(w @ b), float(w @ b - q * s), float(w @ b + q * s)]
    return out


def race():
    A = steps(); out = {}; f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    now, far, start = R, [r + "_m" for r in R], [r + "_g" for r in R]
    for nm, m in (("all steps", np.ones(len(A), bool)), ("12 h or more after the county's peak", A.since.to_numpy() >= 12), ("24 h or more", A.since.to_numpy() >= 24), ("50-150 km ring at least 5% out at the start", (A.r1_g.to_numpy() >= np.log1p(5)))):
        S = A[m].reset_index(drop=True); r = {"now": fit(S, {"now": now}), "so far": fit(S, {"so far": far}), "at start": fit(S, {"at start": start}), "both": fit(S, {"now": now, "so far": far}), "none": fit(S, {})}; out[nm] = r; v = -S.dy.mean()
        print(f"{nm}: {len(S)} steps, {S.clA.nunique()} storms, mean 3 h log decline {v:.2f}\n   R2: no neighbours {r['none']['r2']:.4f}, now {r['now']['r2']:.4f}, at start {r['at start']['r2']:.4f}, so far {r['so far']['r2']:.4f}, now and so far {r['both']['r2']:.4f}\n   sum of the ring coefficients, alone: now {f(r['now']['now'])}, so far {f(r['so far']['so far'])} | together: now {f(r['both']['now'])}, so far {f(r['both']['so far'])}", flush=True)
    return out


def pace():
    """Pace of recovery against the 50-150 km ring's largest outage: one number per county-episode (share of its customers back per hour from the peak until 90% are back)."""
    A = steps(); g = A.groupby("ep"); E = pd.DataFrame(dict(cl=g.clA.first(), n=g.size(), fall=-g.dy.sum(), r1=g.r1.max(), cty=g.cty.first(), peak=np.exp(g.ls.first()))); E["pace"] = E.fall / (3 * E.n); E = E[E.pace > 0]; E["share"] = np.expm1(E.r1); out = {}; b = [0, .1, .3, 1, 3, 10, 20, 100]; E["bin"] = np.digitize(E.share, b[1:]); rows = []
    for k, v in E.groupby("bin"):
        rows.append(dict(neighbours_out=f"{b[k]}-{b[k + 1]}%", episodes=len(v), storms=int(v.cl.nunique()), mean_share=float(v.share.mean()), pace_median=float(v.pace.median()), hours_to_half=float(np.log(2) / v.pace.median())))
    print(pd.DataFrame(rows).round(3).to_string(index=False)); big = E[E.share >= 3]; r = {}
    for nm, v in (("neighbours below 1% out", E[(E.share > .1) & (E.share < 1)]), ("1-3%", E[(E.share >= 1) & (E.share < 3)]), ("3-10%", E[(E.share >= 3) & (E.share < 10)]), ("above 10%", E[E.share >= 10])):
        x, y, c = np.log(v.share.to_numpy()), np.log(v.pace.to_numpy()), np.unique(v.cl, return_inverse=True)[1]; X = np.c_[np.ones(len(x)), x]; Mi = np.linalg.inv(X.T @ X); q = Mi @ X.T @ y; e = y - X @ q; U = np.zeros((c.max() + 1, 2)); np.add.at(U, c, X * e[:, None]); s = float(np.sqrt((Mi @ (U.T @ U) @ Mi)[1, 1])); r[nm] = [float(q[1]), float(q[1] - 1.96 * s), float(q[1] + 1.96 * s)]; print(f"elasticity of the pace to the neighbours' outage, {nm}: {q[1]:+.2f} [{q[1] - 1.96 * s:+.2f}, {q[1] + 1.96 * s:+.2f}] ({len(v)} episodes)")
    return dict(bins=rows, elasticity=r)


def coming():
    A = steps(); g = A.groupby("ep"); E = pd.DataFrame(dict(cl=g.clA.first(), n=g.size(), fall=-g.dy.sum(), cty=g.cty.first(), tabs=g.tabs.first(), ls=g.ls.first(), a=np.expm1(g.r1.first()), z=np.expm1(g.r1.max()))); E["pace"] = E.fall / (3 * E.n); E = E[(E.pace > 0) & (E.z > .1)].copy(); E["peak"] = np.exp(E.ls); E["grow"] = E.z / np.maximum(E.a, .01); out = {}
    for nm, m in (("all episodes", E.z > .1), ("neighbours reach 3% or more", E.z >= 3), ("neighbours reach 10% or more", E.z >= 10)):
        S = E[m]; W = S.peak / S.pace; r = {f"later load at least {k} x the load at the county's peak": [float((S.grow >= k).mean()), float((W * (S.grow >= k)).sum() / W.sum())] for k in (1.25, 1.5, 2)}; hrs = pd.to_timedelta(S.tabs, unit="h"); cl = ((S.tabs // 3) % 8 + 8 * (S.tabs // 2190 % 4)).to_numpy().astype(int); base = [np.log(S.peak.clip(1e-4))]
        for lab, q in (("every episode", np.ones(len(S), bool)), ("load still to grow by half or more", (S.grow >= 1.5).to_numpy())):
            Q = S[q]; f = [np.unique(Q.cty, return_inverse=True)[1], np.unique(cl[q], return_inverse=True)[1]]; o = {}
            for tag, cols in (("neither", []), ("load at the county's peak", [np.log(Q.a.clip(.01))]), ("largest load later", [np.log(Q.z)])):
                Z = fast_demean(np.column_stack([np.log(Q.pace), base[0][q], *cols]), f, None); y, X = Z[:, 0], Z[:, 1:]; b = np.linalg.lstsq(X, y, rcond=None)[0]; o[tag] = [float(1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()), float(b[-1])]
            r[lab] = dict(episodes=int(q.sum()), storms=int(Q.cl.nunique()), r2_and_slope=o)
        out[nm] = r; print(f"{nm} ({len(S)}): " + " | ".join(f"{k}: {v[0]:.0%} of episodes, {v[1]:.0%} of outage" for k, v in r.items() if isinstance(v, list))); print("   R2 of the pace within county: " + " || ".join(f"{k} ({v['episodes']}): " + ", ".join(f"{t} {x[0]:.3f} (slope {x[1]:+.2f})" for t, x in v["r2_and_slope"].items()) for k, v in r.items() if isinstance(v, dict)), flush=True)
    return out


if __name__ == "__main__":
    a = _ARGS[0]; res = globals()[a](); (RES / f"dm_load_{a}.json").write_text(json.dumps(res, indent=1) + "\n")
