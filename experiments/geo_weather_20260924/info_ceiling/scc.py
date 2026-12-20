"""Shared-clock conformal (SCC): the primitive's building blocks, shared by the screen (explore_hybrid/scc_screen.py) and the
registered test (scc_test.py). Notes: notes/SCC_20261220_ZH.md.

The county margin is the analog margin of J26 (K = 100 training rows nearest in the four lead host predictions, same burden class);
each scenario draws one analog row and carries its whole four-lead trajectory. SCC keeps every county's multiset of draws and only
re-pairs the draws across counties: each county's draws are sorted by their workload fraction (the restoration "clock": area under
the remaining-outage curve) and the m-th scenario takes the draw whose rank equals the rank of the latent
    S[c, m] = sqrt(rho) W[m] + sqrt(1 - rho) eps[c, m],   W, eps iid N(0, 1),
one storm-wide factor W per scenario. rho is the one constant, chosen by split conformal on calibration regions: the score of a
region is the smallest rho on the grid whose (nested) central 1 - alpha interval of the scenario total covers the observed total.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from sklearn.neighbors import NearestNeighbors

from joint_decision import WTS
from joint_gap import EVAL, MDRAW, SEED

K_AN = 100
RHO_GRID = np.r_[np.arange(0.0, 0.20, 0.005), np.arange(0.20, 0.50, 0.01), np.arange(0.50, 1.0001, 0.025)]
ALPHAS = (0.05, 0.10, 0.15, 0.20)
BINS = (5, 7, 10, 15, 30)                      # size bins 5-6, 7-9, 10-14, 15-29, 30+ counties
CONF_BINS = (5, 7, 10, 15)                     # the registered CONF bins (J21 / M3)


def wfrac(Y4):
    """Workload fraction (hours) of a four-lead trajectory: trapezoid on 0, 6, 12, 24, 48 h, outcomes clipped to [0, 1.5]."""
    Y = np.clip(Y4, 0, 1.5)
    return WTS[0] + (Y * np.array(WTS[1:])).sum(-1)


def analog_sets(R, query, ref_ok, fold_excl=True):
    """[len(query), K_AN] analog rows for each query row: reference rows (ref_ok mask, finite four-lead outcomes) in the same burden
    class, nearest in the four lead host predictions standardized by the reference rows; a query row never takes analogs from its own
    fold when fold_excl."""
    fl = R["fold"]; jev = [R["lags"].index(L) for L in EVAL]; P4 = R["pred"][:, jev]; Y4 = R["Y"][:, jev]
    ref = ref_ok & np.isfinite(Y4).all(1); mu, sd = P4[ref].mean(0), P4[ref].std(0); Z = (P4 - mu) / sd
    A = np.full((len(query), K_AN), -1, np.int64)
    keys = np.c_[R["bcls"][query], fl[query] if fold_excl else np.zeros(len(query), int)]
    for c, f in {tuple(k) for k in keys.tolist()}:
        qi = np.flatnonzero((keys[:, 0] == c) & (keys[:, 1] == f))
        rr = np.flatnonzero(ref & (R["bcls"] == c) & ((fl != f) if fold_excl else True))
        assert len(rr) >= K_AN, f"burden class {c} fold {f}: {len(rr)} reference rows"
        _, ix = NearestNeighbors(n_neighbors=K_AN).fit(Z[rr]).kneighbors(Z[query[qi]]); A[qi] = rr[ix]
    assert (A >= 0).all()
    return A


def ind_draws(A_rows, storm, sd, n):
    """IND analog draws [n, MDRAW] (row indices) with J26's random numbers (generate's IND uniforms)."""
    U = ndtr(np.random.default_rng([SEED + sd, int(storm) % (2 ** 31)]).standard_normal((n, MDRAW)))
    return A_rows[np.arange(n)[:, None], np.minimum((U * K_AN).astype(np.int64), K_AN - 1)]


def latent(storm, sd, n):
    """SCC's random numbers for one storm: W [MDRAW], eps [n, MDRAW] (fixed across rho: common random numbers)."""
    rs = np.random.default_rng([SEED + sd, int(storm) % (2 ** 31), 77])
    return rs.standard_normal(MDRAW), rs.standard_normal((n, MDRAW))


def reorder(D, key, S):
    """Re-pair county draws: D [n, MDRAW] draw ids, key [n, MDRAW] their workload fractions; scenario m of county c takes the draw whose
    rank (by key) equals the rank of S[c, m] among S[c, :]. Keeps every county's multiset of draws."""
    o = np.argsort(key, axis=1, kind="stable"); Ds = np.take_along_axis(D, o, axis=1)
    rk = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable")
    return np.take_along_axis(Ds, rk, axis=1)


def scc_draws(D, key, W, eps, rho):
    return reorder(D, key, np.sqrt(rho) * W[None, :] + np.sqrt(1.0 - rho) * eps)


def central(T, alpha):
    return np.quantile(T, alpha / 2, axis=-1), np.quantile(T, 1 - alpha / 2, axis=-1)


def conformal_q(s, alpha):
    """The ceil((N + 1)(1 - alpha))-th smallest finite score (the largest when that exceeds N, as M3's rule; 1 with no scores)."""
    x = np.sort(np.asarray(s, float)); x = x[np.isfinite(x)]; N = len(x); k = int(np.ceil((N + 1) * (1 - alpha)))
    return float(x[min(k, N) - 1]) if N else 1.0


def size_bin(n, bins=BINS):
    return np.digitize(n, bins) - 1


def winkler(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * np.clip(lo - y, 0, None) + (2 / alpha) * np.clip(y - hi, 0, None)
