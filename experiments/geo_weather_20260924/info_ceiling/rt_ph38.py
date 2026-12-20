"""Post hoc PH38 (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict). Round-6 review responses.
(1) Matched learning curve with every baseline that can extrapolate. Large storm (threshold T in 30/50/80) = a training storm with an
    aggregate of >= T counties of any kind. Arm 0 removes the large storms' pairs from the correlogram fit and, in the 'standard'
    design, only their >= T aggregates from size-aware calibration; the 'strict' design removes them from every fitted piece
    (correlogram, 2-degree factor, size-aware calibration). Methods at arm 0 and with all storms: DEC, DECflr (floor only, the arm's b),
    KISH (one correlation over the kept storms' pairs), CC (features with the arm's DE), SZA, SZC, SZK (squared CONF1 score regressed
    on (1, n_eff - 1): the Kish form fitted on aggregates), MVK (an empty size class takes the next smaller one), and for T = 50 C3
    itself (PH38C totals) and C3SZA / C3SZC (C3's score with size-aware calibration). Seeds 0-2 for every method; DE-type methods use
    seed-0 county spreads (as PH33/PH35).
(2) Readings per T: coverage and |coverage - 0.90| of the >= T class, size-conditional error over 5-9 / 10-19 / 20-(T-1) / >= T, mean
    Winkler score of the >= T class; differences from the reference (C3 at arm 0 for T = 50, DEC at arm 0 otherwise) with 95% intervals
    and percentile-bootstrap p-values, Holm-adjusted within each endpoint over the methods of one cell, arm set and design.
(3) Direct design effect by size class (all storms, test, seed-0 draws): mean and 10%-trimmed mean of (Y_A - mu_A)^2 / sum_c s_c^2
    (mu_A = sum of county draw means, s_c = county draw spread), next to C3's modelled DE, the arm-0 DE and the coverage-equivalent
    inflation from IND coverage.
(4) Hindcast origin, T = 50, standard design: nested bootstrap (B = 200, seed 0) that resamples training storms, refits the correlogram,
    KISH's correlation, every factor and the size-aware calibrations on the resample, and pairs each with a test-cluster resample; for
    DEC, KISH, SZA, SZC and SZK at arm 0 and with all storms.
Storm (hindcast) or event-chain (daily) bootstrap, B = 2000, the draws of PH32/PH33/PH35.
  python rt_ph38.py hindcast|daily J4|J11 [smoke]   -> results/v1/info_ceiling/rt_ph38_{origin}_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402
import rt_ph32 as Q2  # noqa: E402
import rt_ph33 as Q3  # noqa: E402

E = P3.E
ORIGIN, SP = _ARGS[0], _ARGS[1]
SMOKE = len(_ARGS) > 2 and _ARGS[2] == "smoke"
SEEDS = (0,) if SMOKE else (0, 1, 2)
THRESH = (50,) if SMOKE else (30, 50, 80)
AL = 0.10
BN = 3 if SMOKE else 200
GRID = np.geomspace(10.0, 3000.0, 40)
BASE_M = ("DEC", "DECflr", "KISH", "CC", "SZA", "SZC", "SZK", "MVK")
C3_M = ("C3", "C3SZA", "C3SZC")
CAP = {}
E.SPEC["C3A0"] = ("C3R0", "stretch")


# ------------------------------------------------------------------------------------------- hooks on PH33's runners (no copy)
def _hook_loaders():
    if ORIGIN == "hindcast":
        import scc_ext as SX
        orig = SX.rows_b

        def rows_b(*a, **k):
            R, x = orig(*a, **k); CAP.setdefault("gid_of_row", np.asarray(R["g"])); return R, x
        SX.rows_b = rows_b
        CAP["fit"] = lambda num, cnt: np.asarray(SX.corr_fit(num, cnt), float)
    else:
        import rt_c3 as RC
        orig = RC.load

        def load(*a, **k):
            R, x = orig(*a, **k); CAP.setdefault("gid_of_row", R.sid.to_numpy()); return R, x
        RC.load = load
        CAP["fit"] = lambda num, cnt: np.asarray(RC.corr_fit(num, cnt), float)


_orig_pair_stats = Q3.pair_stats


def _pair_stats(groups_rows, z, xyz, near_edges):
    if "groups" not in CAP:                                     # first call = training storms (the correlogram's input)
        zm, zv = np.nanmean(z), np.nanvar(z); nb = len(near_edges) - 1; NUM, CNT, SA, CA, gid = [], [], [], [], []
        for idx in groups_rows:
            if len(idx) < 2:
                continue
            zz = z[idx] - zm; xx = xyz[idx]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1); iu = np.triu_indices(len(idx), 1)
            pr = (zz[:, None] * zz[None, :])[iu] / zv; b = np.digitize(d[iu], near_edges) - 1; ok = (b >= 0) & (b < nb)
            NUM.append(np.bincount(b[ok], pr[ok], minlength=nb)); CNT.append(np.bincount(b[ok], minlength=nb).astype(float))
            SA.append(float(pr.sum())); CA.append(float(len(pr))); gid.append(CAP["gid_of_row"][idx[0]])
        CAP["groups"] = dict(NUM=np.array(NUM), CNT=np.array(CNT), SA=np.array(SA), CA=np.array(CA), gid=np.array(gid, np.int64)); _refits()
    return _orig_pair_stats(groups_rows, z, xyz, near_edges)


def _fit_w(w):
    g = CAP["groups"]; return CAP["fit"]((g["NUM"] * w[:, None]).sum(0), (g["CNT"] * w[:, None]).sum(0))


def _icc_w(w):
    g = CAP["groups"]; return float((g["SA"] * w).sum() / max((g["CA"] * w).sum(), 1.0))


def _refits():
    gid = CAP["groups"]["gid"]; CAP["refit"], CAP["icc"] = {}, {}
    for T, big in CAP["big"].items():
        assert np.isin(big, gid).all(), "large training storms missing from the correlogram's storms"
        w = (~np.isin(gid, big)).astype(float); CAP["refit"][T] = _fit_w(w); CAP["icc"][T] = _icc_w(w)
    one = np.ones(len(gid)); CAP["refit"]["all"] = _fit_w(one); CAP["icc"]["all"] = _icc_w(one)


def _agg_stats(G, rows, X, xyz_all, ells, kinds=None):
    """Q3.agg_stats plus sum_c s_c^2 and sum_c mean_c per aggregate, L at the refits' ranges and on GRID; the training call
    (kinds = ('cell2',)) is computed for every kind and stored, then returned for 2-degree regions only."""
    ells = dict(ells)
    for T, (a_, l_, b_) in CAP["refit"].items():
        ells[f"r{T}"] = l_
    for i, l_ in enumerate(GRID):
        ells[f"g{i}"] = float(l_)
    sig, mu_c = X.std(1), X.mean(1); out = {}
    for kind, (mem, sto) in G.items():
        if not len(mem):
            continue
        ne = np.ones(len(mem)); den = np.zeros(len(mem)); mu = np.zeros(len(mem)); L = {k: np.zeros(len(mem)) for k in ells}
        for gi, m in enumerate(mem):
            sm = sig[m]; dn = float((sm ** 2).sum()); mu[gi] = float(mu_c[m].sum()); den[gi] = dn
            if dn <= 0:
                continue
            ne[gi] = float(sm.sum() ** 2 / dn); xx = xyz_all[rows[m]]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1)
            for k, l in ells.items():
                K = np.exp(-d / l); np.fill_diagonal(K, 0.0); L[k][gi] = float(sm @ K @ sm / dn)
        out[kind] = dict(n=np.array([len(m) for m in mem]), neff=ne, L=L, den=den, mu=mu, storm=np.asarray(sto))
    if kinds == ("cell2",):
        CAP["st_tr_all"] = out; return {"cell2": out["cell2"]}
    return out


Q3.pair_stats = _pair_stats
Q3.agg_stats = _agg_stats


# ----------------------------------------------------------------------------------------------------------- helpers
def edges_of(T):
    return np.asarray((10, 20, T))


def cls_T(n, T):
    return np.searchsorted(edges_of(T), n, side="right")


def L_interp(st, l_):
    x = np.log(GRID); Lg = np.stack([st["L"][f"g{i}"] for i in range(len(GRID))], 1); t = np.clip(np.log(l_), x[0], x[-1])
    j = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2); u = (t - x[j]) / (x[j + 1] - x[j])
    return Lg[:, j] * (1 - u) + Lg[:, j + 1] * u


def de_of(st, a, l_, b, key=None):
    L = st["L"][key] if key is not None else L_interp(st, l_)
    return 1 + b * (st["neff"] - 1) + a * L


def pool_all(Pt_, base, sd, kinds):
    S, C, K, ST, W, N = Q2.pool(Pt_, base, sd, kinds); return S, K, ST, N


def storm_class_w(ST, c):
    _, inv, cnt = np.unique(ST * 8 + c, return_inverse=True, return_counts=True); return 1.0 / cnt[inv]


def wq_c(s, w):
    """Conformal quantile with multiplicity weights (test weight one): the scc.conformal_q rule when all weights are one."""
    keep = w > 0; s, w = s[keep], w[keep]
    return Q2.wq(s, w)


def mondrian(S, c, W, keep, T):
    f = np.full(4, np.nan)
    for j in range(4):
        m = keep & (c == j)
        if m.any():
            f[j] = Q2.wq(S[m], W[m])
    for j in range(4):
        if np.isnan(f[j]):
            lo = [i for i in range(j - 1, -1, -1) if not np.isnan(f[i])]; hi = [i for i in range(j + 1, 4) if not np.isnan(f[i])]
            f[j] = f[lo[0]] if lo else f[hi[0]]
    return f


def mv_feat(kidx, c, nk, ncl):
    X = np.zeros((len(c), nk + ncl - 1)); X[np.arange(len(c)), kidx] = 1.0
    for j in range(1, ncl):
        X[c == j, nk + j - 1] = 1.0
    return X


# ------------------------------------------------------------------------------------------------- interval methods
def run_methods(Pt, Ptr, Pt38, Ptr38, st_te, st_c2, ne_pool, T, arm, design, sd, kinds):
    """Intervals per kind for every method of one (T, arm, design, seed). arm = 'arm0' or 'all'."""
    big = CAP["big"][T] if arm == "arm0" else np.zeros(0, np.int64)
    strict = design == "strict" and arm == "arm0"
    a_, l_, b_ = CAP["refit"][T if arm == "arm0" else "all"]; key = f"r{T if arm == 'arm0' else 'all'}"; icc = CAP["icc"][T if arm == "arm0" else "all"]
    c2 = Ptr.k["cell2"]; keep_c2 = ~np.isin(c2["storm"], big) if strict else np.ones(len(c2["y"]), bool)
    DEt = {k: {"DEC": de_of(s, a_, l_, b_, key), "DECflr": 1 + b_ * (s["neff"] - 1), "KISH": 1 + icc * (s["neff"] - 1)} for k, s in st_te.items()}
    DEc = {"DEC": de_of(st_c2, a_, l_, b_, key), "DECflr": 1 + b_ * (st_c2["neff"] - 1), "KISH": 1 + icc * (st_c2["neff"] - 1)}
    out = {}; kte = [k for k in Pt.k if len(Pt.k[k]["y"])]
    for m in ("DEC", "DECflr", "KISH"):
        f = Q2.wq(Q3.de_score(c2, sd, DEc[m])[keep_c2], np.ones(int(keep_c2.sum())))
        out[m] = {k: Q3.de_interval(Pt.k[k], sd, DEt[k][m], f) for k in kte}
    s2 = E.score(c2, "CONF1", sd, AL); Xc = np.c_[np.ones(len(s2)), np.log(c2["n"].astype(float)), np.log(np.maximum(DEc["DEC"], 1e-6))]
    beta = P3._qr(Xc[keep_c2], s2[keep_c2], 1 - AL)
    out["CC"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), np.log(Pt.k[k]["n"].astype(float)),
                                                                         np.log(np.maximum(DEt[k]["DEC"], 1e-6))] @ beta, 0.1, 10.0)) for k in kte}
    S, K, ST, N = pool_all(Ptr, "CONF1", sd, kinds); c = cls_T(N, T); W = storm_class_w(ST, c)
    keep = (~np.isin(ST, big)) if strict else ~(np.isin(ST, big) & (c == 3))
    fz = mondrian(S, c, W, keep, T); out["SZA"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, fz[cls_T(Pt.k[k]["n"], T)]) for k in kte}
    bz = Q2.qr(np.c_[np.ones(len(S)), np.log(N)][keep], S[keep], W[keep])
    out["SZC"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), np.log(Pt.k[k]["n"].astype(float))] @ bz, 0.1, 10.0)) for k in kte}
    bk = Q2.qr(np.c_[np.ones(len(S)), ne_pool - 1][keep], (S ** 2)[keep], W[keep])
    out["SZK"] = {k: E.interval(Pt.k[k], "CONF1", sd, AL, np.clip(np.sqrt(np.clip(np.c_[np.ones(len(Pt.k[k]["n"])), st_te[k]["neff"] - 1] @ bk, 0.01, 100.0)), 0.1, 10.0))
                  for k in kte}
    cmax = int(c[keep].max()); ce = np.minimum(c, cmax); bm = Q2.qr(mv_feat(K, ce, len(kinds), cmax + 1)[keep], S[keep], W[keep])
    out["MVK"] = {}
    for k in kte:
        d = Pt.k[k]; ki = kinds.index(k)
        X = mv_feat(np.full(len(d["n"]), ki), np.minimum(cls_T(d["n"], T), cmax), len(kinds), cmax + 1)
        out["MVK"][k] = E.interval(d, "CONF1", sd, AL, np.clip(X @ bm, 0.1, 10.0))
    if T == 50 and Pt38 is not None:
        if arm == "arm0":
            P_te, P_tr, base = Pt38, Ptr38, "C3A0"
        else:
            P_te, P_tr, base = Pt, Ptr, "C3"
        cc2 = P_tr.k["cell2"]; f3 = Q2.wq(E.score(cc2, base, sd, AL)[keep_c2], np.ones(int(keep_c2.sum())))
        out["C3"] = {k: E.interval(P_te.k[k], base, sd, AL, f3) for k in kte}
        S3, K3, ST3, N3 = pool_all(P_tr, base, sd, kinds); c3_ = cls_T(N3, 50); W3 = storm_class_w(ST3, c3_)
        keep3 = (~np.isin(ST3, big)) if strict else ~(np.isin(ST3, big) & (c3_ == 3))
        f3a = mondrian(S3, c3_, W3, keep3, 50); out["C3SZA"] = {k: E.interval(P_te.k[k], base, sd, AL, f3a[cls_T(P_te.k[k]["n"], 50)]) for k in kte}
        b3 = Q2.qr(np.c_[np.ones(len(S3)), np.log(N3)][keep3], S3[keep3], W3[keep3])
        out["C3SZC"] = {k: E.interval(P_te.k[k], base, sd, AL, np.clip(np.c_[np.ones(len(P_te.k[k]["n"])), np.log(P_te.k[k]["n"].astype(float))] @ b3, 0.1, 10.0))
                        for k in kte}
    return out


def accumulate(Pt, Ptr, Pt38, Ptr38, st_te, st_c2, ne_pool, T, arm, design, kinds):
    acc = {}
    for sd in SEEDS:
        for m, iv in run_methods(Pt, Ptr, Pt38, Ptr38, st_te, st_c2, ne_pool, T, arm, design, sd, kinds).items():
            a = acc.setdefault(m, {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()})
            for k, (l_, h_) in iv.items():
                y = Pt.k[k]["y"]; a[k][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); a[k][1] += E.winkler(l_, h_, y, AL) / len(SEEDS)
    return acc


# ----------------------------------------------------------------------------------------------------------- readings
def class_boot(Pt, a, CL, T, kinds):
    bs, ps, wb, wp = [], [], [], []
    for j in range(4):
        S, Cn, Wk = (np.zeros(len(CL.U)) for _ in range(3))
        for k in kinds:
            msk = cls_T(Pt.k[k]["n"], T) == j
            if msk.any():
                S += np.bincount(CL.ix[k][msk], a[k][0][msk], minlength=len(CL.U)); Wk += np.bincount(CL.ix[k][msk], a[k][1][msk], minlength=len(CL.U))
                Cn += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
        den = CL.W @ Cn; den = np.where(den > 0, den, np.nan)
        bs.append((CL.W @ S) / den); ps.append(S.sum() / max(Cn.sum(), 1)); wb.append((CL.W @ Wk) / den); wp.append(Wk.sum() / max(Cn.sum(), 1))
    bs, ps, wb, wp = np.stack(bs), np.array(ps), np.stack(wb), np.array(wp)
    return dict(cov=(bs[3], ps[3]), cal=(np.abs(bs[3] - 0.9), abs(ps[3] - 0.9)), size=(np.nanmean(np.abs(bs - 0.9), 0), float(np.mean(np.abs(ps - 0.9)))),
                wink=(wb[3], wp[3]))


def pval(b, p):
    b = b[np.isfinite(b)]
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))) if len(b) else float("nan")


def holm(ps):
    ks = list(ps); arr = np.array([ps[k] for k in ks]); o = np.argsort(arr); m = len(arr); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * arr[i])); adj[i] = run
    return {k: float(adj[i]) for i, k in enumerate(ks)}


def readings(stb, ref):
    out = {}; r = stb[ref]
    for m, s in stb.items():
        o = dict(cov=P3.ci(*s["cov"]), cal=P3.ci(*s["cal"]), size=P3.ci(*s["size"]), wink=P3.ci(*s["wink"]))
        if m != ref:
            d_cal = (s["cal"][0] - r["cal"][0], s["cal"][1] - r["cal"][1]); d_size = (s["size"][0] - r["size"][0], s["size"][1] - r["size"][1])
            d_w = ((s["wink"][0] / r["wink"][0] - 1) * 100, (s["wink"][1] / r["wink"][1] - 1) * 100)
            o.update(d_cal=P3.ci(*d_cal), p_cal=pval(*d_cal), d_size=P3.ci(*d_size), p_size=pval(*d_size), dW=P3.ci(*d_w), p_dW=pval(*d_w))
        out[m] = o
    for e in ("cal", "size", "dW"):
        adj = holm({m: o[f"p_{e}"] for m, o in out.items() if m != ref})
        for m, v in adj.items():
            out[m][f"p_{e}_holm"] = v
    return out


def direct_de(Pt, st_te, kinds, acc_ind, T=50):
    rows = []
    a0, l0, b0 = CAP["refit"][T]; aa, la, ba = CAP["refit"]["all"]
    for j in range(4):
        e2, ne, dm, d0, cv = [], [], [], [], []
        for k in kinds:
            s = st_te[k]; d = Pt.k[k]; m = (cls_T(d["n"], T) == j) & (s["den"] > 0)
            Y = d["y"][m] * d["T0"][m]; e2.append((Y - s["mu"][m]) ** 2 / s["den"][m]); ne.append(s["neff"][m])
            dm.append(de_of(s, aa, la, ba, "rall")[m]); d0.append(de_of(s, a0, l0, b0, f"r{T}")[m]); cv.append(acc_ind[k][m])
        e2, ne, dm, d0, cv = (np.concatenate(x) for x in (e2, ne, dm, d0, cv)); q = np.quantile(e2, [0.05, 0.95])
        tm = e2[(e2 >= q[0]) & (e2 <= q[1])].mean(); ie = float(P3.de_imp(np.array([cv.mean()]))[0])
        rows.append(dict(n_aggs=int(len(e2)), mean_neff=float(ne.mean()), direct_DE_mean=float(e2.mean()), direct_DE_trim10=float(tm),
                         direct_DE_median_over_chi2med=float(np.median(e2) / 0.454936), modelled_DE_all=float(dm.mean()), modelled_DE_arm0=float(d0.mean()),
                         coverage_equivalent_DE=ie, rho_direct=float((e2.mean() - 1) / max(ne.mean() - 1, 1e-9)),
                         rho_modelled_all=float((dm.mean() - 1) / max(ne.mean() - 1, 1e-9))))
    return rows


# ------------------------------------------------------------------------------------------------------ nested bootstrap
def nested(Pt, Ptr, st_te, st_c2, ne_pool, kinds, CL):
    """Hindcast, T = 50, standard design, seed 0: training-storm resample (refit everything) paired with test-cluster resample b."""
    g = CAP["groups"]; gid = g["gid"]; big = CAP["big"][50]; c2 = Ptr.k["cell2"]; sd = 0
    S, K, ST, N = pool_all(Ptr, "CONF1", sd, kinds); c = cls_T(N, 50); W0 = storm_class_w(ST, c)
    U = np.unique(np.concatenate([gid, c2["storm"], ST])); n_u = len(U); rng = np.random.default_rng([E.SEED, 38, 2, n_u])
    ix_g, ix_c2, ix_p = (np.searchsorted(U, x) for x in (gid, c2["storm"], ST))
    meth = ("DEC", "KISH", "SZA", "SZC", "SZK"); res = {f"{m}_{arm}": [] for m in meth for arm in ("arm0", "all")}

    def one(wu, wtest):
        stats = {}
        for arm in ("arm0", "all"):
            wg = wu[ix_g] * ((~np.isin(gid, big)).astype(float) if arm == "arm0" else 1.0)
            a_, l_, b_ = CAP["fit"]((g["NUM"] * wg[:, None]).sum(0), (g["CNT"] * wg[:, None]).sum(0)); icc = float((g["SA"] * wg).sum() / max((g["CA"] * wg).sum(), 1.0))
            w2 = wu[ix_c2]; DEc = {"DEC": de_of(st_c2, a_, l_, b_), "KISH": 1 + icc * (st_c2["neff"] - 1)}
            DEt = {k: {"DEC": de_of(s, a_, l_, b_), "KISH": 1 + icc * (s["neff"] - 1)} for k, s in st_te.items()}
            bigm = big if arm == "arm0" else np.zeros(0, np.int64); keep = ~(np.isin(ST, bigm) & (c == 3)); wp = W0 * wu[ix_p]; kp = keep & (wp > 0)
            iv = {}
            for m in ("DEC", "KISH"):
                f = wq_c(Q3.de_score(c2, sd, DEc[m]), w2); iv[m] = {k: Q3.de_interval(Pt.k[k], sd, DEt[k][m], f) for k in Pt.k}
            fz = mondrian(S, c, wp, kp, 50); iv["SZA"] = {k: E.interval(d, "CONF1", sd, AL, fz[cls_T(d["n"], 50)]) for k, d in Pt.k.items()}
            bz = Q2.qr(np.c_[np.ones(len(S)), np.log(N)][kp], S[kp], wp[kp])
            iv["SZC"] = {k: E.interval(d, "CONF1", sd, AL, np.clip(np.c_[np.ones(len(d["n"])), np.log(d["n"].astype(float))] @ bz, 0.1, 10.0)) for k, d in Pt.k.items()}
            bk = Q2.qr(np.c_[np.ones(len(S)), ne_pool - 1][kp], (S ** 2)[kp], wp[kp])
            iv["SZK"] = {k: E.interval(d, "CONF1", sd, AL, np.clip(np.sqrt(np.clip(np.c_[np.ones(len(d["n"])), st_te[k]["neff"] - 1] @ bk, 0.01, 100.0)), 0.1, 10.0))
                         for k, d in Pt.k.items()}
            for m, ivm in iv.items():
                S_, Cn_, Wk_ = (np.zeros((4, len(CL.U))) for _ in range(3))
                for k, (l1, h1) in ivm.items():
                    y = Pt.k[k]["y"]; cv = (l1 <= y) & (y <= h1); wk = E.winkler(l1, h1, y, AL); cl = cls_T(Pt.k[k]["n"], 50)
                    for j in range(4):
                        mk = cl == j
                        if mk.any():
                            S_[j] += np.bincount(CL.ix[k][mk], cv[mk], minlength=len(CL.U)); Wk_[j] += np.bincount(CL.ix[k][mk], wk[mk], minlength=len(CL.U))
                            Cn_[j] += np.bincount(CL.ix[k][mk], minlength=len(CL.U))
                den = Cn_ @ wtest; cov = (S_ @ wtest) / np.maximum(den, 1e-12); wkm = (Wk_ @ wtest) / np.maximum(den, 1e-12)
                stats[f"{m}_{arm}"] = dict(cov=float(cov[3]), cal=float(abs(cov[3] - 0.9)), size=float(np.mean(np.abs(cov - 0.9))), wink=float(wkm[3]))
        return stats

    point = one(np.ones(n_u), np.ones(len(CL.U)))
    for b in range(BN):
        st = one(rng.multinomial(n_u, np.full(n_u, 1.0 / n_u)).astype(float), CL.W[b])
        for k, v in st.items():
            res[k].append(v)
    out = {}
    for k, lst in res.items():
        arr = {e: np.array([x[e] for x in lst]) for e in ("cov", "cal", "size", "wink")}
        out[k] = {e: [point[k][e], float(np.quantile(arr[e], .025)), float(np.quantile(arr[e], .975))] for e in arr}
    for m in ("KISH", "SZA", "SZC", "SZK"):
        for arm in ("arm0", "all"):
            for e in ("cal", "size"):
                dd = np.array([x[e] for x in res[f"{m}_{arm}"]]) - np.array([x[e] for x in res[f"DEC_{arm}"]])
                out[f"{m}_{arm}"][f"d_{e}_vs_DEC"] = [point[f"{m}_{arm}"][e] - point[f"DEC_{arm}"][e], float(np.quantile(dd, .025)), float(np.quantile(dd, .975))]
    return out


# --------------------------------------------------------------------------------------------------------------- main
def main():
    t0 = time.time(); fn = "PHX" if ORIGIN == "hindcast" else "RTX"
    Zs = np.load(E.PARTS / f"{fn}_{SP}.npz"); Pt, Ptr = E.P(Zs, "test", SEEDS), E.P(Zs, "train", SEEDS)
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
    assert set(k for k in Pt.k if len(Pt.k[k]["y"])) <= set(kinds)
    S, K, ST, N = pool_all(Ptr, "CONF1", 0, kinds)
    CAP["big"] = {T: np.unique(ST[N >= T]) for T in THRESH}
    if 50 not in CAP["big"]:
        CAP["big"][50] = np.unique(ST[N >= 50])
    p38 = E.PARTS / f"PH38C_{ORIGIN}_{SP}.npz"; Pt38 = Ptr38 = None
    if p38.exists():
        Z38 = np.load(p38); Pt38, Ptr38 = E.P(Z38, "test", SEEDS), E.P(Z38, "train", SEEDS)
        for P_, Q_ in ((Pt, Pt38), (Ptr, Ptr38)):
            for k in Q_.k:
                assert np.array_equal(P_.k[k]["n"], Q_.k[k]["n"]) and np.array_equal(P_.k[k]["storm"], Q_.k[k]["storm"]), k
    elif not SMOKE:
        raise FileNotFoundError(p38)
    _hook_loaders()
    B = Q3.run_hindcast(SP) if ORIGIN == "hindcast" else Q3.run_daily(SP)
    cg = B["cg"]; assert np.allclose(CAP["refit"]["all"], [cg["a"], cg["l"], cg["b"]], rtol=1e-5, atol=1e-6), (CAP["refit"]["all"], cg)
    ref35 = json.loads((E.RES / f"rt_ph35_{ORIGIN}_{SP}.json").read_text())["constants_alb"]["pw_0.0"]["mean"]
    assert np.allclose(CAP["refit"][50], ref35, rtol=1e-5, atol=1e-6), (CAP["refit"][50], ref35)
    st_te, st_c2, st_all = B["st_te"], B["st_tr"]["cell2"], CAP["st_tr_all"]
    worst = Q3.check_de(st_te, Zs, "test", cg); assert worst < 1e-5, worst
    assert abs(CAP["icc"]["all"] - B["pairs_train"]["icc"]) < 1e-9, (CAP["icc"]["all"], B["pairs_train"]["icc"])
    for k in st_all:
        assert np.array_equal(st_all[k]["n"], Ptr.k[k]["n"]), k
    li = float(np.max(np.abs(L_interp(st_c2, cg["l"]) - st_c2["L"]["train"]) / np.maximum(st_c2["L"]["train"], 1e-9)))
    ne_pool = np.concatenate([st_all[k]["neff"] for k in kinds if len(Ptr.k[k]["y"])])
    assert len(ne_pool) == len(S)
    ids = {k: d["storm"] for k, d in Pt.k.items()} if ORIGIN == "hindcast" else {k: Zs[f"test|{k}|chain"] for k in Pt.k}
    CL = P3.Clusters(ids, 1 if ORIGIN == "hindcast" else 2); kte = [k for k in Pt.k if len(Pt.k[k]["y"])]
    res = {}
    for T in THRESH:
        stb = {}
        for arm, design in (("arm0", "standard"), ("arm0", "strict"), ("all", "standard")):
            acc = accumulate(Pt, Ptr, Pt38, Ptr38, st_te, st_c2, ne_pool, T, arm, design, kinds)
            for m, a in acc.items():
                for k in a:
                    assert np.isfinite(a[k][0]).all() and np.isfinite(a[k][1]).all(), (T, arm, design, m, k)
                stb[f"{m}|{arm}|{design}"] = class_boot(Pt, a, CL, T, kte)
        refm = "C3" if (T == 50 and Pt38 is not None) else "DEC"; ref = f"{refm}|arm0|standard"
        groups = {}
        for key in stb:
            m, arm, design = key.split("|"); groups.setdefault((arm, design), {})[key] = stb[key]
        rd = {}
        for (arm, design), sub in groups.items():
            rd[f"{arm}|{design}"] = readings(sub, f"{refm}|{arm}|{design}")
        rd["arm0_vs_all"] = {m: dict(d_cal=P3.ci(stb[f"{m}|arm0|standard"]["cal"][0] - stb[f"{m}|all|standard"]["cal"][0],
                                                 stb[f"{m}|arm0|standard"]["cal"][1] - stb[f"{m}|all|standard"]["cal"][1]))
                             for m in BASE_M + (C3_M if refm == "C3" else ()) if f"{m}|arm0|standard" in stb and f"{m}|all|standard" in stb}
        ncl = [int(len(np.unique(np.concatenate([ids[k][cls_T(Pt.k[k]["n"], T) == j] for k in kte])))) for j in range(4)]
        nag = [int(sum(int((cls_T(Pt.k[k]["n"], T) == j).sum()) for k in kte)) for j in range(4)]
        res[str(T)] = dict(reference=ref, readings=rd, n_large_train_storms=int(len(CAP["big"][T])), constants_arm0=list(map(float, CAP["refit"][T])),
                           icc_arm0=CAP["icc"][T], aggregates_per_class=nag, clusters_per_class=ncl)
        print(f"  {ORIGIN} {SP} T={T} done {time.time() - t0:.0f}s", flush=True)
    acc_ind = {}
    lo, hi = E.AL[AL]
    for k in kte:
        acc_ind[k] = np.mean([((Pt.k[k]["q"]["IND"][sd][:, lo] <= Pt.k[k]["y"]) & (Pt.k[k]["y"] <= Pt.k[k]["q"]["IND"][sd][:, hi])) for sd in SEEDS], 0)
    dde = direct_de(Pt, st_te, kte, acc_ind)
    nb = nested(Pt, Ptr, st_te, st_c2, ne_pool, kinds, CL) if ORIGIN == "hindcast" else None
    if SMOKE:
        print(ORIGIN, SP, f"smoke ok ({time.time() - t0:.0f}s): thresholds {list(res)}, L-interp rel err {li:.1e}, nested {'yes' if nb else 'no'}", flush=True)
        return
    out = dict(design="notes/SCC_20261220_ZH.md PH38 (registered before running)", origin=ORIGIN, split=SP, seeds=list(SEEDS),
               constants_all=list(map(float, CAP["refit"]["all"])), icc_all=CAP["icc"]["all"], L_interp_max_rel_err=li,
               learning_curve=res, direct_DE=dde, nested_bootstrap=nb)
    path = E.RES / f"rt_ph38_{ORIGIN}_{SP}.json"
    path.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print(ORIGIN, SP, f"done {time.time() - t0:.0f}s ->", path.name, flush=True)


if __name__ == "__main__":
    main()
