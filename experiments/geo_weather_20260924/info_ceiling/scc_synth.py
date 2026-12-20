"""Synthetic known-truth checks for design-effect conformal (DEC), notes/SCC_20261220_ZH.md (S1-S3). Pure simulation, no data.
Events: units (counties) at the points of a jittered 30 km lattice inside a random disc (radius 80-400 km); unit outcomes
Y_c = mu_c + sigma_c Z_c with heterogeneous sigma_c (lognormal) and Z jointly Gaussian with correlation kappa_e rho(d),
rho(d) = a exp(-d / l) + b (unit diagonal); every unit's predictive distribution is exact (mu_c, sigma_c known; 200 draws).
Aggregates: the event's units inside square cells of side 60-240 km (>= 5 units). Methods (alpha = 0.1):
  IND    independent pairing of unit draws
  MCP    Mondrian split conformal on aggregate totals (size bins 5-6, 7-9, 10-14, 15-29, 30+), stretch score
  PCP    pooled split conformal (one factor)
  DEC    stretch score / sqrt(DE_A) with the true correlogram (DEC*) or one fitted on calibration events (DEC)
S1 (Propositions 1-2): kappa_e = 1; IND coverage against the closed form 2 Phi(z / sqrt(DE)) - 1; conditional coverage by size and
   by DE decile; spread of conditional coverage over 200 replications with small calibration sets (20 / 50 / 200 events).
S2 (misspecification): kappa_e lognormal (sd 0.5) and two-point (90% at 0.7, 10% at 3.0, capped); marginal validity holds for all
   conformal methods; conditional coverage for large aggregates.
S3 (Proposition 3): two-stage staging LP (p = 10, t = 5) per event with scenarios from IND, MCP, PCP, DEC and the oracle copula;
   pooled regret against perfect information.
  python scc_synth.py [quick]     -> results/v1/info_ceiling/scc_synth.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_decision import C_STAGE, realized, solve  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTS = RES / "scc_synth.json"
QUICK = "quick" in _ARGS
M, ALPHA, A_, L_, B_ = 200, 0.10, 0.29, 85.0, 0.02
BINS = (5, 7, 10, 15, 30)
rng_master = np.random.default_rng(20261220)


def event(rng, kappa=1.0):
    r = rng.uniform(80, 400); g = np.arange(-r, r + 1, 30.0); X, Yy = np.meshgrid(g, g); P = np.c_[X.ravel(), Yy.ravel()]
    inside = (P ** 2).sum(1) <= r * r; P = P[inside] + rng.normal(0, 6, size=(int(inside.sum()), 2))
    n = len(P); d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    C = np.minimum(kappa, 1 / (A_ + B_)) * (A_ * np.exp(-d / L_) + B_); np.fill_diagonal(C, 1.0)
    mu = rng.lognormal(3.0, 1.0, n); sig = mu * rng.uniform(0.2, 0.6, n)
    Lc = np.linalg.cholesky(C + 1e-9 * np.eye(n)); y = mu + sig * (Lc @ rng.standard_normal(n))
    draws = mu[:, None] + sig[:, None] * rng.standard_normal((n, M))
    side = rng.choice([60.0, 120.0, 180.0, 240.0]); off = rng.uniform(0, side, 2)
    cid = np.floor((P - off) / side).astype(int); key = cid[:, 0] * 10007 + cid[:, 1]
    aggs = [np.flatnonzero(key == k) for k in np.unique(key)]; aggs = [a for a in aggs if len(a) >= 5]
    return dict(P=P, d=d, y=y, draws=draws, sig=sig, C=C, Lc=Lc, aggs=aggs)


def corr_fit(events):
    """Fit rho(d) = a exp(-d / l) + b to pair products of the exact normal scores (calibration events)."""
    from scipy.optimize import least_squares
    edges = np.r_[0, 15, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300]; mid = 0.5 * (edges[:-1] + edges[1:]); num = np.zeros(len(mid)); cnt = np.zeros(len(mid))
    for e in events:
        z = (e["y"] - e["draws"].mean(1)) / e["draws"].std(1); iu = np.triu_indices(len(z), 1); b = np.digitize(e["d"][iu], edges) - 1; ok = (b >= 0) & (b < len(mid))
        num += np.bincount(b[ok], (z[:, None] * z[None])[iu][ok], minlength=len(mid)); cnt += np.bincount(b[ok], minlength=len(mid))
    c = num / np.maximum(cnt, 1)
    return least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-mid / p[1]) + p[2] - c), x0=[0.3, 60, 0.02], bounds=([0, 1, 0], [1, 2000, 0.5])).x


def agg_rows(e, rng, corr=None, kappa_dec=1.0):
    """Per aggregate: n, DE (true and fitted), TY, IND median / central quantiles, IND totals, C3 copula totals (fitted correlogram)."""
    out = []; Zi = rng.standard_normal((len(e["y"]), M))
    X = np.take_along_axis(np.sort(e["draws"], 1), np.argsort(np.argsort(Zi, 1), 1), 1)
    cc = corr if corr is not None else (A_, L_, B_)
    Cf_all = cc[0] * np.exp(-e["d"] / cc[1]) + cc[2]; np.fill_diagonal(Cf_all, 1.0)
    Sc = np.linalg.cholesky(Cf_all + 1e-9 * np.eye(len(e["y"]))) @ rng.standard_normal((len(e["y"]), M))
    Xc = np.take_along_axis(np.sort(e["draws"], 1), np.argsort(np.argsort(Sc, 1), 1), 1)
    for a in e["aggs"]:
        s = e["sig"][a]; Ct = e["C"][np.ix_(a, a)]; de_t = s @ Ct @ s / (s @ s)
        if corr is not None:
            Cf = corr[0] * np.exp(-e["d"][np.ix_(a, a)] / corr[1]) + corr[2]; np.fill_diagonal(Cf, 1.0); de_f = s @ Cf @ s / (s @ s)
        else:
            de_f = de_t
        T = X[a].sum(0); Tc = Xc[a].sum(0)
        out.append((len(a), de_t, de_f, e["y"][a].sum(), np.median(T), np.quantile(T, ALPHA / 2), np.quantile(T, 1 - ALPHA / 2), T, Tc))
    return out


def score(md, lo, hi, y, f=1.0):
    return np.maximum((md - y) / np.maximum((md - lo) * f, 1e-9), (y - md) / np.maximum((hi - md) * f, 1e-9))


def qconf(s):
    x = np.sort(s); k = int(np.ceil((len(x) + 1) * (1 - ALPHA)))
    return x[min(k, len(x)) - 1] if len(x) else np.inf


def run_rep(rng, n_cal, n_te, kappa_fn, fit=True):
    cal_e = [event(rng, kappa_fn(rng)) for _ in range(n_cal)]; te_e = [event(rng, kappa_fn(rng)) for _ in range(n_te)]
    cf = corr_fit(cal_e) if fit else None
    C_ = [r for e in cal_e for r in agg_rows(e, rng, cf)]; T_ = [r for e in te_e for r in agg_rows(e, rng, cf)]
    arr = lambda L, i: np.array([r[i] for r in L])  # noqa: E731
    nC, deC_t, deC_f, yC, mC, lC, hC = (arr(C_, i) for i in range(7)); nT, deT_t, deT_f, yT, mT, lT, hT = (arr(T_, i) for i in range(7))
    TcC, TcT = np.stack([r[8] for r in C_]), np.stack([r[8] for r in T_])
    qc = lambda T: (np.median(T, 1), np.quantile(T, ALPHA / 2, axis=1), np.quantile(T, 1 - ALPHA / 2, axis=1))  # noqa: E731
    (mcC, lcC, hcC), (mcT, lcT, hcT) = qc(TcC), qc(TcT); f_c3 = qconf(score(mcC, lcC, hcC, yC))
    bC, bT = np.digitize(nC, BINS) - 1, np.digitize(nT, BINS) - 1; s0 = score(mC, lC, hC, yC)
    qb = {b: qconf(s0[bC == b]) for b in range(len(BINS))}
    fac = dict(IND=np.ones(len(nT)), PCP=np.full(len(nT), qconf(s0)), MCP=np.array([qb[b] for b in bT]),
               DECs=qconf(score(mC, lC, hC, yC, np.sqrt(deC_t))) * np.sqrt(deT_t), DEC=qconf(score(mC, lC, hC, yC, np.sqrt(deC_f))) * np.sqrt(deT_f))
    cov = {k: ((mT - f * (mT - lT) <= yT) & (yT <= mT + f * (hT - mT))) for k, f in fac.items()}
    wid = {k: f * (hT - lT) / np.abs(mT) for k, f in fac.items()}
    for k, f in (("C3", f_c3), ("C3R", 1.0)):
        cov[k] = (mcT - f * (mcT - lcT) <= yT) & (yT <= mcT + f * (hcT - mcT)); wid[k] = f * (hcT - lcT) / np.abs(mT)
    return dict(n=nT, de=deT_t, cov=cov, wid=wid, corr=cf, te_events=te_e, te_rows=T_, fac=fac, f_c3=f_c3,
                cal_bins={b: int((bC == b).sum()) for b in range(len(BINS))})


def summarize(rep):
    nb = np.digitize(rep["n"], BINS) - 1; out = {}
    for k, c in rep["cov"].items():
        out[k] = dict(coverage=float(c.mean()), width=float(np.median(rep["wid"][k])),
                      by_bin=[float(c[nb == b].mean()) if (nb == b).any() else None for b in range(len(BINS))])
    return out


def s1():
    rng = np.random.default_rng(1); rep = run_rep(rng, 60 if QUICK else 300, 60 if QUICK else 300, lambda r: 1.0)
    nb = np.digitize(rep["n"], BINS) - 1; de = rep["de"]; z = ndtri(1 - ALPHA / 2)
    dq = np.quantile(de, np.linspace(0, 1, 11)); dd = np.clip(np.digitize(de, dq[1:-1]), 0, 9)
    ind_pred = 2 * ndtr(z / np.sqrt(de)) - 1
    res = dict(fitted_correlogram=list(map(float, rep["corr"])), true=[A_, L_, B_], aggregates=int(len(de)), summary=summarize(rep),
               ind_closed_form_by_de_decile=[[float(np.median(de[dd == k])), float(rep["cov"]["IND"][dd == k].mean()), float(ind_pred[dd == k].mean())] for k in range(10)],
               cond_by_de_decile={k: [float(c[dd == j].mean()) for j in range(10)] for k, c in rep["cov"].items()})
    # spread of conditional coverage (largest bin) over replications with small calibration sets
    spread = {}
    for ncal in ((20, 50) if QUICK else (20, 50, 200)):
        vals = {k: [] for k in ("PCP", "MCP", "DEC", "DECs", "C3")}
        for r_ in range(10 if QUICK else 60):
            rp = run_rep(np.random.default_rng(100 + r_ + 1000 * ncal), ncal, 40, lambda r: 1.0)
            nbb = np.digitize(rp["n"], BINS) - 1
            for k in vals:
                big = nbb >= 3
                if big.any():
                    vals[k].append(float(rp["cov"][k][big].mean()))
        spread[str(ncal)] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), p10=float(np.quantile(v, 0.1))) for k, v in vals.items()}
    res["large_aggregate_coverage_over_reps"] = spread
    return res


def s2():
    out = {}
    for name, fn in (("lognormal", lambda r: float(np.exp(r.normal(-0.125, 0.5)))), ("two_point", lambda r: 3.0 if r.random() < 0.1 else 0.7)):
        rep = run_rep(np.random.default_rng(2 if name == "lognormal" else 3), 60 if QUICK else 300, 60 if QUICK else 300, fn)
        out[name] = dict(summary=summarize(rep), fitted_correlogram=list(map(float, rep["corr"])))
    return out


def s3():
    rng = np.random.default_rng(4); rep = run_rep(rng, 60 if QUICK else 200, 40 if QUICK else 120, lambda r: 1.0)
    P_, T_ = 10.0, 5.0; cost = {k: [] for k in ("IND", "PCP", "MCP", "DEC", "C3", "C3R", "ORACLE_COPULA")}; orc = []; pos = 0
    for e in rep["te_events"]:
        k_ = len(e["aggs"])
        if k_ == 0:
            continue
        rows = rep["te_rows"][pos:pos + k_]; Wo = np.array([r[3] for r in rows]); Ts = np.stack([r[7] for r in rows]); md = np.median(Ts, 1, keepdims=True)
        for k in ("IND", "PCP", "MCP", "DEC"):
            f = rep["fac"][k][pos:pos + k_][:, None]; x = solve(np.clip(md + f * (Ts - md), 0, None), P_, T_); cost[k].append(realized(x, Wo, P_, T_))
        Tc = np.stack([r[8] for r in rows]); mdc = np.median(Tc, 1, keepdims=True)
        cost["C3"].append(realized(solve(np.clip(mdc + rep["f_c3"] * (Tc - mdc), 0, None), P_, T_), Wo, P_, T_))
        cost["C3R"].append(realized(solve(Tc, P_, T_), Wo, P_, T_))
        Zc = e["Lc"] @ rng.standard_normal((len(e["y"]), M)); Xo = np.take_along_axis(np.sort(e["draws"], 1), np.argsort(np.argsort(Zc, 1), 1), 1)
        To = np.stack([Xo[a].sum(0) for a in e["aggs"]]); cost["ORACLE_COPULA"].append(realized(solve(To, P_, T_), Wo, P_, T_))
        orc.append(C_STAGE * Wo.sum()); pos += k_
    o = np.array(orc)
    return {k: dict(pooled_regret=float((np.array(v) - o).sum() / o.sum()), mean_relative_regret=float(((np.array(v) - o) / o).mean())) for k, v in cost.items()}


if __name__ == "__main__":
    res = dict(s1=s1(), s2=s2(), s3=s3(), quick=QUICK)
    if not QUICK:
        OUTS.write_text(json.dumps(res, indent=1))
    print(json.dumps({"s1": {k: res["s1"][k] for k in ("fitted_correlogram", "aggregates", "summary", "large_aggregate_coverage_over_reps")}, "s2": res["s2"], "s3": res["s3"]}, indent=None)[:6000])
