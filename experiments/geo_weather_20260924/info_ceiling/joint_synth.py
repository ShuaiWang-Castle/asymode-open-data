"""M4 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): a synthetic shared-crew environment with a known joint law.
Each storm hits n ~ U{5..20} counties placed uniformly in a 250 km square. A county's restoration hazard per customer out is
r_i exp(eta_i(t)), r_i = 0.05 exp(0.3 x_i) per hour (x_i a known covariate), and eta_i(t) = sum_k B_ik U_k(t) with U_k independent
unit Ornstein-Uhlenbeck processes (time scale TAU = 1 h, grid 0.25 h). Customers out follow sequential binomial thinning from N0_i
(lognormal, median 2000), and the observed fraction carries a multiplicative reporting noise (sd 0.4 in logs) at every lag.
  exact   shared spatial field (exponential kernel, ell = 100 km, loading SIG_S) + county factor (SIG_C): the template's own law
  depots  one storm-wide factor + one factor per depot (1-3 depots per storm, each county served by its nearest depot) + county
          factor; same shared variance as exact, but block-shaped in space (the template's kernel is misspecified)
  endo    exact + endogenous sharing (Corollary 16.1): a storm-constant spatial shock (a shared random slope of the clock) with
          loading sqrt(SE g_i), g_i = b_i / (b_i + BH), b_i the county's observed regional burden (lognormal like the real one): dependence
          that grows with the burden, which STR cannot express and J6's template (STRB) and a learned copula can
The host is exact: every county's marginal is simulated (MDRAW independent draws of its own process). IND uses those draws
independently; STR, STRB, NFC and NSC reorder them lag by lag by their latent ranks (as on the real data); ORACLE draws whole storms
jointly from the true law. STR and STRB are fitted by the pairwise composite likelihoods of joint_struct and joint_endog (J6), NFC by
joint_nfc's procedure (generic start, K = 4, weight decay {0, 1e-3}, early stopping on 20% of the training storms); NSC (J13's
theory-structured neural copula, with the damage flow although these environments have none) by the same procedure from the
STR fit. NFC and NSC see the covariate, log outage size, location, storm size and log burden.
Readings (test: 1000 fresh storms per environment; region = the storm):
  (a) consistency (exact): STR estimates at 100 / 300 / 1000 / 3000 training storms (3 replicates) against the pseudo-true values
      from 20,000 storms;
  (b) Proposition B: IND's 90% coverage of the storm total by size bin and lag against 2 Phi(z_0.95 / sqrt(DE)) - 1, DE = the
      storm's variance ratio of the total, ORACLE over IND;
  (c) efficiency: regional rCRPS regret ratio (arm - ORACLE) / (IND - ORACLE) of STR, STRB, NFC and NSC against the number of training
      storms;
  (d) misspecification (depots) and endogenous sharing (endo): the same ratios.
  python joint_synth.py smoke    tiny sizes: shapes and checks only, no readings
  python joint_synth.py          -> results/v1/info_ceiling/joint_synth.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_nfc as jn  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTS = RES / "joint_synth.json"
DT, TAU, RBAR, BETA, SW, BOX = 0.25, 1.0, 0.05, 0.3, 0.4, 250.0
SIG_S, SIG_C, ELL, SE, BH = 0.57, 0.63, 100.0, 0.07, 0.036
SIG_SE = 0.45   # endo's exogenous shared loading: with the endogenous term present the exogenous share is smaller (as J6 vs J4)
BMED, BSD_S, BSD_C = 0.001, 2.3, 0.5   # burden: lognormal, storm and county parts (real peak-origin b150: median 0.001, q90 0.022)
NSTEP = int(max(EVAL) / DT); LIX = [int(L / DT) - 1 for L in EVAL]; NL = len(EVAL)
ENVS, NTRAIN, NTEST, NPSEUDO, REPS = ("exact", "depots", "endo"), (100, 300, 1000, 3000), 1000, 20000, 3
NFC_GRID = [dict(init="generic", K=4, wd=wd, kernel=True) for wd in (0.0, 1e-3)]
NSC_GRID = [dict(damage=True, wd=wd) for wd in (0.0, 1e-3)]
POOL, SIG_GRID = 20000, np.union1d(np.linspace(0.3, 3.0, 55), [np.hypot(SIG_S, SIG_C), np.hypot(SIG_SE, SIG_C)])   # every county's sd is on the grid


def ou(shape, rng):
    """Independent unit-variance OU paths [*shape, NSTEP] on the DT grid (exact AR(1), stationary start)."""
    a = np.exp(-DT / TAU); b = np.sqrt(1 - a * a); e = rng.standard_normal(shape + (NSTEP,))
    x = np.empty(shape + (NSTEP,)); x[..., 0] = e[..., 0]
    for t in range(1, NSTEP):
        x[..., t] = a * x[..., t - 1] + b * e[..., t]
    return x


def integ(eta):
    """Integrated hazard multiplier int_0^L exp(eta) dt at the evaluation lags: [..., NL]."""
    return (np.cumsum(np.exp(eta), axis=-1) * DT)[..., LIX]


def observe(I, r, N0, rng):
    """Observed fractions [..., NL] from integrated multipliers I [..., n, NL]: sequential binomial thinning, reporting noise."""
    y = np.exp(-r[:, None] * I); out = np.empty_like(y); left = np.broadcast_to(N0, y.shape[:-1]).astype(np.int64)
    prev = np.ones(y.shape[:-1])
    for k in range(NL):
        p = np.clip(y[..., k] / prev, 0, 1); left = rng.binomial(left, p); prev = y[..., k]; out[..., k] = left / N0
    return np.clip(out * np.exp(SW * rng.standard_normal(out.shape) - SW ** 2 / 2), 0, 1.5)


def storm(env, rng):
    """One storm: layout, covariates, burden, dynamic loadings B (eta(t) = B U(t)) and static loadings C (+ C xi, xi ~ N(0, I))."""
    n = int(rng.integers(5, 21)); xy = rng.uniform(0, BOX, (n, 2)); x = rng.standard_normal(n)
    N0 = np.maximum(np.round(np.exp(np.log(2000.0) + rng.standard_normal(n))), 20.0)
    b = np.clip(np.exp(np.log(BMED) + BSD_S * rng.standard_normal() + BSD_C * rng.standard_normal(n)), 1e-5, 0.5)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1); Lk = np.linalg.cholesky(np.exp(-d / ELL) + 1e-9 * np.eye(n)); C = np.zeros((n, 0))
    if env in ("exact", "endo"):
        B = np.hstack([(SIG_SE if env == "endo" else SIG_S) * Lk, SIG_C * np.eye(n)])
        if env == "endo":
            C = np.sqrt(SE * b / (b + BH))[:, None] * Lk
    else:
        m = int(rng.integers(1, 4)); dep = rng.uniform(0, BOX, (m, 2)); di = np.linalg.norm(xy[:, None] - dep[None], axis=-1).argmin(1)
        B = np.hstack([np.full((n, 1), np.sqrt(1 / 3) * SIG_S), np.eye(m)[di] * np.sqrt(2 / 3) * SIG_S, SIG_C * np.eye(n)])
    return dict(n=n, xy=xy, x=x, N0=N0, b=b, r=RBAR * np.exp(BETA * x), B=B, C=C, sig=np.sqrt((B ** 2).sum(1)), sst=np.sqrt((C ** 2).sum(1)))


class Pool:
    """Integrated multipliers of POOL unit OU paths scaled by each sigma on SIG_GRID: the exact marginal of any county."""
    def __init__(self, rng):
        Z = ou((POOL,), rng); self.I = np.stack([integ(s * Z) for s in SIG_GRID]); self.xi = rng.standard_normal(POOL)   # [grid, POOL, NL]

    def draws(self, st, rng, M=MDRAW):
        gi = np.abs(SIG_GRID[None, :] - st["sig"][:, None]).argmin(1); rows = rng.integers(0, POOL, (st["n"], M))
        I = self.I[gi[:, None], rows] * np.exp(st["sst"][:, None] * self.xi[rows])[:, :, None]   # [n, M, NL]; static shock factorizes
        return np.moveaxis(observe(np.moveaxis(I, 1, 0), st["r"], st["N0"], rng), 0, 1)       # [n, M, NL]


def truth(st, rng, M=None):
    """Observed fractions [n, NL] (M None) or M joint draws [n, M, NL] from the true law."""
    k, kc = st["B"].shape[1], st["C"].shape[1]
    if M is None:
        return observe(integ(st["B"] @ ou((k,), rng) + (st["C"] @ rng.standard_normal(kc))[:, None]), st["r"], st["N0"], rng)
    eta = np.einsum("nk,mkt->mnt", st["B"], ou((M, k), rng)) + np.einsum("nk,mk->mn", st["C"], rng.standard_normal((M, kc)))[:, :, None]
    return np.moveaxis(observe(integ(eta), st["r"], st["N0"], rng), 0, 1)


def make(env, nst, seed, pool, keep=False):
    """Storms with truth, PIT normal scores within each county's marginal draws (kept for test sets), stacked as rows."""
    rng = np.random.default_rng([SEED, 4400, ENVS.index(env), seed]); S = [storm(env, rng) for _ in range(nst)]
    g = np.concatenate([np.full(s["n"], k) for k, s in enumerate(S)]); Y, Z, DD = [], [], []
    for s in S:
        y = truth(s, rng); D = pool.draws(s, rng); lo, eq = (D < y[:, None, :]).sum(1), (D == y[:, None, :]).sum(1)
        Y.append(y); Z.append(ndtri((lo + rng.random(lo.shape) * (eq + 1)) / (MDRAW + 1)))
        if keep:
            DD.append(D)
    Y, z, D = np.concatenate(Y), np.concatenate(Z), (np.concatenate(DD) if keep else None)
    xy = np.concatenate([s["xy"] for s in S]); N0 = np.concatenate([s["N0"] for s in S]); b = np.concatenate([s["b"] for s in S])
    X = np.column_stack([np.concatenate([s["x"] for s in S]), (np.log(N0) - np.log(2000.0)), xy / BOX - 0.5,
                         np.concatenate([np.full(s["n"], (s["n"] - 12.5) / 4.6) for s in S]), np.log(b / BMED) / BSD_S]).astype(np.float32)
    return dict(S=S, g=g, Y=Y, D=D, z=z, xyz=np.column_stack([xy, np.zeros(len(g))]), N0=N0, b=b, X=X, lags=list(EVAL))


def pairs_s(R, rows):
    g, xyz = R["g"], R["xyz"]; PI, PJ, DD = [], [], []
    for s in np.unique(g[rows]):
        m = rows[g[rows] == s]; i, j = np.triu_indices(len(m), 1); d = np.linalg.norm(xyz[m[i]] - xyz[m[j]], axis=1); k = d <= 300.0
        PI.append(m[i[k]]); PJ.append(m[j[k]]); DD.append(d[k])
    pi, pj, dd = np.concatenate(PI), np.concatenate(PJ), np.concatenate(DD)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    return pi, pj, dd


def fit_str(R, rows, steps):
    pi, pj, dd = pairs_s(R, rows); z = np.full_like(R["z"], np.nan); z[rows] = R["z"][rows]
    return fit_template("STR", z, pi, pj, dd, steps)


def fit_strb(R, rows, steps):
    from joint_endog import fit_endog
    pi, pj, dd = pairs_s(R, rows); z = np.full_like(R["z"], np.nan); z[rows] = R["z"][rows]
    return fit_endog(z, R["b"], pi, pj, dd, steps)


def fit_nfc(R, p_str, smoke, arm="NFC"):
    import torch
    import joint_nsc as js
    torch.set_num_threads(2)
    grid = NFC_GRID if arm == "NFC" else NSC_GRID
    build = (lambda cfg, c: jn.make_model(X.shape[1], cfg, jn.start(cfg, p_str, c))) if arm == "NFC" else (lambda cfg, c: js.make_nsc(X.shape[1], cfg, p_str))
    nst = len(R["S"]); va_st = np.random.default_rng([SEED, 4401, nst]).permutation(nst)[: max(1, nst // 5)]
    va = np.isin(R["g"], va_st); X = torch.as_tensor(R["X"]); zt = torch.as_tensor(R["z"], dtype=torch.float32)
    allr = np.arange(len(R["g"])); sets = {}
    for nm, rows in (("tr", allr[~va]), ("va", allr[va]), ("all", allr)):
        pi, pj, dd = pairs_s(R, rows); sets[nm] = (rows, pi, pj, dd.astype(np.float32))
    sel = []
    for c, cfg in enumerate(grid[:1] if smoke else grid):
        h = jn.train(build(cfg, c), X, zt, *sets["tr"], cfg, 20 if smoke else jn.STEPS_MAX, val=sets["va"], seed=c)
        sel.append(dict(cfg=cfg, best_val=h["best_val"], best_step=h["best_step"]))
    b = min(range(len(sel)), key=lambda i: sel[i]["best_val"]); cfg = sel[b]["cfg"]
    mdl = build(cfg, b)
    jn.train(mdl, X, zt, *sets["all"], cfg, 5 if smoke else sel[b]["best_step"], val=None, seed=100 + b)
    return mdl, sel


def str_latent(p, st, rng):
    n = st["n"]; d = np.linalg.norm(st["xy"][:, None] - st["xy"][None], axis=-1)
    Lsp = np.linalg.cholesky(p["ss"] * np.exp(-d / p["ell"]) + (p["sc"] + 1e-9) * np.eye(n))
    return np.einsum("ij,jmk,lk->iml", Lsp, rng.standard_normal((n, MDRAW, NL)), np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(NL))) \
        + rng.standard_normal((n, MDRAW, NL))


def strb_latent(p, st, rng):
    """J6's template: STR plus the burden-saturating shared random slope (same construction as joint_endog.generate)."""
    n = st["n"]; K = np.exp(-np.linalg.norm(st["xy"][:, None] - st["xy"][None], axis=-1) / p["ell"]); hv = np.array(EVAL, float) / EVAL[-1]
    S = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(p["ss"] * K + (p["sc"] + 1e-9) * np.eye(n)), rng.standard_normal((n, MDRAW, NL)),
                  np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(NL)))
    gg = np.sqrt(st["b"] / (st["b"] + p["bh"])); Le = np.linalg.cholesky(p["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(n))
    return S + (Le @ rng.standard_normal((n, MDRAW)))[:, :, None] * hv[None, None, :] + rng.standard_normal((n, MDRAW, NL))


def ecc(D, lat):
    return np.take_along_axis(np.sort(D, axis=1), np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)


def evaluate(T, arms_fn, seed):
    """Per test storm and lag: total CRPS / customers, 90% coverage, IND and ORACLE variances of the total."""
    import torch
    rng = np.random.default_rng([SEED, 4402, seed]); out = {a: dict(rc=[], cov=[]) for a in arms_fn}; out["_"] = dict(n=[], de=[])
    for k, st in enumerate(T["S"]):
        m = np.flatnonzero(T["g"] == k); D, y, w = T["D"][m], T["Y"][m], T["N0"][m]
        Ytot = (w[:, None] * y).sum(0)
        for a, fn in arms_fn.items():
            Sa = fn(st, m, D, rng); TS = np.einsum("n,nmk->km", w, Sa)                         # [NL, M]
            out[a]["rc"].append(crps(TS, Ytot) / w.sum()); out[a]["cov"].append(cover(TS, Ytot)[0])
            if a == "IND":
                v_ind = TS.var(1)
            if a == "ORACLE":
                v_or = TS.var(1)
        out["_"]["n"].append(st["n"]); out["_"]["de"].append(v_or / np.maximum(v_ind, 1e-12))
    return {a: {kk: np.array(v) for kk, v in d.items()} for a, d in out.items()}


def summarize(ev):
    n, de = ev["_"]["n"], ev["_"]["de"]; bins = np.digitize(n, (8, 12, 16)); z = ndtri(0.95)
    res = {a: dict(rcrps=ev[a]["rc"].mean(0).tolist(), coverage90=ev[a]["cov"].mean(0).tolist()) for a in ev if a != "_"}
    pred = 2 * ndtr(z / np.sqrt(de)) - 1
    res["propB"] = {str(b): dict(storms=int((bins == b).sum()), IND_coverage=ev["IND"]["cov"][bins == b].mean(0).tolist(),
                                 predicted=pred[bins == b].mean(0).tolist(), DE=de[bins == b].mean(0).tolist()) for b in range(4)}
    base = ev["IND"]["rc"].mean(0) - ev["ORACLE"]["rc"].mean(0)
    res["regret_ratio"] = {a: ((ev[a]["rc"].mean(0) - ev["ORACLE"]["rc"].mean(0)) / base).tolist() for a in ev if a not in ("_", "IND", "ORACLE")}
    return res


def main(smoke=False):
    import torch
    torch.set_num_threads(2)
    pool = Pool(np.random.default_rng([SEED, 4403])); out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (M4)",
                                                             "params": dict(DT=DT, TAU=TAU, RBAR=RBAR, BETA=BETA, SW=SW, BOX=BOX, SIG_S=SIG_S, SIG_C=SIG_C, ELL=ELL, SE=SE, BH=BH, SIG_SE=SIG_SE, BMED=BMED, BSD_S=BSD_S, BSD_C=BSD_C)}
    ntr, nte, nps, reps, steps = ((30, 60), 40, 200, 1, 30) if smoke else (NTRAIN, NTEST, NPSEUDO, REPS, T_STEPS)
    for env in ENVS:
        T = make(env, nte, 999, pool, keep=True); res = dict(test_storms=nte, fits={}, runs={})
        P = make(env, nps, 998, pool); allp = np.arange(len(P["g"]))
        res["pseudo_true"] = dict(STR=fit_str(P, allp, steps), STRB=fit_strb(P, allp, steps)); del P
        for N in ntr:
            for rep in range(reps):
                Rn = make(env, N, rep * 10 + 1, pool); alln = np.arange(len(Rn["g"]))
                p, pb = fit_str(Rn, alln, steps), fit_strb(Rn, alln, steps); res["fits"][f"{N}_{rep}"] = dict(STR=p, STRB=pb)
                if rep > 0:
                    continue
                mdl, sel = fit_nfc(Rn, p, smoke); mds, sels = fit_nfc(Rn, p, smoke, "NSC"); Xt = torch.as_tensor(T["X"])
                arms = {"IND": lambda st, m, D, rng: D,
                        "ORACLE": lambda st, m, D, rng: truth(st, rng, MDRAW),
                        "STR": lambda st, m, D, rng, p=p: ecc(D, str_latent(p, st, rng)),
                        "STRB": lambda st, m, D, rng, pb=pb: ecc(D, strb_latent(pb, st, rng)),
                        "NFC": lambda st, m, D, rng, mdl=mdl: ecc(D, jn.latents(mdl, Xt, T, m, [SEED, 4404, int(m[0])])),
                        "NSC": lambda st, m, D, rng, mds=mds: ecc(D, jn.latents(mds, Xt, T, m, [SEED, 4404, int(m[0])]))}
                ev = evaluate(T, arms, N)
                if smoke:
                    keep = all(np.array_equal(np.sort(arms[a](T["S"][0], np.flatnonzero(T["g"] == 0), T["D"][T["g"] == 0], np.random.default_rng(1)), axis=1),
                                              np.sort(T["D"][T["g"] == 0], axis=1)) for a in ("STR", "STRB", "NFC", "NSC"))
                    print(f"  smoke {env} N {N}: pit finite {np.isfinite(Rn['z']).all()} | z mean/sd {Rn['z'].mean():.2f}/{Rn['z'].std():.2f}"
                          f" | STR/STRB/NFC/NSC keep IND's draws {keep} | fit keys {sorted(p)} | eval arms {sorted(k for k in ev if k != '_')}", flush=True)
                res["runs"][str(N)] = dict(summary=summarize(ev), nfc_selection=sel, nsc_selection=sels, nsc_globals=mds.globals_())
                print(f"  {env} N {N}: done", flush=True)
        out[env] = res
    if smoke:
        return
    OUTS.write_text(json.dumps(out, indent=1, default=float))
    print("->", OUTS, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
