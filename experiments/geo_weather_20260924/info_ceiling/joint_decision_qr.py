"""D1' (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): second decision design. D1's pre-positioning problem with conditionally calibrated
marginals: per-lag LightGBM quantile models (joint_qr_gbm.py, out-of-fold), and every arm a Gaussian copula over the same marginals
(each county's MDRAW stratified quantile draws per lag, reordered lag by lag by the arm's latent ranks):
  IND   STR's per-county latent (same lag structure as STR), no dependence across counties
  SEP   static template (J3), refit on the quantile-PIT normal scores
  STR   structural template (J3; Proposition 16), refit on the quantile-PIT normal scores
  PERM  STR with the counties' locations permuted within each storm (information-scrambled NULL)
Templates are refit per fold on the training folds' normal scores. Workloads, LP, regret and bootstrap as D1. Two scenario seeds
(seed 1: primary setting only).
  python joint_decision_qr.py smoke   smoke quantiles, 300 storms, few steps: shapes and checks only, no readings
  python joint_decision_qr.py         -> results/v1/info_ceiling/joint_decision_qr.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_decision import C_STAGE, GRID, PRIMARY, TPTS, WTS, boot_gain, realized, solve  # noqa: E402
from joint_field import pairs, rows  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED  # noqa: E402
from joint_qr_gbm import JLAGS, OUTQ, TAUS  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np, implied  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "SEP", "STR", "PERM")
PLANS = ARMS + ("EV",)
SEEDS = (0, 1)
OUTDQ = RES / "joint_decision_qr.json"
TAU_EXT = np.r_[0.0, TAUS, 1.0]


def quantile_table(origin, smoke, n_expected, fold):
    """Sorted (rearranged) quantiles clipped to [0, 1.5], extended linearly to tau = 0 and 1: [rows, lags, len(TAU_EXT)]."""
    z = np.load(OUTQ(origin, smoke)); assert tuple(z["jlags"]) == tuple(JLAGS) == tuple(EVAL) and tuple(z["taus"]) == tuple(TAUS)
    q = np.sort(z["q"], axis=2); assert q.shape[0] == n_expected and np.array_equal(z["fold"], fold), "rows or folds differ from J3"
    lo = q[:, :, 0] - (q[:, :, 1] - q[:, :, 0]) * TAUS[0] / (TAUS[1] - TAUS[0])
    hi = q[:, :, -1] + (q[:, :, -1] - q[:, :, -2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
    return np.clip(np.concatenate([lo[:, :, None], q, hi[:, :, None]], axis=2), 0, 1.5)


def qeval(qe, u):
    """Piecewise-linear quantile function at common levels u (vector): qe [rows, len(TAU_EXT)] -> [rows, len(u)]."""
    i = np.clip(np.searchsorted(TAU_EXT, u, side="right") - 1, 0, len(TAU_EXT) - 2); w = (u - TAU_EXT[i]) / (TAU_EXT[i + 1] - TAU_EXT[i])
    return qe[:, i] * (1 - w) + qe[:, i + 1] * w


def pit_scores(Q, Y, rng, chunk=8000, nf=1000):
    """Randomized PIT of the observed fraction under each row's quantile function (point masses handled), as normal scores."""
    uf = (np.arange(nf) + 0.5) / nf; z = np.full(Y.shape, np.nan); pit = np.full(Y.shape, np.nan)
    for k in range(Y.shape[1]):
        for a in range(0, len(Y), chunk):
            b = min(a + chunk, len(Y)); y = Y[a:b, k]; ok = np.isfinite(y)
            qf = qeval(Q[a:b, k], uf); lo, le = (qf < y[:, None]).mean(1), (qf <= y[:, None]).mean(1)
            p = lo + rng.random(b - a) * (le - lo); p = np.clip(p, 0.5 / nf, 1 - 0.5 / nf)
            pit[a:b, k] = np.where(ok, p, np.nan); z[a:b, k] = np.where(ok, ndtri(p), np.nan)
    return pit, z


def generate(R, Dq, params, seed, stock):
    """County workloads [rows, MDRAW] per arm: stratified quantile draws reordered by each arm's latent ranks."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; n, nl = len(g), len(EVAL); base = SEED + seed
    W = {a: np.empty((n, MDRAW)) for a in ARMS}; wl = np.array(WTS[1:])
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); assert (fl[m] == f).all(); srt = Dq[m]
        rs = np.random.default_rng([base, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        perm = np.random.default_rng([base, int(s) % (2 ** 31), 5]).permutation(len(m))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1); dp = d[np.ix_(perm, perm)]
        ps, pp = params[f]["STR"], params[f]["SEP"]; Lg = np.linalg.cholesky(gmat_np(ps["theta"]) + 1e-12 * np.eye(nl))
        for a in ARMS:
            if a == "IND":
                S = np.sqrt(ps["ss"] + ps["sc"]) * np.einsum("jmk,lk->jml", Xi, Lg)
            elif a == "SEP":
                Lsp = np.linalg.cholesky(pp["ss"] * np.exp(-d / pp["ell"]) + (pp["sc"] + 1e-9) * np.eye(len(m)))
                S = np.repeat((Lsp @ Xi[:, :, 0])[:, :, None], nl, axis=2)
            else:
                dd = d if a == "STR" else dp
                Lsp = np.linalg.cholesky(ps["ss"] * np.exp(-dd / ps["ell"]) + (ps["sc"] + 1e-9) * np.eye(len(m)))
                S = np.einsum("ij,jmk,lk->iml", Lsp, Xi, Lg)
            U = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
            W[a][m] = stock[m, None] * (WTS[0] + (U * wl[None, None, :]).sum(2))
    return W


def p17_prediction(W, reg, storms, p):
    """Proposition 17 (Gaussian newsvendor per region, t = p): the regret reduction of the STR plan over the IND plan that the
    scenarios themselves imply, from each region's mean, STR sd and design effect DE = Var_STR / Var_IND of the regional total;
    per-storm relative regret summed over storms as in the realized readings. Uses no observation."""
    z = norm.ppf(1 - C_STAGE / p); num, den, de = [], [], []
    for s in storms:
        rj = ri = mu = 0.0
        for m in reg[s]:
            ts, ti = W["STR"][m].sum(0), W["IND"][m].sum(0); sd, D = ts.std(), ts.var() / max(ti.var(), 1e-12); zi = z / np.sqrt(D)
            rj += p * sd * norm.pdf(z); ri += sd * (C_STAGE * zi + p * (norm.pdf(zi) - zi * (1 - norm.cdf(zi)))); mu += C_STAGE * ts.mean(); de.append(D)
        num.append(rj / mu); den.append(ri / mu)
    return dict(predicted_gain=float(1 - np.sum(num) / np.sum(den)), design_effect_quantiles=np.quantile(de, [.1, .25, .5, .75, .9]).round(3).tolist())


def one_origin(origin, smoke):
    R = rows(origin, False); n0 = len(R["g"]); fl0 = R["fold"]
    Q = quantile_table(origin, smoke, n0, fl0) if not smoke else None
    if smoke:
        z = np.load(OUTQ(origin, True)); keep = np.isin(R["g"], np.unique(rows(0, False)["g"])[:300])   # data()'s smoke storms
        R = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
        assert len(z["q"]) == len(R["g"]), "smoke quantiles do not match the first 300 storms"
        R["fold"] = z["fold"]; q = np.sort(z["q"], axis=2)
        lo = q[:, :, 0] - (q[:, :, 1] - q[:, :, 0]) * TAUS[0] / (TAUS[1] - TAUS[0]); hi = q[:, :, -1] + (q[:, :, -1] - q[:, :, -2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
        Q = np.clip(np.concatenate([lo[:, :, None], q, hi[:, :, None]], axis=2), 0, 1.5)
    jev = [R["lags"].index(L) for L in EVAL]; Yj = R["Y"][:, jev]; stock = R["stock"]; fl = R["fold"]
    elig = np.isfinite(Yj).all(1)
    pit, zl = pit_scores(Q, Yj, np.random.default_rng(SEED + 11))
    uq = (np.arange(MDRAW) + 0.5) / MDRAW
    Dq = np.stack([qeval(Q[:, k], uq) for k in range(len(EVAL))], axis=2).astype(np.float32)   # [rows, MDRAW, lags], sorted along draws
    params = {}; tsteps = 30 if smoke else T_STEPS
    for f in np.unique(fl):
        zf = zl.copy(); zf[fl == f] = np.nan; zf[~elig] = np.nan
        pi, pj, dd = pairs(R, (fl != f) & elig)
        if len(pi) > PAIR_CAP:
            k = np.sort(np.random.default_rng([SEED, int(f)]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[k], pj[k], dd[k]
        assert np.isfinite(zf[pi]).all() and np.isfinite(zf[pj]).all()
        params[int(f)] = {"SEP": fit_template("SEP", zf, pi, pj, dd, tsteps), "STR": fit_template("STR", zf, pi, pj, dd, tsteps), "pairs_template": int(len(pi))}
        msg = " | ".join(f"{a} " + json.dumps({k_: round(v, 3) for k_, v in params[int(f)][a].items() if k_ != "nll"}) for a in ("SEP", "STR"))
        print(f"origin {origin} fold {f}: " + ("fits finite " + str(all(np.isfinite([v for k_, v in params[int(f)][a].items() if k_ != 'nll']).all()
                                                                       for a in ("SEP", "STR"))) if smoke else msg), flush=True)
    # observed workloads and regions (as D1)
    obs = Yj * stock[:, None]; W_obs = WTS[0] * stock + (np.nan_to_num(obs) * np.array(WTS[1:])).sum(1); g = R["g"]
    vi = np.flatnonzero(elig); key = pd.MultiIndex.from_arrays([g[vi], R["cx"][vi], R["cy"][vi]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept = np.flatnonzero(size >= NMIN); reg = {}
    for r in kept:
        reg.setdefault(uniq[r][0], []).append(vi[rid == r])
    storms = sorted(reg); nreg = np.array([len(reg[s]) for s in storms])
    print(f"origin {origin}: valid rows {int(elig.sum())} | regions {len(kept)} | storms with regions {len(reg)} | with >= 2 regions {int((nreg >= 2).sum())}", flush=True)
    out = dict(fits={str(f): params[f] for f in params}, implied={a: implied(params[0][a], a) for a in ("SEP", "STR")},
               storms=len(storms), storms_multi_region=int((nreg >= 2).sum()), seeds={})
    if not smoke:                                                                    # marginal calibration (descriptive)
        tq = list(TAUS); i05, i50, i90, i95 = (tq.index(t) + 1 for t in (0.05, 0.5, 0.9, 0.95))
        out["marginal_calibration"] = {f"L{L}": dict(below_q90=float((Yj[elig, k] <= Q[elig, k, i90]).mean()),
                                                     inside_q05_q95=float(((Yj[elig, k] >= Q[elig, k, i05]) & (Yj[elig, k] <= Q[elig, k, i95])).mean()),
                                                     below_median=float((Yj[elig, k] <= Q[elig, k, i50]).mean()),
                                                     pit_deciles=np.histogram(pit[elig, k], bins=10, range=(0, 1))[0].tolist())
                                       for k, L in enumerate(EVAL)}
    for sd in SEEDS:
        W = generate(R, Dq, params, sd, stock); grid = GRID if sd == 0 else [PRIMARY]
        med = np.median(W["IND"], 1)
        rr = {pt: {pl: np.zeros(len(storms)) for pl in PLANS} for pt in grid}
        for k, s in enumerate(storms):
            mem = reg[s]; Wo = np.array([W_obs[m].sum() for m in mem]); oracle = C_STAGE * Wo.sum()
            Wr = {a: np.array([W[a][m].sum(0) for m in mem]) for a in ARMS}; xev = np.array([med[m].sum() for m in mem])
            for (p, t) in grid:
                for pl in PLANS:
                    x = xev if pl == "EV" else solve(Wr[pl], p, t)
                    rr[(p, t)][pl][k] = (realized(x, Wo, p, t) - oracle) / oracle
            if smoke and k >= 20:
                break
        if smoke:
            kk = min(len(storms), 21)
            print(f"  smoke seed {sd}: LPs solved, regrets finite", all(np.isfinite(v_[:kk]).all() for d_ in rr.values() for v_ in d_.values()),
                  "| nonnegative", all((v_[:kk] >= -1e-9).all() for d_ in rr.values() for v_ in d_.values()),
                  "| county workload means equal across arms (max rel diff)",
                  round(float(np.max(np.abs(W["STR"].mean(1) - W["IND"].mean(1)) / np.maximum(W["IND"].mean(1), 1))), 6),
                  "| P17 prediction finite", bool(np.isfinite(p17_prediction(W, reg, storms[:kk], 10.0)["predicted_gain"])), flush=True)
            continue
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + 1000 * origin + int(10 * p + t)
            e = dict(mean_relative_regret={pl: float(d_[pl].mean()) for pl in PLANS},
                     STR_vs_IND=boot_gain(d_["STR"], d_["IND"], bseed), STR_vs_PERM=boot_gain(d_["STR"], d_["PERM"], bseed),
                     STR_vs_SEP=boot_gain(d_["STR"], d_["SEP"], bseed), PERM_vs_IND=boot_gain(d_["PERM"], d_["IND"], bseed),
                     VSS={pl: boot_gain(d_[pl], d_["EV"], bseed) for pl in ARMS})
            m2 = nreg >= 2
            if m2.sum() >= 20:
                e["multi_region"] = dict(STR_vs_IND=boot_gain(d_["STR"][m2], d_["IND"][m2], bseed), STR_vs_PERM=boot_gain(d_["STR"][m2], d_["PERM"][m2], bseed))
            res[f"p{p:g}_t{t:g}"] = e
        if sd == 0:                                                                  # P17 prediction vs realized at t = p (descriptive)
            out["p17_vs_realized"] = {f"p{p:g}_t{p:g}": dict(**p17_prediction(W, reg, storms, p), realized=res[f"p{p:g}_t{p:g}"]["STR_vs_IND"])
                                      for p in (4.0, 10.0)}
        if sd == 0:                                                                  # workload coverage (descriptive, as the D1 diagnostic)
            cov = {}
            for a in ARMS:
                q90c = np.quantile(W[a][vi], 0.9, axis=1); cr = []
                for s in storms:
                    for m in reg[s]:
                        cr.append(W_obs[m].sum() <= np.quantile(W[a][m].sum(0), 0.9))
                cov[a] = dict(county_q90=float((W_obs[vi] <= q90c).mean()), region_q90=float(np.mean(cr)))
            out["workload_coverage"] = cov
        out["seeds"][str(sd)] = res
        prim = res[f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]
        print(f"  seed {sd} primary: " + json.dumps({k_: [round(100 * x, 2) for x in prim[k_]] for k_ in ("STR_vs_IND", "STR_vs_PERM", "STR_vs_SEP")}), flush=True)
        del W
    return None if smoke else out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (D1')", "primary": f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}", "arms": ARMS}
    for origin in (0, 12):
        r = one_origin(origin, smoke)
        if r is not None:
            out[f"origin_{origin}"] = r
    if smoke:
        return
    P_ = out["primary"]
    G = lambda o, sd, k: out[f"origin_{o}"]["seeds"][str(sd)][P_][k]  # noqa: E731
    main_ = all(G(o, sd, "STR_vs_IND")[1] > 0 for o in (0, 12) for sd in SEEDS)
    null_ = all(G(o, sd, "STR_vs_PERM")[1] > 0 for o in (0, 12) for sd in SEEDS)
    out["decision"] = {"D1q_joint_reduces_regret_vs_independent": bool(main_), "D1q_beats_permuted_locations": bool(null_),
                       "established": bool(main_ and null_)}
    OUTDQ.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTDQ, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
