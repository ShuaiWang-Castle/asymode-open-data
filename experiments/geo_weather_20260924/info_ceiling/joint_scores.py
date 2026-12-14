"""J9 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): do multivariate proper scores agree with the regional-total CRPS? J4's arms
and scenarios exactly (same split, fits and random numbers: joint_holdout.generate), scored on each region's vector of county
outcomes (remaining fraction of the county's peak outage) instead of on the regional total.
  VS   variogram score of order 1/2 (Scheuerer and Hamill 2015), uniform weights over the region's county pairs, per lag;
       divided by the number of pairs (a constant per region, so the score stays proper)
  ES   energy score (Gneiting and Raftery 2007) of the region's county vector, per lag; divided by sqrt(counties)
  VSx  variogram score over all (county, lag) pairs of the region (rows with all four lags observed): adds the pairs of lags
       within a county, so it also scores the per-county lag law (J7, J8)
  ESx  energy score of the region's (county x lag) vector
Per-storm sums, storm-cluster bootstrap of 1 - score_a / score_b as J4. Test years were read before (J4-J8, D1'): the arms and
scenarios are J4's, so this is a check of the metric, not of a new model.
  python joint_scores.py smoke   smoke-mode predictions, few steps: shapes and checks only, no readings
  python joint_scores.py         -> results/v1/info_ceiling/joint_scores.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_field import boot_gain, fit, pairs, regions, STEPS  # noqa: E402
from joint_gap import EVAL, SEED  # noqa: E402
from joint_holdout import ARMS, TEST, generate, rows_h, strata_h  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template  # noqa: E402
from restoration_curves import RES  # noqa: E402

SEEDS = (0, 1)
OUTJ9 = RES / "joint_scores.json"
COMP = (("STR", "IND"), ("STR", "SEP"), ("STR", "PERM"), ("STR", "COP"), ("SEP", "IND"), ("COP", "IND"), ("PERM", "IND"))
P_VS = 0.5


def vs(X, y):
    """Variogram score of order P_VS, uniform weights, mean over pairs. X [n, M] draws, y [n] outcome."""
    n = len(y); iu = np.triu_indices(n, 1)
    ey = np.abs(y[iu[0]] - y[iu[1]]) ** P_VS; ex = (np.abs(X[iu[0]] - X[iu[1]]) ** P_VS).mean(1)
    return float(((ey - ex) ** 2).mean())


def es(X, y):
    """Energy score over draws (columns of X), divided by sqrt(dimension)."""
    d1 = np.sqrt(((X - y[:, None]) ** 2).sum(0)).mean()
    G = X.T @ X; sq = np.diag(G); D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0))
    return float((d1 - 0.5 * D.mean()) / np.sqrt(len(y)))


def score_set(members, r_storm, Xf, yv, rng_seed):
    bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm); out = {"regions": len(members), "storms": len(bs)}
    sc = {m: {} for m in ("VS", "ES")}
    for a in ARMS:
        X = Xf(a)
        sc["VS"][a] = np.bincount(bi, np.array([vs(X[mm], yv[mm]) for mm in members]), minlength=len(bs))
        sc["ES"][a] = np.bincount(bi, np.array([es(X[mm], yv[mm]) for mm in members]), minlength=len(bs))
    for m in ("VS", "ES"):
        out[m] = {"mean": {a: float(sc[m][a].sum() / len(members)) for a in ARMS},
                  "gains": {f"{x}_vs_{y_}": boot_gain(sc[m][x], sc[m][y_], np.random.default_rng(rng_seed + (0 if m == "VS" else 1)))
                            for x, y_ in COMP}}
    return out


def one_lag(R, E, pos, te, L, rng_seed):
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j]
    v = te[np.isfinite(obs[te])]; pv = pos[v]
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(rng_seed))
    Xf = lambda a: np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5)  # noqa: E731
    return dict(L=L, **score_set(members, r_storm, Xf, obs[v], rng_seed))


def joint_lags(R, E, pos, te, rng_seed):
    """(county x lag) vectors: rows with all four lags observed; a region's vector stacks its counties' four lags."""
    J = [R["lags"].index(L) for L in EVAL]; obs = R["Y"][:, J]
    v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; nl = len(EVAL)
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(rng_seed))
    mem4 = [np.concatenate([mm * nl + k for k in range(nl)]) for mm in members]
    y4 = obs[v].reshape(-1)

    def Xf(a):
        X = np.clip(R["pred"][v][:, J][:, None, :] + E[a][pv].astype(np.float64), 0, 1.5)   # [rows, M, lags]
        return X.transpose(0, 2, 1).reshape(len(v) * nl, -1)
    return score_set(mem4, r_storm, Xf, y4, rng_seed)


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J9)", "train_years": "2018-2022", "test_years": "2023-2025",
           "status": "metric check on J4's arms and scenarios (test years read before)"}
    for origin in (0, 12):
        R = rows_h(origin, smoke); elig, st, pools, zs, zl = strata_h(R); tr = (R["fold"] < TEST) & elig
        pi, pj, dd = pairs(R, tr); steps = 30 if smoke else STEPS["COP"]; tsteps = 30 if smoke else T_STEPS
        cop, _ = fit("COP", zs, pi, pj, dd, None, dict(a=0.2, ell=100.0), steps)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        params = {"COP": cop, "SEP": fit_template("SEP", zl, pi, pj, dd, tsteps), "STR": fit_template("STR", zl, pi, pj, dd, tsteps)}
        res_o = {"fits": params, "seeds": {}}
        for sd in SEEDS:
            E, te, pos = generate(R, st, pools, params, sd)
            if smoke:
                r = one_lag(R, E, pos, te, 48, SEED); x = joint_lags(R, E, pos, te, SEED + 9)
                fin = all(np.isfinite(r[m]["mean"][a]) and np.isfinite(x[m]["mean"][a]) for m in ("VS", "ES") for a in ARMS)
                print(f"origin {origin} smoke seed {sd}: scores finite {fin} | keys {sorted(r)} {sorted(x)} | gains {len(r['VS']['gains'])}", flush=True)
                break
            lags = {f"L{L}": one_lag(R, E, pos, te, L, SEED + 100 * origin + L) for L in EVAL}
            res_o["seeds"][str(sd)] = dict(lags=lags, joint=joint_lags(R, E, pos, te, SEED + 100 * origin + 9))
            print(f"origin {origin} seed {sd}: L48 VS " + json.dumps({k_: [round(100 * x, 2) for x in v] for k_, v in lags["L48"]["VS"]["gains"].items()
                                                                     if k_ in ("STR_vs_IND", "STR_vs_PERM", "STR_vs_SEP")}), flush=True)
            del E
        if not smoke:
            out[f"origin_{origin}"] = res_o
        del R
    if smoke:
        return
    G_ = lambda o, sd, k: out[f"origin_{o}"]["seeds"][str(sd)]["lags"]["L48"]["VS"]["gains"][k]  # noqa: E731
    out["decision"] = {f"J9{c}_{k}": bool(all(G_(o, sd, k)[1] > 0 for o in (0, 12) for sd in SEEDS))
                       for c, k in (("a", "STR_vs_IND"), ("b", "STR_vs_PERM"), ("c", "STR_vs_SEP"))}
    OUTJ9.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ9, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
