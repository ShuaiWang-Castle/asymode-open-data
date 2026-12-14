"""J10 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): keep whole county trajectories and impose the shared clock across counties.
J7-J8: any lag-by-lag Gaussian coupling loses the within-county trajectory law (2.3-2.8% on the peak workload) and a free
within-county kernel flattens the cross-county profile. Here each county keeps its M whole residual trajectories (IND's
draws, so every lag's marginal and every trajectory are unchanged); only their order across the M scenario slots changes.
The order solves an assignment problem per county: trajectory a goes to slot b to minimise sum_b ||u_a - z_b||^2, where u_a
are the trajectory's per-lag rank normal scores among the county's M draws and z_b the per-lag rank normal scores of the
template's latent draw b (scipy linear_sum_assignment). Dependence across counties comes only from the latents.
Arms (J4's split, fits and random numbers):
  IND     independent whole trajectories (J4)
  STR     lag-by-lag reordering by the structural template (J4; reproduction check)
  STROT   whole trajectories assigned to STR's latents
  PERMOT  whole trajectories assigned to the latents of STR with locations permuted within the storm (J4's PERM latents)
Metrics: J7's regional rCRPS by lag and of the 48 h workload (with the 90% coverage gap), J9's variogram score per lag and
over (county x lag). Test years were read before (J4-J9): a development test.
  python joint_traj.py smoke   smoke-mode predictions, few steps: shapes and checks only, no readings
  python joint_traj.py         -> results/v1/info_ceiling/joint_traj.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
import joint_scores as jsc  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_holdout import TEST, rows_h, strata_h  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "STR", "STROT", "PERMOT")
SEEDS = (0, 1)
OUTJ10 = RES / "joint_traj.json"
COMP = (("STROT", "IND"), ("STROT", "STR"), ("STROT", "PERMOT"), ("STR", "IND"), ("PERMOT", "IND"))
# J7's and J9's scorers read their modules' ARMS and COMP at call time; J10 scores its own arms with the same code.
jf.ARMS, jf.COMP = ARMS, COMP
jsc.ARMS, jsc.COMP = ARMS, COMP
RANKZ = ndtri((np.arange(MDRAW) + 0.5) / MDRAW)


def rank_scores(X, rng):
    """Per-column rank normal scores of X [M, lags], ties broken at random."""
    out = np.empty_like(X, dtype=np.float64)
    for k in range(X.shape[1]):
        o = np.lexsort((rng.random(len(X)), X[:, k])); r = np.empty(len(X), np.int64); r[o] = np.arange(len(X)); out[:, k] = RANKZ[r]
    return out


def assign(traj, lat, rng):
    """Slot order of the trajectories: returns idx with scenario slot b = trajectory idx[b]; and the per-lag rank correlation
    between the assigned trajectories' scores and the latents' scores (matching fidelity)."""
    u, z = rank_scores(traj, rng), rank_scores(lat, rng)
    C = (u ** 2).sum(1)[:, None] + (z ** 2).sum(1)[None, :] - 2 * u @ z.T
    a, b = linear_sum_assignment(C); idx = np.empty(len(b), np.int64); idx[b] = a
    fid = np.array([np.corrcoef(u[idx, k], z[:, k])[0, 1] for k in range(u.shape[1])])
    return idx, fid


def generate(R, st, pools, params, seed):
    """J4's IND, STR and PERM latents exactly (same random numbers), plus STROT and PERMOT by assignment."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te)); nl = len(jev)
    E = {a: np.empty((len(te), MDRAW, nl), np.float32) for a in ARMS}; base = SEED + seed; fids = {"STROT": [], "PERMOT": []}
    p = params["STR"]; LgS = np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl))
    for s in np.unique(g[te]):
        m = np.flatnonzero(g == s); assert (fl[m] == TEST).all(); p_ = pos[m]
        xi = np.random.default_rng([base, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1)
        Uu = ndtr(xi); dr = np.empty((len(m), MDRAW), np.int64)
        for k, i in enumerate(m):
            pool = pools[st[i]]; dr[k] = pool[np.minimum((Uu[k] * len(pool)).astype(np.int64), len(pool) - 1)]
        assert (fl[dr] < TEST).all()
        E["IND"][p_] = rj[dr]; srt = np.sort(rj[dr], axis=1)
        rs = np.random.default_rng([base, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        perm = np.random.default_rng([base, int(s) % (2 ** 31), 5]).permutation(len(m)); dp = d[np.ix_(perm, perm)]
        lat = {}
        for a, dd in (("STR", d), ("PERM", dp)):
            Lsp = np.linalg.cholesky(p["ss"] * np.exp(-dd / p["ell"]) + (p["sc"] + 1e-9) * np.eye(len(m)))
            lat[a] = np.einsum("ij,jmk,lk->iml", Lsp, Xi, LgS) + Nu
        E["STR"][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat["STR"], axis=1), axis=1), axis=1)
        ra = np.random.default_rng([base, int(s) % (2 ** 31), 13])
        for a, la in (("STROT", lat["STR"]), ("PERMOT", lat["PERM"])):
            for k in range(len(m)):
                tr_ = rj[dr[k]]; idx, fid = assign(tr_, la[k], ra); E[a][p_[k]] = tr_[idx]; fids[a].append(fid)
    return E, te, pos, {a: np.mean(v, axis=0).round(3).tolist() for a, v in fids.items()}


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J10)", "train_years": "2018-2022", "test_years": "2023-2025",
           "status": "development test (test years read before)"}
    for origin in (0, 12):
        R = rows_h(origin, smoke); elig, st, pools, zs, zl = strata_h(R); tr = (R["fold"] < TEST) & elig
        pi, pj, dd = pairs(R, tr)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        params = {"STR": fit_template("STR", zl, pi, pj, dd, 30 if smoke else T_STEPS)}
        res_o = {"fits": params, "seeds": {}}
        for sd in SEEDS:
            E, te, pos, fid = generate(R, st, pools, params, sd)
            if smoke:
                same_traj = all(np.array_equal(np.sort(E[a].reshape(-1, len(EVAL)).view([("", E[a].dtype)] * len(EVAL)), axis=0),
                                               np.sort(E["IND"].reshape(-1, len(EVAL)).view([("", E["IND"].dtype)] * len(EVAL)), axis=0))
                                for a in ("STROT", "PERMOT"))
                marg = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ARMS[1:])
                r, w = jf.one_lag(R, E, pos, te, 48, SEED, extra=True), jf.one_work(R, E, pos, te, SEED + 7)
                v = jsc.one_lag(R, E, pos, te, 48, SEED)
                print(f"origin {origin} smoke seed {sd}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | marginals kept {marg}"
                      f" | OT arms keep IND's trajectories {same_traj} | fidelity keys {sorted(fid)} | keys {sorted(r)} {sorted(w)} {sorted(v)}", flush=True)
                break
            lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=(sd == 0)) for L in EVAL}
            work = jf.one_work(R, E, pos, te, SEED + 100 * origin + 7)
            vs = {f"L{L}": jsc.one_lag(R, E, pos, te, L, SEED + 100 * origin + L) for L in (24, 48)}
            vsx = jsc.joint_lags(R, E, pos, te, SEED + 100 * origin + 9)
            res_o["seeds"][str(sd)] = dict(lags=lags, workload=work, variogram=vs, joint=vsx, fidelity=fid)
            pick = ("STROT_vs_IND", "STROT_vs_STR", "STROT_vs_PERMOT")
            print(f"origin {origin} seed {sd}: fidelity {json.dumps(fid)} | L48 " + json.dumps({k_: [round(100 * x, 2) for x in lags['L48']['gains'][k_]] for k_ in pick})
                  + " | workload " + json.dumps({k_: [round(100 * x, 2) for x in work['gains'][k_]] for k_ in pick}), flush=True)
            del E
        if not smoke:
            out[f"origin_{origin}"] = res_o
        del R
    if smoke:
        return
    G_ = lambda o, sd, met, k: (out[f"origin_{o}"]["seeds"][str(sd)]["workload"] if met == "workload" else out[f"origin_{o}"]["seeds"][str(sd)]["lags"][met])["gains"][k]  # noqa: E731
    a_ = all(G_(o, sd, "workload", "STROT_vs_IND")[1] > 0 for o in (0, 12) for sd in SEEDS)
    b_ = all(G_(o, sd, "L48", "STROT_vs_IND")[1] > 0 for o in (0, 12) for sd in SEEDS)
    c_ = all(G_(o, sd, "workload", "STROT_vs_PERMOT")[1] > 0 for o in (0, 12) for sd in SEEDS)
    out["decision"] = {"J10a_workload_beats_whole_trajectories": bool(a_), "J10b_keeps_48h_gain": bool(b_),
                       "J10c_location_specific_on_workload": bool(c_), "all": bool(a_ and b_ and c_)}
    OUTJ10.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ10, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
