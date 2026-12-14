"""J5 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): host transfer of the structural template (E3a). Same rows, folds, strata, pools,
regions, metrics and bootstrap as J3, but the county marginals come from the AsymODE restoration host on sample I (EXPc: the
memoryless exponential restoration clock with a deep rate, HZK66 out-of-fold predictions at both origins) instead of LightGBM.
Arms: IND, COP, SEP, STR (as J3) and PERM (STR with the counties' locations permuted within each storm, as J4). One scenario seed.
  python joint_host.py smoke   first 300 storms, few steps: shapes and checks only, no readings
  python joint_host.py         -> results/v1/info_ceiling/joint_host.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from cohort_kernel import OUT as HZK_OUT  # noqa: E402
from joint_dyn import profile  # noqa: E402
from joint_field import STEPS, boot_gain, boot_ratio, fit, pairs, regions, rows, strata  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, base_draws, fit_template, gmat_np, implied, lag_scores  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "COP", "SEP", "STR", "PERM")
HOST = "EXPc"
OUTH5 = RES / "joint_host.json"


def host_rows(origin, smoke):
    R = rows(origin, smoke); gbm = R["pred"]
    z = np.load(HZK_OUT(origin, HOST)); pred = z["pred"]
    if smoke:
        sel = np.isin(rows(origin, False)["g"], np.unique(R["g"])); pred = pred[sel]
    assert pred.shape == R["Y"].shape
    jev = [R["lags"].index(L) for L in EVAL]; assert np.isfinite(pred[:, jev]).all()
    R["pred"] = np.clip(pred, 0, 1.5); R["pred_gbm"] = gbm
    return R


def draws(R, DR, params):
    """SEP / STR / PERM residual draws [rows, MDRAW, lags]: IND's draws reordered lag by lag by the template ranks (J3 / J4)."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]; nl = len(jev)
    E = {a: np.empty((len(g), MDRAW, nl), np.float32) for a in ("SEP", "STR", "PERM")}
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); srt = np.sort(rj[DR["IND"][m]], axis=1)
        rs = np.random.default_rng([SEED, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        perm = np.random.default_rng([SEED, int(s) % (2 ** 31), 5]).permutation(len(m))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1); dp = d[np.ix_(perm, perm)]
        for a, dd in (("SEP", d), ("STR", d), ("PERM", dp)):
            p = params[f]["SEP" if a == "SEP" else "STR"]
            Lsp = np.linalg.cholesky(p["ss"] * np.exp(-dd / p["ell"]) + (p["sc"] + 1e-9) * np.eye(len(m)))
            if a == "SEP":
                S = np.repeat((Lsp @ Xi[:, :, 0])[:, :, None], nl, axis=2)
            else:
                S = np.einsum("ij,jmk,lk->iml", Lsp, Xi, np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
            E[a][m] = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
    rjv = rj
    for a in ("IND", "COP"):
        E[a] = rjv[DR[a]].astype(np.float32)
    return E


def one_lag(R, E, L, rng_seed):
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = np.flatnonzero(np.isfinite(obs)); y = obs[v]; st0 = R["stock"][v]
    members, r_storm, pseudo, _ = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    res, rc, SS = {}, {}, {}
    T0 = np.array([st0[mm].sum() for mm in members]); TY = np.array([y[mm].sum() for mm in members])
    PSm = [p for p in pseudo if p is not None]; PY = np.array([y[p].sum() for p in PSm])
    for a in ARMS:
        S = np.clip(R["pred"][v, j][:, None] + E[a][v, :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]; SS[a] = S
        TS = np.array([S[mm].sum(0) for mm in members]); r90, _ = cover(TS, TY); rcr = crps(TS, TY) / np.maximum(T0, 1.0)
        p90, _ = cover(np.array([S[p].sum(0) for p in PSm]), PY)
        rc[a] = ps(rcr)
        res[a] = dict(coverage90_region=float(r90.mean()), coverage90_pseudo=float(p90.mean()), rcrps_region=float(rcr.mean()),
                      gap90_vs_pseudo=boot_ratio(ps(p90.astype(float), has_p), ps(np.ones(has_p.sum()), has_p),
                                                 ps(r90[has_p].astype(float), has_p), ps(np.ones(has_p.sum()), has_p), np.random.default_rng(rng_seed + 1)))
    gains = {f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], np.random.default_rng(rng_seed + 2))
             for x, y_ in (("STR", "IND"), ("STR", "SEP"), ("STR", "PERM"), ("STR", "COP"), ("SEP", "IND"), ("PERM", "IND"))}
    return dict(L=L, regions=len(members), storms=len(bs), arms=res, gains=gains, pair_correlation=profile(SS, y, members, np.random.default_rng(rng_seed + 3)))


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J5)", "host": HOST}
    for origin in (0, 12):
        R = host_rows(origin, smoke); slow, elig, sid, pools, zs = strata(R); zl = lag_scores(R, elig)
        jev = [R["lags"].index(L) for L in EVAL]; ok = elig
        mae = {nm: float(np.nanmean(np.abs(R["Y"][ok][:, jev] - P[ok][:, jev]))) for nm, P in (("host", R["pred"]), ("lightgbm", R["pred_gbm"]))}
        params = {}; steps = 30 if smoke else STEPS["COP"]; tsteps = 30 if smoke else T_STEPS
        for f in np.unique(R["fold"]):
            pi, pj, dd = pairs(R, (R["fold"] != f) & elig)
            cop, _ = fit("COP", zs[f], pi, pj, dd, None, dict(a=0.2, ell=100.0), steps)
            if len(pi) > PAIR_CAP:
                kk = np.sort(np.random.default_rng([SEED, int(f)]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
            assert np.isfinite(zl[f][pi]).all() and np.isfinite(zl[f][pj]).all()
            params[int(f)] = {"COP": cop, "SEP": fit_template("SEP", zl[f], pi, pj, dd, tsteps), "STR": fit_template("STR", zl[f], pi, pj, dd, tsteps)}
            if not smoke:
                print(f"origin {origin} fold {f}: STR " + json.dumps({k_: round(v, 3) for k_, v in params[int(f)]["STR"].items() if k_ != "nll"}), flush=True)
        DR = base_draws(R, sid, pools, params); E = draws(R, DR, params)
        if smoke:
            same = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("SEP", "STR", "PERM"))
            r = one_lag(R, E, 48, SEED)
            print(f"origin {origin}: rows {len(R['g'])} | finite {all(np.isfinite(E[a]).all() for a in ARMS)} | template arms keep IND's draws {same}"
                  f" | keys ok {sorted(r) == sorted(['L', 'regions', 'storms', 'arms', 'gains', 'pair_correlation'])}", flush=True)
            continue
        lags = {f"L{L}": one_lag(R, E, L, SEED + 100 * origin + L) for L in EVAL}
        out[f"origin_{origin}"] = dict(point_mae_joint_lags=mae, fits={str(f): params[f] for f in params},
                                      implied={a: implied(params[0][a], a) for a in ("SEP", "STR")}, lags=lags)
        print(f"origin {origin}: point MAE host {mae['host']:.4f} vs LightGBM {mae['lightgbm']:.4f} | " + " | ".join(
            f"L{L} " + json.dumps({k_: [round(100 * x, 2) for x in v] for k_, v in lags[f'L{L}']['gains'].items() if k_ in ('STR_vs_IND', 'STR_vs_PERM', 'STR_vs_SEP')})
            for L in EVAL), flush=True)
        del E, DR
    if smoke:
        return
    G = lambda o, L, k: out[f"origin_{o}"]["lags"][f"L{L}"]["gains"][k]  # noqa: E731
    a_ = all(G(o, 48, "STR_vs_IND")[1] > 0 for o in (0, 12))
    b_ = all(G(o, 48, "STR_vs_PERM")[1] > 0 for o in (0, 12))
    out["decision"] = {"J5a_beats_independent_48h_on_host": bool(a_), "J5b_beats_permuted_locations_48h_on_host": bool(b_), "holds": bool(a_ and b_)}
    OUTH5.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTH5, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
