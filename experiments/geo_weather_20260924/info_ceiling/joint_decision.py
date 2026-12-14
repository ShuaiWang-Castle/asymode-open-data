"""D1 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): two-stage pre-positioning of restoration capacity across the regions of a storm,
with transfers between regions. Runs only if J2-a holds (results/v1/info_ceiling/joint_field.json).

Scenarios = J2's generators (same pools, dependence fits and random numbers), regenerated here with J2's exact steps. Workload =
customer-hours over 48 h (trapezoid on 0, 6, 12, 24, 48 h). Stage 1 places x_r at unit cost c; stage 2 costs
t * sum_r (W_r - x_r)+ + (p - t) * (sum_r W_r - sum_r x_r)+. SAA linear programme per storm (HiGHS) for IND / COP / FLD; EV = sum
of county median workloads; ORACLE = observed workload. Relative regret = (cost - oracle) / oracle per storm; storm-cluster bootstrap.
  python joint_decision.py smoke   first 300 storms, few fitting steps: shapes and checks only, no readings
  python joint_decision.py         -> results/v1/info_ceiling/joint_decision.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_field import ARMS, OUTJ as J2_OUT, STEPS, fit, latents, pairs, rows, strata  # noqa: E402
from joint_gap import B, MDRAW, NMIN, SEED  # noqa: E402
from restoration_curves import RES  # noqa: E402

TPTS, WTS = (6, 12, 24, 48), (3.0, 6.0, 9.0, 18.0, 12.0)          # trapezoid weights on 0, 6, 12, 24, 48 h (sum 48)
C_STAGE, PRIMARY = 1.0, (10.0, 5.0)
GRID = [(p, f * p) for p in (4.0, 10.0) for f in (0.25, 0.5, 1.0)]
PLANS = ARMS + ("EV",)
OUTD = RES / "joint_decision.json"


def scenarios(origin, smoke):
    """J2's generators, step for step (joint_field.main): rows, strata, per-fold COP then FLD fits, latents."""
    R = rows(origin, smoke); slow, elig, sid, pools, zs = strata(R)
    params, svec = {}, {}
    for f in np.unique(R["fold"]):
        tr = (R["fold"] != f) & elig
        pi, pj, dd = pairs(R, tr)
        mu, sd = R["ctx"][R["fold"] != f].mean(0), R["ctx"][R["fold"] != f].std(0); sd[sd < 1e-9] = 1.0
        ctx = (R["ctx"] - mu) / sd
        steps = {k: (30 if smoke else v) for k, v in STEPS.items()}
        cop, _ = fit("COP", zs[f], pi, pj, dd, ctx, dict(a=0.2, ell=100.0), steps["COP"])
        fld, sv = fit("FLD", zs[f], pi, pj, dd, ctx, cop, steps["FLD"])
        params[f] = {"COP": cop, "FLD": fld}; svec[f] = sv
    DR, _ = latents(R, sid, pools, params, svec)
    return R, DR, params


def workloads(R, DR):
    """Valid rows (all four lags observed), observed workload, scenario workloads per arm [rows, MDRAW] (customer-hours)."""
    J = [R["lags"].index(L) for L in TPTS]; stock = R["stock"]
    obs = R["Y"][:, J] * stock[:, None]; v = np.isfinite(obs).all(1)
    W_obs = WTS[0] * stock + (np.nan_to_num(obs) * np.array(WTS[1:])).sum(1)
    res = R["Y"] - R["pred"]; W = {}
    for a in ARMS:
        acc = WTS[0] * stock[:, None] * np.ones((1, MDRAW))
        for w, j in zip(WTS[1:], J):
            acc = acc + w * np.clip(R["pred"][:, j][:, None] + res[DR[a], j], 0, 1.5) * stock[:, None]
        W[a] = acc
    return v, W_obs, W


def solve(Wr, p, t):
    """SAA plan x (R,) for scenario workloads Wr (R, M); LP: min c 1'x + t/M sum u + (p - t)/M sum v."""
    R_, M = Wr.shape; scale = max(float(Wr.sum(0).mean()), 1.0); Ws = Wr / scale
    nu, nv = R_ * M, (M if t < p else 0)
    cost = np.r_[np.full(R_, C_STAGE), np.full(nu, t / M), np.full(nv, (p - t) / M)]
    k = np.arange(nu); r_of = k // M
    rows_ = [k, k]; cols = [r_of, R_ + k]; vals = [-np.ones(nu), -np.ones(nu)]; b = [-Ws.reshape(-1)]
    if nv:
        mm = np.arange(M)
        rows_ += [np.repeat(nu + mm, R_), nu + mm]; cols += [np.tile(np.arange(R_), M), R_ + nu + mm]
        vals += [-np.ones(M * R_), -np.ones(M)]; b.append(-Ws.sum(0))
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows_), np.concatenate(cols))), shape=(nu + nv, R_ + nu + nv))
    sol = linprog(cost, A_ub=A, b_ub=np.concatenate(b), bounds=(0, None), method="highs")
    assert sol.status == 0, sol.message
    return sol.x[:R_] * scale


def realized(x, Wo, p, t):
    return C_STAGE * x.sum() + t * np.clip(Wo - x, 0, None).sum() + (p - t) * max(Wo.sum() - x.sum(), 0.0)


def boot_gain(x, y, seed):
    rng = np.random.default_rng(seed); pt = 1 - x.sum() / y.sum(); k = len(x); d = np.empty(B)
    for i in range(B):
        j = rng.integers(0, k, k); d[i] = 1 - x[j].sum() / y[j].sum()
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def one_origin(origin, smoke, joint):
    R, DR, params = scenarios(origin, smoke)
    v, W_obs, W = workloads(R, DR); g = R["g"]
    vi = np.flatnonzero(v); key = pd.MultiIndex.from_arrays([g[vi], R["cx"][vi], R["cy"][vi]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept = np.flatnonzero(size >= NMIN)
    reg = {}                                                       # storm -> list of member row arrays
    for r in kept:
        reg.setdefault(uniq[r][0], []).append(vi[rid == r])
    med = np.median(W["IND"], 1)                                   # county marginals are identical across arms
    print(f"origin {origin}: valid rows {int(v.sum())} | regions {len(kept)} | storms with regions {len(reg)}"
          f" | with >= 2 regions {sum(len(m) >= 2 for m in reg.values())}", flush=True)
    storms = sorted(reg); nreg = np.array([len(reg[s]) for s in storms])
    rr = {pt: {pl: np.zeros(len(storms)) for pl in PLANS} for pt in GRID}
    for k, s in enumerate(storms):
        mem = reg[s]; Wo = np.array([W_obs[m].sum() for m in mem]); oracle = C_STAGE * Wo.sum()
        Wr = {a: np.array([W[a][m].sum(0) for m in mem]) for a in ARMS}
        xev = np.array([med[m].sum() for m in mem])
        for (p, t) in GRID:
            for pl in PLANS:
                x = xev if pl == "EV" else solve(Wr[pl], p, t)
                rr[(p, t)][pl][k] = (realized(x, Wo, p, t) - oracle) / oracle
        if smoke and k >= 20:
            storms, nreg = storms[:k + 1], nreg[:k + 1]
            rr = {pt: {pl: v_[:k + 1] for pl, v_ in d.items()} for pt, d in rr.items()}
            break
    if smoke:
        print("  smoke: LPs solved, regrets finite", all(np.isfinite(v_).all() for d in rr.values() for v_ in d.values()),
              "| nonnegative", all((v_ >= -1e-9).all() for d in rr.values() for v_ in d.values()), flush=True)
        return None
    out = dict(fits={str(f): params[f] for f in params}, storms=len(storms), storms_multi_region=int((nreg >= 2).sum()), settings={})
    for (p, t) in GRID:
        d = rr[(p, t)]; seed = SEED + 1000 * origin + int(10 * p + t)
        e = dict(mean_relative_regret={pl: float(d[pl].mean()) for pl in PLANS},
                 joint_vs_IND=boot_gain(d[joint], d["IND"], seed), FLD_vs_COP=boot_gain(d["FLD"], d["COP"], seed),
                 FLD_vs_IND=boot_gain(d["FLD"], d["IND"], seed), COP_vs_IND=boot_gain(d["COP"], d["IND"], seed),
                 VSS={pl: boot_gain(d[pl], d["EV"], seed) for pl in ARMS})
        m2 = nreg >= 2
        if m2.sum() >= 20:
            e["multi_region"] = dict(joint_vs_IND=boot_gain(d[joint][m2], d["IND"][m2], seed),
                                     mean_relative_regret={pl: float(d[pl][m2].mean()) for pl in PLANS})
        out["settings"][f"p{p:g}_t{t:g}"] = e
    return out


def main(smoke=False):
    if smoke:
        joint = "FLD"
    else:
        j2 = json.loads(J2_OUT.read_text())["decision"]
        if not j2["J2a_joint_layer"]:
            print("J2-a does not hold: D1 is not run (registered condition)", flush=True); return
        joint = "FLD" if j2["J2b_nonstationary_amplitude"] else "COP"
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (D1)", "joint_arm": joint, "primary": f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"}
    for origin in (0, 12):
        r = one_origin(origin, smoke, joint)
        if r is not None:
            out[f"origin_{origin}"] = r
            print(f"  primary: {json.dumps(r['settings'][out['primary']])}", flush=True)
    if smoke:
        return
    ok = all(out[f"origin_{o}"]["settings"][out["primary"]]["joint_vs_IND"][1] > 0 for o in (0, 12))
    out["decision"] = {"D1_joint_reduces_regret": bool(ok)}
    OUTD.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTD, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
