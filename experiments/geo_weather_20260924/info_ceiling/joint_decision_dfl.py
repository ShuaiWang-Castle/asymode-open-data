"""T2 (notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md): decision-focused direct policies against the joint scenarios in D1''s
pre-positioning decision. Everything as M3-e + D2 (joint_decision_conf.py): quantile marginals, folds, D1' template fits, random
numbers, regions, LP, regret and bootstrap. IND, STR, CONF and NSC are regenerated exactly as there (checked against the stored
results); NFC and STRB are not rerun. New arms, built only from IND's regional workload draws (the joint arms' county marginals)
plus two region features:
  DFL1   x_r = max(0, med_r + a (hi_r - med_r)) with one parameter a (grid on [-1, 6], 141 points)
  DFL3   a_r = th0 + th1 log n_r + th2 bbar_r (Nelder-Mead from DFL1's solution, at most 2000 iterations)
  DFL3m  DFL3 tuned once at the primary setting and applied unchanged to every setting (portability)
med_r, hi_r: median and 95% quantile of IND's regional workload draws; n_r: counties in the region; bbar_r: mean 150 km origin
burden (STRB's b150) of the region's counties. For each test fold the parameters minimise the mean relative regret of the other
folds' storms at the setting (p, t) (DFL3m: at the primary setting only); the policy then sets x directly, without the LP.
  python joint_decision_dfl.py smoke   first 300 storms, few fitting steps: shapes and checks only, no readings
  python joint_decision_dfl.py         -> results/v1/info_ceiling/joint_decision_dfl.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_decision_conf as jdc  # noqa: E402
import joint_decision_qr as jdq  # noqa: E402
from joint_decision import C_STAGE, GRID, PRIMARY, WTS, boot_gain, realized, solve  # noqa: E402
from joint_field import pairs, rows  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED  # noqa: E402
from joint_struct import PAIR_CAP  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTT = RES / "joint_decision_dfl.json"
SEEDS, BINS, ALPHA = (0, 1), jdc.BINS, jdc.ALPHA
LP_ARMS = ("IND", "STR", "CONF", "NSC")
DFL_ARMS = ("DFL1", "DFL3", "DFL3m")
PLANS = (*LP_ARMS, *DFL_ARMS, "EV")
A_GRID = np.linspace(-1.0, 6.0, 141)
COMP = (("NSC", "DFL3"), ("STR", "DFL3"), ("NSC", "DFL1"), ("STR", "DFL1"), ("NSC", "DFL3m"), ("STR", "DFL3m"),
        ("DFL3", "IND"), ("DFL1", "IND"), ("DFL3m", "IND"), ("DFL3", "CONF"), ("DFL3", "DFL1"), ("DFL3m", "DFL3"),
        ("STR", "IND"), ("STR", "CONF"), ("NSC", "STR"), ("CONF", "IND"), ("NSC", "IND"), ("NSC", "CONF"))
REPRO = ("STR_vs_IND", "STR_vs_CONF", "NSC_vs_STR", "CONF_vs_IND", "NSC_vs_IND", "NSC_vs_CONF")


def storm_cost(x, Wo, p, t):
    return realized(x, Wo, p, t)


def policy_x(th, f):
    """x_r for one storm: f = dict(med, hi, logn, bb)."""
    a = th[0] + (th[1] * f["logn"] + th[2] * f["bb"] if len(th) > 1 else 0.0)
    return np.maximum(0.0, f["med"] + a * (f["hi"] - f["med"]))


def mean_regret(th, feats, Wo, orc, idx, p, t):
    return float(np.mean([(storm_cost(policy_x(th, feats[k]), Wo[k], p, t) - orc[k]) / orc[k] for k in idx]))


def tune(feats, Wo, orc, idx, p, t, maxiter):
    """DFL1 by grid, DFL3 by Nelder-Mead from DFL1's solution; both on the mean relative regret of the storms idx."""
    g = np.array([mean_regret((a,), feats, Wo, orc, idx, p, t) for a in A_GRID]); a1 = float(A_GRID[int(np.argmin(g))])
    th0 = np.array([a1, 0.0, 0.0]); simplex = np.array([th0, th0 + [0.5, 0, 0], th0 + [0, 0.5, 0], th0 + [0, 0, 2.0]])
    r = minimize(lambda th: mean_regret(th, feats, Wo, orc, idx, p, t), th0, method="Nelder-Mead",
                 options=dict(maxiter=maxiter, initial_simplex=simplex, xatol=1e-4, fatol=1e-9))
    th3 = r.x if r.fun <= mean_regret(th0, feats, Wo, orc, idx, p, t) else th0
    return (a1,), tuple(float(v) for v in th3), dict(dfl1_train=float(g.min()), dfl3_train=float(min(r.fun, g.min())), nm_iter=int(r.nit))


def one_origin(origin, smoke):
    import torch
    import joint_nfc as jn
    import joint_nsc as js
    from cohort_kernel import data
    torch.set_num_threads(2); cfgs = jdc.learned_cfg(origin, smoke); models, Xs = {"NSC": {}}, {}
    R = rows(origin, False); n0 = len(R["g"]); Q = jdq.quantile_table(origin, False, n0, R["fold"])
    b = data(origin, False)[0].b150.to_numpy(float); assert len(b) == n0 and np.isfinite(b).all()
    if smoke:
        keep = np.isin(R["g"], np.unique(R["g"])[:300]); R = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
        Q, b = Q[keep], b[keep]
    jev = [R["lags"].index(L) for L in EVAL]; Yj = R["Y"][:, jev]; stock = R["stock"]; fl = R["fold"]; elig = np.isfinite(Yj).all(1)
    _, zl = jdq.pit_scores(Q, Yj, np.random.default_rng(SEED + 11))
    uq = (np.arange(MDRAW) + 0.5) / MDRAW
    Dq = np.stack([jdq.qeval(Q[:, k], uq) for k in range(len(EVAL))], axis=2).astype(np.float32)
    d1 = json.loads(jdq.OUTDQ.read_text())[f"origin_{origin}"]; params = {int(f): v for f, v in d1["fits"].items()}
    for f in np.unique(fl):
        zf = zl.copy(); zf[fl == f] = np.nan; zf[~elig] = np.nan
        pi, pj, dd = pairs(R, (fl != f) & elig)
        if len(pi) > PAIR_CAP:
            k = np.sort(np.random.default_rng([SEED, int(f)]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[k], pj[k], dd[k]
        tr = (fl != f) & elig; X = torch.as_tensor(jn.features(R, tr)); Xs[int(f)] = X
        zt = torch.as_tensor(np.nan_to_num(zf), dtype=torch.float32); full = (np.flatnonzero(tr & np.isfinite(zf).all(1)), pi, pj, dd.astype(np.float32))
        cfg, i_, st = cfgs["NSC"]; mdl = js.make_nsc(X.shape[1], cfg, params[int(f)]["STR"])
        jn.train(mdl, X, zt, *full, cfg, st, val=None, seed=100 + i_); models["NSC"][int(f)] = mdl
    obs = Yj * stock[:, None]; W_obs = WTS[0] * stock + (np.nan_to_num(obs) * np.array(WTS[1:])).sum(1); g = R["g"]
    vi = np.flatnonzero(elig); key = pd.MultiIndex.from_arrays([g[vi], R["cx"][vi], R["cy"][vi]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept = np.flatnonzero(size >= NMIN); reg = {}
    for r in kept:
        reg.setdefault(uniq[r][0], []).append(vi[rid == r])
    storms = sorted(reg); sf = np.array([int(fl[reg[s][0][0]]) for s in storms])
    if smoke:
        storms = storms[:21]; sf = sf[:21]
    stored = json.loads(jdc.OUTC.read_text())[f"origin_{origin}"]
    out = dict(storms=len(storms), seeds={}); jdq.ARMS = ("IND", "STR")
    for sd in SEEDS:
        W = jdq.generate(R, Dq, params, sd, stock); med = np.median(W["IND"], 1)
        WL, keep_ = jdc.learned_draws(R, Dq, models, Xs, sd, stock); W.update(WL)
        RW = {a: [np.array([W[a][m].sum(0) for m in reg[s]]) for s in storms] for a in ("IND", "STR", "NSC")}
        Wo = [np.array([W_obs[m].sum() for m in reg[s]]) for s in storms]
        nb = [np.searchsorted(BINS, [len(m) for m in reg[s]], side="right") - 1 for s in storms]
        sc = np.concatenate([[jdc.score(RW["IND"][k][i], Wo[k][i]) for i in range(len(reg[s]))] for k, s in enumerate(storms)])
        bn, fr = np.concatenate(nb), np.concatenate([np.full(len(reg[s]), sf[k]) for k, s in enumerate(storms)])
        qt = {}
        for f in np.unique(fr):
            for j in range(len(BINS)):
                c = sc[(fr != f) & (bn == j)]
                if len(c) < 20:
                    c = sc[fr != f]
                qt[(int(f), j)] = jdc.qhat(c)
        RW["CONF"] = []
        for k, s in enumerate(storms):
            T = RW["IND"][k]; md = np.median(T, axis=1, keepdims=True); qq = np.array([qt[(int(sf[k]), int(j))] for j in nb[k]])[:, None]
            RW["CONF"].append(np.clip(md + qq * (T - md), 0, None))
        feats = [dict(med=np.median(RW["IND"][k], 1), hi=np.quantile(RW["IND"][k], 0.95, axis=1),
                      logn=np.log([len(m) for m in reg[s]]), bb=np.array([b[m].mean() for m in reg[s]])) for k, s in enumerate(storms)]
        orc = np.array([C_STAGE * Wo[k].sum() for k in range(len(storms))])
        grid = GRID if sd == 0 else [PRIMARY]; folds_ = np.unique(sf); maxiter = 40 if smoke else 2000
        theta = {}
        for (p, t) in sorted(set(grid) | {PRIMARY}):
            for f in folds_:
                theta[(p, t, int(f))] = tune(feats, Wo, orc, np.flatnonzero(sf != f), p, t, maxiter)
        rr = {pt: {pl: np.zeros(len(storms)) for pl in PLANS} for pt in grid}; xs_ok = True
        for k, s in enumerate(storms):
            oracle = orc[k]; xev = np.array([med[m].sum() for m in reg[s]]); f = int(sf[k])
            for (p, t) in grid:
                th1, th3, _ = theta[(p, t, f)]; th3m = theta[(PRIMARY[0], PRIMARY[1], f)][1]
                for pl in PLANS:
                    if pl == "EV":
                        x = xev
                    elif pl == "DFL1":
                        x = policy_x(th1, feats[k])
                    elif pl == "DFL3":
                        x = policy_x(th3, feats[k])
                    elif pl == "DFL3m":
                        x = policy_x(th3m, feats[k])
                    else:
                        x = solve(RW[pl][k], p, t)
                    xs_ok &= bool(np.isfinite(x).all() and (x >= 0).all())
                    rr[(p, t)][pl][k] = (realized(x, Wo[k], p, t) - oracle) / oracle
        th_ok = all(np.isfinite(np.r_[v[0], v[1]]).all() for v in theta.values())
        if smoke:
            print(f"  smoke origin {origin} seed {sd}: storms {len(storms)} | policy x finite and >= 0 {xs_ok} | theta finite {th_ok}"
                  f" | regrets finite {all(np.isfinite(v_).all() for d_ in rr.values() for v_ in d_.values())}"
                  f" | NSC keeps the lag-wise quantile draws {keep_} | settings {len(grid)}", flush=True)
            continue
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + 1000 * origin + int(10 * p + t)
            res[f"p{p:g}_t{t:g}"] = dict(mean_relative_regret={pl: float(d_[pl].mean()) for pl in PLANS},
                                         **{f"{a}_vs_{c}": boot_gain(d_[a], d_[c], bseed) for a, c in COMP})
        st_ = stored["seeds"][str(sd)]["settings"]
        rep = {c: max(abs(x - y) for st, e in res.items() for x, y in zip(e[c], st_[st][c])) for c in REPRO}
        out["seeds"][str(sd)] = dict(settings=res, reproduces_stored_maxdiff=rep, policy_ok=bool(xs_ok and th_ok),
                                     theta={f"p{p:g}_t{t:g}_f{f}": dict(DFL1=v[0], DFL3=v[1], **v[2]) for (p, t, f), v in theta.items()})
        print(f"  origin {origin} seed {sd}: reproduces stored M3-e/D2 {json.dumps({c: f'{v:.1e}' for c, v in rep.items()})}"
              f" | policies ok {xs_ok and th_ok}", flush=True)
        del W
    return None if smoke else out


def main(smoke=False):
    out = {"design": "notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md (T2)", "primary": f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}", "plans": PLANS}
    for o in (0, 12):
        r = one_origin(o, smoke)
        if not smoke:
            out[f"origin_{o}"] = r
    if smoke:
        return
    P = f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"; S = [str(s) for s in SEEDS]
    G = lambda o, sd, c: out[f"origin_{o}"]["seeds"][sd]["settings"][P][c]  # noqa: E731
    three = lambda o, c: ("better" if all(G(o, sd, c)[1] > 0 for sd in S) else "worse" if all(G(o, sd, c)[2] < 0 for sd in S) else "tie")  # noqa: E731
    out["decision"] = {
        "reproduces_stored": bool(max(v for o in (0, 12) for sd in S for v in out[f"origin_{o}"]["seeds"][sd]["reproduces_stored_maxdiff"].values()) < 1e-9),
        "T2a_NSC_better_than_DFL3_peak": bool(all(G(0, sd, "NSC_vs_DFL3")[1] > 0 for sd in S)),
        "T2a_three_way_peak": three(0, "NSC_vs_DFL3"),
        "T2b_STR_vs_DFL3_peak": three(0, "STR_vs_DFL3"),
        "T2b_STR_vs_DFL3_plus12": three(12, "STR_vs_DFL3")}
    OUTT.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTT, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS) and _ARGS[0] == "smoke")
