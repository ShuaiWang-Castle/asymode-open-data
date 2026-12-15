"""J20 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): dependence and calibration together. D2's pre-positioning decision (same quantile
marginals, folds, fits, learned copulas, random numbers, regions, LP, regret and bootstrap as D2 / D1') with the split-conformal step
of CONF applied to each dependence arm's regional workload draws as well:
  CONF  IND's draws stretched (D2's arm, unchanged)
  STRC  STR's draws stretched     NFCC  NFC's draws stretched     NSCC  NSC's draws stretched
The factor is computed from the arm's own draws, per fold on the regions of the other folds (cross-fitted: every region's draws come
from models fitted without its fold), per region-size bin, so that the central 90% interval covers the observed workload; the stretch
is about each region's median and monotone, so it keeps the arm's ranks and therefore its dependence across the regions of a storm.
Checks: STR_vs_IND reproduces D1'; NSC_vs_CONF, NSC_vs_NFC and CONF_vs_IND reproduce D2 at every setting and seed.
  python joint_decision_cc.py smoke   first 300 storms, few fitting steps: shapes and checks only, no readings
  python joint_decision_cc.py         -> results/v1/info_ceiling/joint_decision_cc.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_decision_conf as jdc  # noqa: E402
import joint_decision_qr as jdq  # noqa: E402
from joint_decision import C_STAGE, GRID, PRIMARY, WTS, boot_gain, realized, solve  # noqa: E402
from joint_decision_conf import BINS, SEEDS, learned_cfg, learned_draws, qhat, score, strb_draws, ALPHA  # noqa: E402
from joint_field import pairs, rows  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTCC = RES / "joint_decision_cc.json"
ARMS = ("IND", "STR", "CONF", "STRB", "NFC", "NSC", "STRC", "NFCC", "NSCC")
PLANS = (*ARMS, "EV")
COMP = (("NSCC", "CONF"), ("NSCC", "NSC"), ("NSCC", "NFCC"), ("NSCC", "STRC"), ("STRC", "CONF"), ("NFCC", "CONF"), ("NFCC", "NFC"),
        ("STRC", "STR"), ("NSCC", "IND"), ("NSC", "CONF"), ("NSC", "NFC"), ("CONF", "IND"), ("STR", "IND"), ("NSC", "IND"))


def one_origin(origin, smoke):
    import torch
    import joint_nfc as jn
    import joint_nsc as js
    from cohort_kernel import data
    from joint_endog import fit_endog
    torch.set_num_threads(2); cfgs = learned_cfg(origin, smoke); models, Xs = {"NFC": {}, "NSC": {}}, {}
    R = rows(origin, False); n0 = len(R["g"]); Q = jdq.quantile_table(origin, False, n0, R["fold"])
    b = data(origin, False)[0].b150.to_numpy(float); assert len(b) == n0 and np.isfinite(b).all()
    if smoke:
        keep = np.isin(R["g"], np.unique(R["g"])[:300]); R = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
        Q, b = Q[keep], b[keep]
    jev = [R["lags"].index(L) for L in EVAL]; Yj = R["Y"][:, jev]; stock = R["stock"]; fl = R["fold"]; elig = np.isfinite(Yj).all(1)
    _, zl = jdq.pit_scores(Q, Yj, np.random.default_rng(SEED + 11))
    uq = (np.arange(MDRAW) + 0.5) / MDRAW
    Dq = np.stack([jdq.qeval(Q[:, k], uq) for k in range(len(EVAL))], axis=2).astype(np.float32)
    d1 = json.loads(jdq.OUTDQ.read_text())[f"origin_{origin}"]; params = {int(f): v for f, v in d1["fits"].items()}; pB = {}
    for f in np.unique(fl):
        zf = zl.copy(); zf[fl == f] = np.nan; zf[~elig] = np.nan
        pi, pj, dd = pairs(R, (fl != f) & elig)
        if len(pi) > PAIR_CAP:
            k = np.sort(np.random.default_rng([SEED, int(f)]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[k], pj[k], dd[k]
        pB[int(f)] = fit_endog(zf, b, pi, pj, dd, 30 if smoke else T_STEPS)
        tr = (fl != f) & elig; X = torch.as_tensor(jn.features(R, tr)); Xs[int(f)] = X
        zt = torch.as_tensor(np.nan_to_num(zf), dtype=torch.float32); full = (np.flatnonzero(tr & np.isfinite(zf).all(1)), pi, pj, dd.astype(np.float32))
        cfg, i_, st = cfgs["NFC"]; mdl = jn.make_model(X.shape[1], cfg, jn.start(cfg, params[int(f)]["STR"], i_))
        jn.train(mdl, X, zt, *full, cfg, st, val=None, seed=100 + i_); models["NFC"][int(f)] = mdl
        cfg, i_, st = cfgs["NSC"]; mdl = js.make_nsc(X.shape[1], cfg, params[int(f)]["STR"])
        jn.train(mdl, X, zt, *full, cfg, st, val=None, seed=100 + i_); models["NSC"][int(f)] = mdl
        if not smoke:
            print(f"origin {origin} fold {f}: STRB " + json.dumps({k_: round(v, 4) for k_, v in pB[int(f)].items() if k_ != "nll"})
                  + " | NSC globals " + json.dumps({k_: round(v, 3) for k_, v in models["NSC"][int(f)].globals_().items()}), flush=True)
    obs = Yj * stock[:, None]; W_obs = WTS[0] * stock + (np.nan_to_num(obs) * np.array(WTS[1:])).sum(1); g = R["g"]
    vi = np.flatnonzero(elig); key = pd.MultiIndex.from_arrays([g[vi], R["cx"][vi], R["cy"][vi]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept = np.flatnonzero(size >= NMIN); reg = {}
    for r in kept:
        reg.setdefault(uniq[r][0], []).append(vi[rid == r])
    storms = sorted(reg); sf = np.array([int(fl[reg[s][0][0]]) for s in storms])
    out = dict(STRB_fits={str(f): pB[f] for f in pB}, learned_configs={a: dict(cfg=c[0], index=c[1], steps=c[2]) for a, c in cfgs.items()},
               NSC_globals={str(f): m.globals_() for f, m in models["NSC"].items()}, storms=len(storms), seeds={}); jdq.ARMS = ("IND", "STR")
    for sd in SEEDS:
        W = jdq.generate(R, Dq, params, sd, stock); W["STRB"] = strb_draws(R, Dq, pB, b, sd, stock); med = np.median(W["IND"], 1)
        WL, keep = learned_draws(R, Dq, models, Xs, sd, stock); W.update(WL)
        RW = {a: [np.array([W[a][m].sum(0) for m in reg[s]]) for s in storms] for a in ("IND", "STR", "STRB", "NFC", "NSC")}
        Wo = [np.array([W_obs[m].sum() for m in reg[s]]) for s in storms]
        nb = [np.searchsorted(BINS, [len(m) for m in reg[s]], side="right") - 1 for s in storms]
        sc = np.concatenate([[score(RW["IND"][k][i], Wo[k][i]) for i in range(len(reg[s]))] for k, s in enumerate(storms)])
        bn, fr = np.concatenate(nb), np.concatenate([np.full(len(reg[s]), sf[k]) for k, s in enumerate(storms)])
        qt, pooled, calset = {}, [], {}
        for f in np.unique(fr):
            for j in range(len(BINS)):
                c = sc[(fr != f) & (bn == j)]
                if len(c) < 20:                                    # thin bin: the fold's pooled factor
                    c = sc[fr != f]; pooled.append(f"{int(f)}_{j}")
                qt[(int(f), j)] = qhat(c); calset[(int(f), j)] = c
        RW["CONF"] = []
        for k, s in enumerate(storms):
            T = RW["IND"][k]; md = np.median(T, axis=1, keepdims=True); qq = np.array([qt[(int(sf[k]), int(j))] for j in nb[k]])[:, None]
            RW["CONF"].append(np.clip(md + qq * (T - md), 0, None))
        qall = {"CONF": qt}
        for base_, carm in (("STR", "STRC"), ("NFC", "NFCC"), ("NSC", "NSCC")):     # J20: the same split-conformal step on each arm's draws
            scb = np.concatenate([[score(RW[base_][k][i], Wo[k][i]) for i in range(len(reg[s]))] for k, s in enumerate(storms)]); qb = {}
            for f in np.unique(fr):
                for j in range(len(BINS)):
                    c = scb[(fr != f) & (bn == j)]
                    if len(c) < 20:
                        c = scb[fr != f]
                    qb[(int(f), j)] = qhat(c)
            qall[carm] = qb; RW[carm] = []
            for k, s in enumerate(storms):
                T = RW[base_][k]; md = np.median(T, axis=1, keepdims=True); qq = np.array([qb[(int(sf[k]), int(j))] for j in nb[k]])[:, None]
                RW[carm].append(np.clip(md + qq * (T - md), 0, None))
        cover = {a: float(np.mean(np.concatenate([[np.quantile(RW[a][k][i], ALPHA / 2) <= Wo[k][i] <= np.quantile(RW[a][k][i], 1 - ALPHA / 2)
                                                   for i in range(len(reg[s]))] for k, s in enumerate(storms)]))) for a in ARMS}
        cal_cover = float(np.mean([np.mean(calset[k_] <= qt[k_]) for k_ in qt]))        # on the calibration set each factor used
        grid = GRID if sd == 0 else [PRIMARY]; rr = {pt: {pl: np.zeros(len(storms)) for pl in PLANS} for pt in grid}
        for k, s in enumerate(storms):
            oracle = C_STAGE * Wo[k].sum(); xev = np.array([med[m].sum() for m in reg[s]])
            for (p, t) in grid:
                for pl in PLANS:
                    x = xev if pl == "EV" else solve(RW[pl][k], p, t)
                    rr[(p, t)][pl][k] = (realized(x, Wo[k], p, t) - oracle) / oracle
            if smoke and k >= 20:
                break
        if smoke:
            kk = min(len(storms), 21)
            print(f"  smoke origin {origin} seed {sd}: STRB fits finite {all(np.isfinite([v for k_, v in p.items() if k_ != 'nll']).all() for p in pB.values())}"
                  f" | regrets finite {all(np.isfinite(v_[:kk]).all() for d_ in rr.values() for v_ in d_.values())}"
                  f" | learned draws finite {all(np.isfinite(W[a][np.isin(R['g'], storms[:21])]).all() for a in ('NFC', 'NSC'))}"
                  f" | learned arms keep the lag-wise quantile draws {keep}"
                  f" | calibration coverage >= 0.9 {cal_cover >= 0.9} | NSCC median = NSC median "
                  f"{all(np.allclose(np.median(RW['NSCC'][k], 1), np.median(RW['NSC'][k], 1)) for k in range(kk))} | CONF median = IND median "
                  f"{all(np.allclose(np.median(RW['CONF'][k], 1), np.median(RW['IND'][k], 1)) for k in range(kk))} | bins {sorted(qt)[:3]}...", flush=True)
            continue
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + 1000 * origin + int(10 * p + t)
            res[f"p{p:g}_t{t:g}"] = dict(mean_relative_regret={pl: float(d_[pl].mean()) for pl in PLANS},
                                         **{f"{a}_vs_{c}": boot_gain(d_[a], d_[c], bseed) for a, c in COMP})
        rep = max(abs(x - y) for st, e in res.items() for x, y in zip(e["STR_vs_IND"], d1["seeds"][str(sd)][st]["STR_vs_IND"]))
        d2 = json.loads(jdc.OUTC.read_text())[f"origin_{origin}"]["seeds"][str(sd)]["settings"]
        rep2 = max(abs(x - y) for st, e in res.items() for c_ in ("NSC_vs_CONF", "NSC_vs_NFC", "CONF_vs_IND") for x, y in zip(e[c_], d2[st][c_]))
        out["seeds"][str(sd)] = dict(settings=res, regional_workload_coverage90=cover, calibration_coverage=cal_cover,
                                     conformal_factors={a_: {f"{f}_{j}": v for (f, j), v in q_.items()} for a_, q_ in qall.items()}, pooled_bins=pooled,
                                     reproduces_D1prime_maxdiff=rep, reproduces_D2_maxdiff=rep2)
        prim = res[f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]
        print(f"  origin {origin} seed {sd}: reproduces D1' {rep:.1e} | coverage {json.dumps({a: round(v, 3) for a, v in cover.items()})} | primary "
              + json.dumps({c: [round(100 * x, 2) for x in prim[c]] for c in ("NSCC_vs_CONF", "NSCC_vs_NSC", "NSCC_vs_NFCC", "STRC_vs_CONF")}) + f" | reproduces D2 {rep2:.1e}", flush=True)
        del W
    return None if smoke else out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J20)", "primary": f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}", "arms": ARMS}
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
        "reproduces": bool(max(max(out[f"origin_{o}"]["seeds"][sd]["reproduces_D1prime_maxdiff"], out[f"origin_{o}"]["seeds"][sd]["reproduces_D2_maxdiff"])
                               for o in (0, 12) for sd in S) < 1e-12),
        "J20a_NSCC_better_than_CONF_peak": bool(all(G(0, sd, "NSCC_vs_CONF")[1] > 0 for sd in S)),
        "J20b_NSCC_better_than_NSC_peak": bool(all(G(0, sd, "NSCC_vs_NSC")[1] > 0 for sd in S)),
        "J20c_plus12_NSCC_vs_CONF": three(12, "NSCC_vs_CONF"),
        "J20d_NSCC_noninferior_to_NFCC_peak": bool(all(G(0, sd, "NSCC_vs_NFCC")[1] > -0.01 for sd in S))}
    OUTCC.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTCC, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
