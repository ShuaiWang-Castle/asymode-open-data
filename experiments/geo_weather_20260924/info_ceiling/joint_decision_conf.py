"""M3-e + D2 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): split-conformal regional workloads (the follow-up registered in M3 for the
case that M3-b failed) and the learned copulas (NFC, M1; NSC, J13) in D1''s pre-positioning decision. Same quantile marginals,
folds, template fits (read from D1''s results), random numbers, regions, LP, regret and bootstrap as D1' (joint_decision_qr.py). Arms:
  IND   D1''s independent arm (STR's per-county lag structure, no dependence across counties)
  STR   D1''s shared-clock arm (its stored per-fold fits)
  CONF  IND's regional workload draws stretched about their median by the split-conformal factor of the region's size bin
        (5-6, 7-9, 10-14, 15+ counties), calibrated per fold on the regions of the other folds so that the central 90% interval
        covers the observed workload (a bin with < 20 calibration regions uses the fold's pooled factor); the stretched regional
        draws enter the LP as they are
  STRB  J6's template (Corollary 16.1) fitted per fold on the same quantile-PIT normal scores and pairs as D1''s STR, with the
        county's regional burden; J6's random numbers for the shared slope
  NFC   M1's neural factor copula, trained per fold on the same scores and pairs, with the configuration and number of steps
        that M1 selected on sample I (J11 split: folds 0-3 training, fold 4 validation); random numbers as M1
  NSC   J13's theory-structured neural copula, trained per fold the same way with J13's selection on sample I; STR start from
        the fold's D1' fit; random numbers as NFC (common random numbers)
Checks: STR_vs_IND reproduces D1' at every setting and seed; CONF covers >= 90% of the calibration regions by construction.
  python joint_decision_conf.py smoke   first 300 storms, few fitting steps: shapes and checks only, no readings
  python joint_decision_conf.py         -> results/v1/info_ceiling/joint_decision_conf.json
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_decision_qr as jdq  # noqa: E402
from joint_decision import C_STAGE, GRID, PRIMARY, WTS, boot_gain, realized, solve  # noqa: E402
from joint_field import pairs, rows  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTC = RES / "joint_decision_conf.json"
ARMS, SEEDS, BINS, ALPHA = ("IND", "STR", "CONF", "STRB", "NFC", "NSC"), (0, 1), (5, 7, 10, 15), 0.1
PLANS = (*ARMS, "EV")
COMP = (("STR", "CONF"), ("STRB", "CONF"), ("CONF", "IND"), ("STR", "IND"), ("STRB", "STR"), ("STRB", "IND"),
        ("NSC", "STR"), ("NSC", "NFC"), ("NFC", "STR"), ("NSC", "IND"), ("NFC", "IND"), ("NSC", "CONF"), ("NSC", "STRB"))


def learned_cfg(origin, smoke):
    """(configuration, index, steps) selected on sample I: NFC by M1, NSC by J13 (J11 split; folds 0-3 training, fold 4 validation)."""
    import joint_nfc as jn
    import joint_nsc as js
    if smoke:
        return {"NFC": (jn.GRIDS["NFC"][0], 0, 5), "NSC": (js.GRIDS["NSC"][0], 0, 5)}
    out = {}
    for arm, fn in (("NFC", f"J11_o{origin}.json"), ("NSC", f"J13_J11_o{origin}.json")):
        cf = json.loads((jn.PARTS / fn).read_text())["selection"][arm]["configs"]; i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
        out[arm] = (cf[i_]["cfg"], i_, cf[i_]["best_step"])
    return out


def learned_draws(R, Dq, models, Xs, seed, stock):
    """County workloads [rows, MDRAW] under the learned copulas: quantile draws reordered by the fold model's latent ranks."""
    import joint_nfc as jn
    g, fl = R["g"], R["fold"]; base = SEED + seed; wl = np.array(WTS[1:]); W = {a: np.empty((len(g), MDRAW)) for a in models}; keep = True
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); key = int(s) % (2 ** 31)
        for a, mm in models.items():
            lat = jn.latents(mm[f], Xs[f], R, m, [base, key, 7])
            U = np.take_along_axis(Dq[m], np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
            keep &= bool(np.array_equal(np.sort(U, axis=1), np.sort(Dq[m], axis=1)))        # every county keeps its lag-wise quantile draws
            W[a][m] = stock[m, None] * (WTS[0] + (U * wl[None, None, :]).sum(2))
    return W, keep


def strb_draws(R, Dq, pB, b, seed, stock):
    """County workloads [rows, MDRAW] under STRB: D1''s generator (Xi, Nu from key 3) plus J6's shared slope (Xs from key 7)."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; nl = len(EVAL); base = SEED + seed
    W = np.empty((len(g), MDRAW)); wl = np.array(WTS[1:]); hv = np.array(EVAL, float) / EVAL[-1]
    for s in np.unique(g):
        m = np.flatnonzero(g == s); p = pB[int(fl[m[0]])]; key = int(s) % (2 ** 31)
        rs = np.random.default_rng([base, key, 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        K = np.exp(-np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1) / p["ell"])
        S = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(p["ss"] * K + (p["sc"] + 1e-9) * np.eye(len(m))), Xi,
                      np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
        gg = np.sqrt(b[m] / (b[m] + p["bh"])); Le = np.linalg.cholesky(p["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(len(m)))
        S = S + (Le @ np.random.default_rng([base, key, 7]).standard_normal((len(m), MDRAW)))[:, :, None] * hv[None, None, :]
        U = np.take_along_axis(Dq[m], np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
        W[m] = stock[m, None] * (WTS[0] + (U * wl[None, None, :]).sum(2))
    return W


def score(draws, y):
    """How much the draws must be stretched about their median for the central 90% interval to reach y."""
    q05, med, q95 = np.quantile(draws, [ALPHA / 2, 0.5, 1 - ALPHA / 2])
    return max((med - y) / max(med - q05, 1e-9), (y - med) / max(q95 - med, 1e-9))


def qhat(s):
    s = np.sort(s); k = math.ceil((len(s) + 1) * (1 - ALPHA))
    return float(s[min(k, len(s)) - 1])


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
                  f" | calibration coverage >= 0.9 {cal_cover >= 0.9} | CONF median = IND median "
                  f"{all(np.allclose(np.median(RW['CONF'][k], 1), np.median(RW['IND'][k], 1)) for k in range(kk))} | bins {sorted(qt)[:3]}...", flush=True)
            continue
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + 1000 * origin + int(10 * p + t)
            res[f"p{p:g}_t{t:g}"] = dict(mean_relative_regret={pl: float(d_[pl].mean()) for pl in PLANS},
                                         **{f"{a}_vs_{c}": boot_gain(d_[a], d_[c], bseed) for a, c in COMP})
        rep = max(abs(x - y) for st, e in res.items() for x, y in zip(e["STR_vs_IND"], d1["seeds"][str(sd)][st]["STR_vs_IND"]))
        out["seeds"][str(sd)] = dict(settings=res, regional_workload_coverage90=cover, calibration_coverage=cal_cover,
                                     conformal_factors={f"{f}_{j}": v for (f, j), v in qt.items()}, pooled_bins=pooled, reproduces_D1prime_maxdiff=rep)
        prim = res[f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]
        print(f"  origin {origin} seed {sd}: reproduces D1' {rep:.1e} | coverage {json.dumps({a: round(v, 3) for a, v in cover.items()})} | primary "
              + json.dumps({c: [round(100 * x, 2) for x in prim[c]] for c in ("STR_vs_CONF", "STRB_vs_CONF", "CONF_vs_IND", "NSC_vs_STR", "NSC_vs_NFC", "NFC_vs_STR")}), flush=True)
        del W
    return None if smoke else out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (M3-e + D2)", "primary": f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}", "arms": ARMS}
    for o in (0, 12):
        r = one_origin(o, smoke)
        if not smoke:
            out[f"origin_{o}"] = r
    if smoke:
        return
    P = f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"; S = [str(s) for s in SEEDS]
    G = lambda o, sd, c: out[f"origin_{o}"]["seeds"][sd]["settings"][P][c]  # noqa: E731
    out["decision"] = {
        "reproduces_D1prime": bool(max(out[f"origin_{o}"]["seeds"][sd]["reproduces_D1prime_maxdiff"] for o in (0, 12) for sd in S) < 1e-12),
        "M3e_a_STR_better_than_CONF": bool(all(G(o, sd, "STR_vs_CONF")[1] > 0 for o in (0, 12) for sd in S)),
        "M3e_a_CONF_better_than_STR": bool(all(G(o, sd, "STR_vs_CONF")[2] < 0 for o in (0, 12) for sd in S)),
        "M3e_b_STRB_better_than_CONF": bool(all(G(o, sd, "STRB_vs_CONF")[1] > 0 for o in (0, 12) for sd in S)),
        "M3e_b_CONF_better_than_STRB": bool(all(G(o, sd, "STRB_vs_CONF")[2] < 0 for o in (0, 12) for sd in S)),
        "D2a_NSC_better_than_STR_peak": bool(all(G(0, sd, "NSC_vs_STR")[1] > 0 for sd in S)),
        "D2b_NSC_noninferior_to_NFC_peak": bool(all(G(0, sd, "NSC_vs_NFC")[1] > -0.01 for sd in S)),
        "D2c_plus12_NSC_vs_STR": ("better" if all(G(12, sd, "NSC_vs_STR")[1] > 0 for sd in S)
                                  else "worse" if all(G(12, sd, "NSC_vs_STR")[2] < 0 for sd in S) else "tie")}
    OUTC.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTC, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
