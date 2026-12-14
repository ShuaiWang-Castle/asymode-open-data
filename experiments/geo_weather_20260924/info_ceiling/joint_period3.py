"""J11 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): third-period replication on EAGLE-I 2014-2017, untouched until this test.
Training = sample I, all years 2018-2025: L1 marginals, residual pools (out-of-fold residuals, as J3), dependence templates, the
free kernel (J7) and the quantile marginals and templates of the decision study (D1'). Test = the 2014-2017 episodes built by
period3_build.py with sample I's code (separate evidence cache, AO_EVIDENCE_CACHE). The scenario generators, metrics, random
numbers and bootstrap are those of J4 (joint_holdout), J7 (joint_flex), J10 (joint_traj) and D1' (joint_decision_qr).
Stages (torch and LightGBM never share a process):
  AO_EVIDENCE_CACHE=<p3> python joint_period3.py export  period-III design matrices -> <p3>/j11_design_o{0,12}.npz
  python joint_period3.py gbm                            LightGBM L1 (12 lags) and quantile (4 joint lags x 13 levels) fitted on all of
                                                         sample I, predicted for period III -> <p3>/r2x_gbm.npy, <p3>/hzk66_o12_GBM.npz,
                                                         <p3>/joint_qr_gbm_o{0,12}.npz
  AO_EVIDENCE_CACHE=<p3> python joint_period3.py rows    period-III joint rows (joint_field.rows) -> <p3>/j11_rows_o{0,12}.npz
  python joint_period3.py smoke                          first storms only, few steps: shapes and checks, no readings
  python joint_period3.py                                -> results/v1/info_ceiling/joint_period3.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from restoration_curves import CACHE_DIR, RES  # noqa: E402

P3 = Path(os.environ["AO_EVIDENCE_CACHE"]) if os.environ.get("AO_EVIDENCE_CACHE") else CACHE_DIR.parent / "evidence_cache_p3"
OUTJ11 = RES / "joint_period3.json"
ORIGINS = (0, 12)


def export():
    assert CACHE_DIR == P3, "export runs in the period-III cache"
    from cohort_kernel import data
    for origin in ORIGINS:
        D, g, Y, M, X, lags, *_ = data(origin, False)
        np.savez(P3 / f"j11_design_o{origin}.npz", X=np.nan_to_num(X.astype(float), nan=-9.0), Y=Y, M=M, g=g, lags=np.array(lags),
                 year=D.year.to_numpy())
        print(f"origin {origin}: period-III rows {len(g)} | storms {len(np.unique(g))}", flush=True)


def gbm():
    assert not os.environ.get("AO_EVIDENCE_CACHE"), "gbm trains on sample I"
    from cohort_kernel import O12, OUT, data
    from joint_qr_gbm import JLAGS, TAUS, fit_fold
    from restoration_curves import gbm_lags
    for origin in ORIGINS:
        D, g, Y, M, X, lags, *_ = data(origin, False)
        X = np.nan_to_num(X.astype(float), nan=-9.0); z = np.load(P3 / f"j11_design_o{origin}.npz")
        assert list(z["lags"]) == list(lags) and z["X"].shape[1] == X.shape[1]
        Xa, Ya, Ma = np.vstack([X, z["X"]]), np.vstack([Y, z["Y"]]), np.vstack([M, z["M"]])
        tr, te = np.arange(len(g)), len(g) + np.arange(len(z["g"]))
        pred = gbm_lags(Xa, Ya, Ma, tr, te, rounds=400); assert np.isfinite(pred).all()
        if origin == 0:
            np.save(P3 / "r2x_gbm.npy", pred)                      # data(0) keeps every row, so this is joint_field.rows' layout
        else:
            np.savez(P3 / OUT(O12, "GBM").name, pred=pred)
        cols = [list(lags).index(L) for L in JLAGS]
        q = fit_fold(Xa, Ya, Ma, tr, te, cols, 400); assert np.isfinite(q).all()
        np.savez(P3 / f"joint_qr_gbm_o{origin}.npz", q=q, fold=np.full(len(te), 5), taus=np.array(TAUS), jlags=np.array(JLAGS))
        print(f"origin {origin}: trained on {len(g)} sample-I rows, predicted {len(te)} period-III rows", flush=True)


def rows_p3():
    assert CACHE_DIR == P3, "rows runs in the period-III cache"
    from joint_field import rows
    for origin in ORIGINS:
        R = rows(origin, False)
        np.savez(P3 / f"j11_rows_o{origin}.npz", **{k: (np.array(v) if k == "lags" else v) for k, v in R.items()})
        print(f"origin {origin}: period-III joint rows {len(R['g'])}", flush=True)


# ---------------------------------------------------------------- evaluation (default cache; torch allowed, no LightGBM)

def load_p3(origin, smoke):
    z = np.load(P3 / f"j11_rows_o{origin}.npz"); R = {k: z[k] for k in z.files}; R["lags"] = [int(x) for x in R["lags"]]
    if smoke:
        sel = np.isin(R["g"], np.unique(R["g"])[:150]); R = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
    return R


def combine(R1, R3, test):
    """Sample I rows (folds 0-4, out-of-fold predictions) then period-III rows (fold = test, storms renumbered)."""
    assert R1["lags"] == R3["lags"] and set(R1) == set(R3)
    out = {"lags": R1["lags"]}; off = int(R1["g"].max()) + 1
    for k in R1:
        if k == "lags":
            continue
        a, b = R1[k], (R3[k] + off if k == "g" else (np.full(len(R3["g"]), test) if k == "fold" else R3[k]))
        out[k] = np.concatenate([a, b])
    return out, len(R1["g"])


def observed_rise_ab(R, E, pos, te, rng_seed, La, Lb, B, NMIN, MDRAW, EVAL):
    """joint_holdout.observed_rise with the two lags as arguments (overall only): same-region correlation at Lb minus La."""
    jev = [R["lags"].index(L) for L in EVAL]; v = te[np.isfinite(R["Y"][te][:, jev]).all(1)]; rng = np.random.default_rng(rng_seed)
    key = pd.MultiIndex.from_arrays([R["g"][v], R["cx"][v], R["cy"][v]]); rid, _ = pd.factorize(key)
    I, J = [], []
    for r in np.flatnonzero(np.bincount(rid) >= NMIN):
        mm = np.flatnonzero(rid == r); i, j = np.triu_indices(len(mm), 1); I.append(mm[i]); J.append(mm[j])
    I, J = np.concatenate(I), np.concatenate(J); sg = R["g"][v][I]; z = {}
    for L in (La, Lb):
        k = EVAL.index(L); j = R["lags"].index(L)
        Sv = np.clip(R["pred"][v, j][:, None] + E["IND"][pos[v], :, k].astype(np.float64), 0, 1.5); yv = R["Y"][v, j]
        lo, eq = (Sv < yv[:, None]).sum(1), (Sv == yv[:, None]).sum(1)
        z[L] = ndtri((lo + rng.random(len(v)) * (eq + 1)) / (MDRAW + 1))

    def corr(S):
        n = S[5]; ma, mb = S[1] / n, S[2] / n
        return (S[0] / n - ma * mb) / np.sqrt((S[3] / n - ma ** 2) * (S[4] / n - mb ** 2))
    us, si = np.unique(sg, return_inverse=True); st = {}
    for L in (La, Lb):
        a, b = z[L][I], z[L][J]
        st[L] = np.stack([np.bincount(si, w, minlength=len(us)) for w in (a * b, a, b, a * a, b * b, np.ones_like(a))])
    pt = {L: float(corr(st[L].sum(1))) for L in (La, Lb)}; d = np.empty(B)
    for t in range(B):
        kk = rng.integers(0, len(us), len(us)); d[t] = corr(st[Lb][:, kk].sum(1)) - corr(st[La][:, kk].sum(1))
    return dict(pairs=int(len(I)), storms=int(len(us)), rho_a=pt[La], rho_b=pt[Lb],
                diff=[pt[Lb] - pt[La], float(np.quantile(d, .025)), float(np.quantile(d, .975))])


def own_structure(R3, smoke):
    """Descriptive: the structural template fitted on period III alone (its own residual normal scores and pairs)."""
    import joint_holdout as jh
    from joint_field import pairs
    from joint_gap import SEED
    from joint_struct import PAIR_CAP, T_STEPS, fit_template
    Rz = dict(R3); Rz["fold"] = np.zeros(len(R3["g"]), int)               # every row "training": strata, ranks and pairs within III
    elig, st, pools, zs, zl = jh.strata_h(Rz)
    pi, pj, dd = pairs(Rz, elig)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 98]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    p = fit_template("STR", zl, pi, pj, dd, 30 if smoke else T_STEPS)
    return dict(p, shared_share=p["ss"] / (p["ss"] + p["sc"]), pairs=int(len(pi)))


def decision_p3(origin, R1, R3, smoke):
    """D1' on period III: quantile marginals from the sample-I model, templates fitted on sample I's quantile-PIT normal scores."""
    import joint_decision_qr as dq
    from joint_decision import C_STAGE, GRID, PRIMARY, WTS, boot_gain, realized, solve
    from joint_field import pairs
    from joint_gap import EVAL, MDRAW, NMIN, SEED
    from joint_qr_gbm import TAUS
    from joint_struct import PAIR_CAP, T_STEPS, fit_template
    jev = [R1["lags"].index(L) for L in EVAL]
    Q1 = dq.quantile_table(origin, False, len(R1["g"]), R1["fold"]); Y1 = R1["Y"][:, jev]; e1 = np.isfinite(Y1).all(1)
    _, z1 = dq.pit_scores(Q1, Y1, np.random.default_rng(SEED + 11)); z1[~e1] = np.nan
    pi, pj, dd = pairs(R1, e1)
    if len(pi) > PAIR_CAP:
        k = np.sort(np.random.default_rng([SEED, 5]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[k], pj[k], dd[k]
    ts = 30 if smoke else T_STEPS
    params = {5: {"SEP": fit_template("SEP", z1, pi, pj, dd, ts), "STR": fit_template("STR", z1, pi, pj, dd, ts)}}
    zq = np.load(P3 / f"joint_qr_gbm_o{origin}.npz"); q = np.sort(zq["q"], axis=2)
    if smoke:
        q = q[np.isin(np.load(P3 / f"j11_rows_o{origin}.npz")["g"], np.unique(R3["g"]))]
    assert len(q) == len(R3["g"]) and tuple(zq["taus"]) == tuple(TAUS)
    lo = q[:, :, 0] - (q[:, :, 1] - q[:, :, 0]) * TAUS[0] / (TAUS[1] - TAUS[0]); hi = q[:, :, -1] + (q[:, :, -1] - q[:, :, -2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
    Q = np.clip(np.concatenate([lo[:, :, None], q, hi[:, :, None]], axis=2), 0, 1.5)
    R = dict(R3); R["fold"] = np.full(len(R3["g"]), 5); Yj = R["Y"][:, jev]; stock = R["stock"]; elig = np.isfinite(Yj).all(1)
    uq = (np.arange(MDRAW) + 0.5) / MDRAW
    Dq = np.stack([dq.qeval(Q[:, k], uq) for k in range(len(EVAL))], axis=2).astype(np.float32)
    obs = Yj * stock[:, None]; W_obs = WTS[0] * stock + (np.nan_to_num(obs) * np.array(WTS[1:])).sum(1); g = R["g"]
    vi = np.flatnonzero(elig); key = pd.MultiIndex.from_arrays([g[vi], R["cx"][vi], R["cy"][vi]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept = np.flatnonzero(size >= NMIN); reg = {}
    for r in kept:
        reg.setdefault(uniq[r][0], []).append(vi[rid == r])
    storms = sorted(reg); nreg = np.array([len(reg[s]) for s in storms])
    tq = list(TAUS); i05, i50, i90, i95 = (tq.index(t) + 1 for t in (0.05, 0.5, 0.9, 0.95))
    out = dict(fits=params[5], storms=len(storms), regions=int(len(kept)), storms_multi_region=int((nreg >= 2).sum()), seeds={},
               marginal_calibration={f"L{L}": dict(below_q90=float((Yj[elig, k] <= Q[elig, k, i90]).mean()),
                                                   inside_q05_q95=float(((Yj[elig, k] >= Q[elig, k, i05]) & (Yj[elig, k] <= Q[elig, k, i95])).mean()),
                                                   below_median=float((Yj[elig, k] <= Q[elig, k, i50]).mean())) for k, L in enumerate(EVAL)})
    for sd in (0, 1):
        W = dq.generate(R, Dq, params, sd, stock); grid = GRID if sd == 0 else [PRIMARY]; med = np.median(W["IND"], 1)
        rr = {pt: {pl: np.zeros(len(storms)) for pl in dq.PLANS} for pt in grid}
        for k, s in enumerate(storms):
            mem = reg[s]; Wo = np.array([W_obs[m].sum() for m in mem]); oracle = C_STAGE * Wo.sum()
            Wr = {a: np.array([W[a][m].sum(0) for m in mem]) for a in dq.ARMS}; xev = np.array([med[m].sum() for m in mem])
            for (p, t) in grid:
                for pl in dq.PLANS:
                    x = xev if pl == "EV" else solve(Wr[pl], p, t)
                    rr[(p, t)][pl][k] = (realized(x, Wo, p, t) - oracle) / oracle
            if smoke and k >= 20:
                break
        if smoke:
            kk = min(len(storms), 21)
            print(f"  decision smoke seed {sd}: storms {len(storms)} | regrets finite and >= 0",
                  all(np.isfinite(v_[:kk]).all() and (v_[:kk] >= -1e-9).all() for d_ in rr.values() for v_ in d_.values()), flush=True)
            break
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + 1000 * origin + int(10 * p + t)
            e = dict(mean_relative_regret={pl: float(d_[pl].mean()) for pl in dq.PLANS},
                     STR_vs_IND=boot_gain(d_["STR"], d_["IND"], bseed), STR_vs_PERM=boot_gain(d_["STR"], d_["PERM"], bseed),
                     STR_vs_SEP=boot_gain(d_["STR"], d_["SEP"], bseed), PERM_vs_IND=boot_gain(d_["PERM"], d_["IND"], bseed))
            m2 = nreg >= 2
            if m2.sum() >= 20:
                e["multi_region"] = dict(STR_vs_IND=boot_gain(d_["STR"][m2], d_["IND"][m2], bseed))
            res[f"p{p:g}_t{t:g}"] = e
        if sd == 0:
            out["p17_vs_realized"] = {f"p{p:g}_t{p:g}": dict(**dq.p17_prediction(W, reg, storms, p), realized=res[f"p{p:g}_t{p:g}"]["STR_vs_IND"])
                                      for p in (4.0, 10.0) if (p, p) in grid}
        out["seeds"][str(sd)] = res
        prim = res[f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]
        print(f"  decision seed {sd} primary: " + json.dumps({k_: [round(100 * x, 2) for x in prim[k_]] for k_ in ("STR_vs_IND", "STR_vs_PERM", "STR_vs_SEP")}), flush=True)
        del W
    return out


def main(smoke=False):
    assert not os.environ.get("AO_EVIDENCE_CACHE"), "evaluation reads sample I from the default cache"
    import joint_flex as jf
    J7 = (jf.ARMS, jf.COMP)
    import joint_holdout as jh
    import joint_traj as jt                                               # sets jf.ARMS / jf.COMP to J10's at import
    J10 = (jt.ARMS, jt.COMP)
    from joint_field import STEPS, fit, pairs, rows
    from joint_gap import B, EVAL, MDRAW, NMIN, SEED
    from joint_struct import PAIR_CAP, T_STEPS, fit_template, implied
    TEST = jh.TEST
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J11)", "train": "sample I 2018-2025 (out-of-fold residuals)",
           "test": "EAGLE-I 2014-2017 (period III, untouched)"}
    for origin in ORIGINS:
        R1 = rows(origin, False); R3 = load_p3(origin, smoke); R1full = R1
        if smoke:
            s1 = np.isin(R1["g"], np.unique(R1["g"])[:600]); R1 = {k: (v[s1] if isinstance(v, np.ndarray) else v) for k, v in R1.items()}
        R, n1 = combine(R1, R3, TEST)
        elig, st, pools, zs, zl = jh.strata_h(R); tr = (R["fold"] < TEST) & elig
        pi, pj, dd = pairs(R, tr); steps, tsteps, fsteps = (30, 30, 40) if smoke else (STEPS["COP"], T_STEPS, jf.F_STEPS)
        cop, _ = fit("COP", zs, pi, pj, dd, None, dict(a=0.2, ell=100.0), steps)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        params = {"COP": cop, "SEP": fit_template("SEP", zl, pi, pj, dd, tsteps), "STR": fit_template("STR", zl, pi, pj, dd, tsteps)}
        params["FLEX"] = jf.fit_flex(zl, pi, pj, dd, fsteps, params["STR"])
        te_rows = int((R["fold"] == TEST).sum())
        print(f"origin {origin}: training rows {n1} | period-III rows {te_rows} | storms {len(np.unique(R3['g']))}", flush=True)
        res_o = dict(fits={k: v for k, v in params.items()}, implied={a: implied(params[a], a) for a in ("SEP", "STR")}, seeds={},
                     own_structure=own_structure(R3, smoke))
        for sd in (0, 1):
            E, te, pos = jh.generate(R, st, pools, params, sd)                       # J4 arms: IND, COP, SEP, STR, PERM
            jf.ARMS, jf.COMP = J7; E7, te7, pos7 = jf.generate(R, st, pools, params, sd)
            E10, te10, pos10, fid = jt.generate(R, st, pools, params, sd)
            assert np.array_equal(te, te7) and np.array_equal(te, te10) and np.array_equal(E["IND"], E7["IND"]) and np.array_equal(E["IND"], E10["IND"])
            if smoke:
                ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("SEP", "STR", "PERM"))   # COP draws its own pool quantiles (J4)
                r = jh.one_lag(R, E, pos, te, 48, SEED, extra=True); o = jh.observed_rise(R, E, pos, te, SEED)
                o2 = observed_rise_ab(R, E, pos, te, SEED, 12, 48, 20, NMIN, MDRAW, EVAL)
                w7 = jf.one_work(R, E7, pos, te, SEED + 7); jf.ARMS, jf.COMP = J10; w10 = jf.one_work(R, E10, pos, te, SEED + 7)
                print(f"  smoke seed {sd}: finite {all(np.isfinite(E[a]).all() for a in jh.ARMS)} | SEP/STR/PERM keep IND's draws {ok}"
                      f" | keys {sorted(r)[:3]} {sorted(o)[:2]} {sorted(o2)} {sorted(w7)} {sorted(w10)} | own fit keys {sorted(res_o['own_structure'])[:3]}", flush=True)
                break
            lags = {f"L{L}": jh.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=(sd == 0)) for L in EVAL}
            jf.ARMS, jf.COMP = J7
            j7 = dict(L48=jf.one_lag(R, E7, pos, te, 48, SEED + 100 * origin + 48), workload=jf.one_work(R, E7, pos, te, SEED + 100 * origin + 7))
            jf.ARMS, jf.COMP = J10
            j10 = dict(L48=jf.one_lag(R, E10, pos, te, 48, SEED + 100 * origin + 48), workload=jf.one_work(R, E10, pos, te, SEED + 100 * origin + 7),
                       fidelity=fid)
            res_o["seeds"][str(sd)] = dict(lags=lags, J7=j7, J10=j10)
            if sd == 0:
                res_o["observed_rise_6_to_48"] = jh.observed_rise(R, E, pos, te, SEED + 100 * origin + 7)
                res_o["observed_rise_12_to_48"] = observed_rise_ab(R, E, pos, te, SEED + 100 * origin + 8, 12, 48, B, NMIN, MDRAW, EVAL)
            print(f"  seed {sd}: " + " | ".join(f"L{L} " + json.dumps({k_: [round(100 * x, 2) for x in lags[f'L{L}']['gains'][k_]]
                                                                       for k_ in ('STR_vs_IND', 'STR_vs_SEP', 'STR_vs_PERM')}) for L in EVAL), flush=True)
            del E, E7, E10
        if not smoke:
            print(f"  observed rise 6 -> 48 h {json.dumps(res_o['observed_rise_6_to_48']['diff'])} | 12 -> 48 h {json.dumps(res_o['observed_rise_12_to_48']['diff'])}", flush=True)
        res_o["decision_D1p"] = decision_p3(origin, R1full, R3, smoke)
        if not smoke:
            out[f"origin_{origin}"] = res_o
        del R, R1, R1full, R3
    if smoke:
        return
    O = {o: out[f"origin_{o}"] for o in ORIGINS}; SD = ("0", "1")
    G = lambda o, sd, L, k: O[o]["seeds"][sd]["lags"][f"L{L}"]["gains"][k]  # noqa: E731
    a_ = all(G(o, sd, L, "STR_vs_IND")[1] > 0 for o in ORIGINS for sd in SD for L in (24, 48))
    b_ = all(G(o, sd, 48, "STR_vs_SEP")[1] > 0 for o in ORIGINS for sd in SD)
    c_ = all(G(o, sd, 48, "STR_vs_PERM")[1] > 0 for o in ORIGINS for sd in SD)
    d_ = all(O[o]["observed_rise_6_to_48"]["diff"][1] > 0 for o in ORIGINS)
    e_ = all(O[o]["seeds"]["0"]["lags"]["L48"]["drop_two_most_influential_storms"][k]["gain"][0] > 0 for o in ORIGINS for k in ("STR_vs_IND", "STR_vs_SEP"))
    g_ = all(O[o]["decision_D1p"]["seeds"][sd]["p10_t5"]["STR_vs_IND"][1] > 0 for o in ORIGINS for sd in SD)
    peak_rise_after_12 = bool(O[0]["observed_rise_12_to_48"]["diff"][1] > 0)
    h_better = {f"origin_{o}": bool(all(O[o]["seeds"][sd]["J7"]["L48"]["gains"]["FLEX_vs_STR2"][1] > 0 for sd in SD)) for o in ORIGINS}
    h_worse = {f"origin_{o}": bool(all(O[o]["seeds"][sd]["J7"]["L48"]["gains"]["FLEX_vs_STR2"][2] < 0 for sd in SD)) for o in ORIGINS}
    i_ = all(O[o]["seeds"][sd]["J10"]["workload"]["gains"]["STROT_vs_IND"][1] > 0 for o in ORIGINS for sd in SD)
    i0 = all(O[0]["seeds"][sd]["J10"]["workload"]["gains"]["STROT_vs_IND"][1] > 0 for sd in SD)
    out["decision"] = {"J11a_beats_independent_24_48h": bool(a_), "J11b_beats_static_template_48h": bool(b_),
                       "J11c_beats_permuted_locations_48h": bool(c_), "J11d_observed_dependence_rises_6_to_48h": bool(d_),
                       "J11e_survives_dropping_two_most_influential_storms": bool(e_), "J11g_decision_regret_lower_p10_t5": bool(g_),
                       "established": bool(a_ and b_ and c_ and d_ and e_ and g_),
                       "J11d2_peak_profile_rises_12_to_48h": peak_rise_after_12,
                       "J11h_free_kernel_better_48h": h_better, "J11h_free_kernel_worse_48h": h_worse,
                       "J11i_trajectory_assignment_beats_independent_workload_both_origins": bool(i_),
                       "J11i_peak_only": bool(i0)}
    OUTJ11.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ11, flush=True)


if __name__ == "__main__":
    cmd = _ARGS[0] if _ARGS else "main"
    {"export": export, "gbm": gbm, "rows": rows_p3, "smoke": lambda: main(smoke=True), "main": main}[cmd]()
