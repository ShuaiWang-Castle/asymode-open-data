"""J28 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): the third held-out period, 2018-2022. Every fitted part is refitted on 2014-2017
and 2023-2025 only and scored on the 2018-2022 storms at the peak origin:
  host         LightGBM-L1 per lead with J4's settings (joint_holdout_gbm.fit_predict): 5-fold storm-grouped out-of-fold predictions on
               the training years, the all-training-years model on the test years
  margins      J4's residual pools (POOL) and J26's analog sets (AN, K = 100), both from the training rows
  templates    COP / SEP / STR as J4 (joint_holdout.main)
  copulas      NFC (M1's grid and protocol), NSC (J13's), ATC (J19's): selection on validation fold 4, then refit on all training rows
Readings: J26's regional scores and J27's pre-positioning LP (primary setting p = 10, t = 5) for POOL and AN margins with the plans IND,
STR, NFC, NSC, ATC and CONF; decisions are scored by cost-weighted (pooled) regret, sum over storms of (cost - oracle) / sum of oracle
(TX24), and by J27's per-storm relative regret.
  python joint_p2.py gbm [smoke]      host predictions, no torch          -> evidence_cache/joint_p2_gbm_o0[_smoke].npz
  python joint_p2.py fitk [smoke]     templates, NFC and NSC (torch)       -> nfc_parts/J28_fitk[_smoke].json, J28_modelsk[_smoke].pt
  python joint_p2.py fita [smoke]     ATC (torch)                          -> nfc_parts/J28_fita[_smoke].json, J28_modelsa[_smoke].pt
  python joint_p2.py run [smoke]      readings, two seeds                  -> nfc_parts/J28.json   (smoke: checks only, no readings)
  python joint_p2.py collect          decisions                            -> results/v1/info_ceiling/joint_p2.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_holdout as jh  # noqa: E402
from joint_decision import C_STAGE, PRIMARY, realized, solve  # noqa: E402
from joint_decision import boot_gain as boot_seed  # noqa: E402  (integer seed, as TX24; joint_field.boot_gain takes a Generator)
from joint_field import STEPS, boot_gain, fit, pairs, regions  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template  # noqa: E402
from restoration_curves import CACHE_DIR, RES  # noqa: E402

LAST_TEST, JLAGS = 2022, (6, 12, 24, 48)
OUTG = lambda smoke=False: CACHE_DIR / f"joint_p2_gbm_o0{'_smoke' if smoke else ''}.npz"  # noqa: E731
OUTP = RES / "joint_p2.json"
SEEDS, MARGS, DEP = (0, 1), ("POOL", "AN"), ("STR", "NFC", "NSC", "ATC")
CRPS_COMP = (("AN-IND", "POOL-IND"), ("AN-NSC", "AN-IND"), ("AN-ATC", "AN-IND"), ("AN-NFC", "AN-IND"), ("AN-STR", "AN-IND"), ("AN-NSC", "AN-ATC"),
             ("AN-NSC", "AN-NFC"), ("AN-INDC", "AN-IND"), ("POOL-NSC", "POOL-IND"), ("AN-NSC", "POOL-NSC"))
DEC_COMP = (("AN-NSC", "AN-IND"), ("AN-ATC", "AN-IND"), ("AN-NFC", "AN-IND"), ("AN-STR", "AN-IND"), ("AN-CONF", "AN-IND"), ("AN-NSC", "AN-CONF"),
            ("AN-ATC", "AN-CONF"), ("AN-NSC", "AN-ATC"), ("AN-NSC", "AN-STR"), ("AN-IND", "POOL-IND"), ("AN-NSC", "POOL-NSC"), ("POOL-NSC", "POOL-IND"))
PLANS = tuple(f"{mg}-{a}" for mg in MARGS for a in ("IND", *DEP, "CONF"))


def sfx(smoke):
    return "_smoke" if smoke else ""


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ------------------------------------------------------------------------------------------------ stage 1: host (no torch)
def gbm(smoke):
    from cohort_kernel import data
    from joint_holdout_gbm import fit_predict
    from joint_period3 import P3
    from restoration_curves import folds
    rounds = 20 if smoke else 400
    D, g1, Y1, M1, X1, lags, *_ = data(0, False); X1 = np.nan_to_num(X1.astype(float), nan=-9.0); y1 = D.year.to_numpy()
    z = np.load(P3 / "j11_design_o0.npz"); assert list(z["lags"]) == list(lags) and z["X"].shape[1] == X1.shape[1]
    off = int(g1.max()) + 1; n1 = len(g1)
    X, Y, M = np.vstack([X1, z["X"]]), np.vstack([Y1, z["Y"]]), np.vstack([M1, z["M"]]); g = np.r_[g1, z["g"] + off]; yr = np.r_[y1, z["year"]]
    test = (np.arange(len(g)) < n1) & (yr <= LAST_TEST); sel = np.arange(len(g))
    assert set(np.unique(g[test])).isdisjoint(np.unique(g[~test])), "a storm spans the split"
    if smoke:
        i1 = np.arange(len(g)) < n1                                   # 150 test storms; 75 training storms from each training period
        sel = np.flatnonzero(np.isin(g, np.r_[np.unique(g[test])[:150], np.unique(g[~test & i1])[:75], np.unique(g[~i1])[:75]]))
        X, Y, M, g, yr, test = X[sel], Y[sel], M[sel], g[sel], yr[sel], test[sel]
    cols = [list(lags).index(L) for L in JLAGS]; trn, tst = np.flatnonzero(~test), np.flatnonzero(test)
    pred = np.full(Y.shape, np.nan); fold = np.full(len(g), -1)
    for f, (a, b) in enumerate(folds(g[trn])):
        pred[trn[b]] = fit_predict(X, Y, M, trn[a], trn[b], cols, rounds); fold[trn[b]] = f
        print(f"J28 host: training fold {f + 1} done", flush=True)
    pred[tst] = fit_predict(X, Y, M, trn, tst, cols, rounds); fold[tst] = jh.TEST
    assert (fold >= 0).all() and np.isfinite(pred[:, cols]).all()
    np.savez(OUTG(smoke), pred=pred, fold=fold, g=g, year=yr, sel=sel, lags=np.array(lags))
    print(f"J28 host: rows {len(g)} | training {len(trn)} rows ({len(np.unique(g[trn]))} storms, years {sorted(set(yr[trn].tolist()))}) | test {len(tst)} rows "
          f"({len(np.unique(g[tst]))} storms, years {sorted(set(yr[tst].tolist()))}) -> {OUTG(smoke).name}", flush=True)


# ------------------------------------------------------------------------------------------------ rows (torch side, no LightGBM)
def rows_p2(smoke):
    from joint_field import rows
    from joint_period3 import combine, load_p3
    R, n1 = combine(rows(0, False), load_p3(0, False), jh.TEST)
    z = np.load(OUTG(smoke)); sel = z["sel"]
    if smoke:
        R = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
    assert np.array_equal(R["g"], z["g"]) and z["pred"].shape == R["Y"].shape and list(z["lags"]) == R["lags"]
    R["pred"], R["fold"] = z["pred"], z["fold"]
    jev = [R["lags"].index(L) for L in EVAL]; assert np.isfinite(R["pred"][:, jev]).all()
    return R


def setup(smoke):
    import torch
    torch.set_num_threads(2)
    import joint_nfc as jn
    R = rows_p2(smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    return R, fl, elig, st, pools, zs, zl, tr, Xn, X, zt


# ------------------------------------------------------------------------------------------------ stage 2a: templates, NFC, NSC
def fitk(smoke):
    import torch
    import joint_nfc as jn
    import joint_nsc as js
    R, fl, elig, st, pools, zs, zl, tr, Xn, X, zt = setup(smoke)
    pi, pj, dd = pairs(R, tr); steps = 30 if smoke else STEPS["COP"]; tsteps = 30 if smoke else T_STEPS
    cop, _ = fit("COP", zs, pi, pj, dd, None, dict(a=0.2, ell=100.0), steps)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    assert np.isfinite(zl[pi]).all() and np.isfinite(zl[pj]).all() and (fl[pi] == fl[pj]).all()
    fits = {"COP": cop, "SEP": fit_template("SEP", zl, pi, pj, dd, tsteps), "STR": fit_template("STR", zl, pi, pj, dd, tsteps)}
    print(f"J28 templates: COP {jsonable(cop)} | STR {jsonable(fits['STR'])}", flush=True)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == jn.VAL_FOLD, fl[pi] == jn.VAL_FOLD
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zl.copy(); z03[fl == jn.VAL_FOLD] = np.nan
    str03 = fit_template("STR", z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), tsteps)
    makers = {"NFC": (jn.GRIDS["NFC"], lambda cfg, c, p0: jn.make_model(X.shape[1], cfg, jn.start(cfg, p0, c))),
              "NSC": (js.GRIDS["NSC"], lambda cfg, c, p0: js.make_nsc(X.shape[1], cfg, p0))}
    sel, models = {}, {}
    for arm, (grid, mk) in makers.items():
        rec = []
        for c, cfg in enumerate(grid[:1] if smoke else grid):
            h = jn.train(mk(cfg, c, str03), X, zt, *tr_set, cfg, 30 if smoke else jn.STEPS_MAX, val=va_set, seed=c)
            rec.append(dict(cfg=cfg, best_val=float(h["best_val"]), best_step=int(h["best_step"])))
            print(f"J28 {arm} {cfg}: stopped at {h['best_step']}", flush=True)
        bi = min(range(len(rec)), key=lambda i: rec[i]["best_val"]); cfg = rec[bi]["cfg"]
        m = mk(cfg, bi, fits["STR"]); jn.train(m, X, zt, *full, cfg, 10 if smoke else rec[bi]["best_step"], val=None, seed=100 + bi); m.eval()
        models[arm] = m; sel[arm] = dict(chosen=bi, configs=rec)
    torch.save({a: m.state_dict() for a, m in models.items()}, jn.PARTS / f"J28_modelsk{sfx(smoke)}.pt")
    (jn.PARTS / f"J28_fitk{sfx(smoke)}.json").write_text(json.dumps(jsonable(dict(
        fits=fits, str03=str03, selection=sel, training_rows=len(rw), pairs=len(pi), test_rows=int((fl == jh.TEST).sum()),
        test_storms=len(np.unique(R["g"][fl == jh.TEST])), training_storms=len(np.unique(R["g"][tr])))), indent=1))
    print(f"J28 fitk done: training rows {len(rw)} | pairs {len(pi)}", flush=True)


# ------------------------------------------------------------------------------------------------ stage 2b: ATC
def fita(smoke):
    import torch
    import joint_atc as ja
    import joint_nfc as jn
    R, fl, elig, st, pools, zs, zl, tr, Xn, X, zt = setup(smoke)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1))
    it_tr = ja.storm_items(R, Xn, zl, rw[fl[rw] != jn.VAL_FOLD]); it_va = ja.storm_items(R, Xn, zl, rw[fl[rw] == jn.VAL_FOLD]); it_all = ja.storm_items(R, Xn, zl, rw)
    rec = []
    for c, cfg in enumerate(ja.GRID[:1] if smoke else ja.GRID):
        torch.manual_seed(SEED + 2000 + c)
        h = ja.train_atc(ja.make_atc(Xn.shape[1], cfg), it_tr, 2 if smoke else ja.EPOCHS, val_items=it_va, seed=c)
        rec.append(dict(cfg=cfg, best_val=float(h["best_val"]), best_epoch=int(h["best_epoch"])))
        print(f"J28 ATC {cfg}: best epoch {h['best_epoch']}", flush=True)
    bi = min(range(len(rec)), key=lambda i: rec[i]["best_val"]); cfg = rec[bi]["cfg"]
    torch.manual_seed(SEED + 2100); atc = ja.make_atc(Xn.shape[1], cfg)
    ja.train_atc(atc, it_all, 1 if smoke else max(1, rec[bi]["best_epoch"]), val_items=None, seed=100 + bi); atc.eval()
    torch.save({"ATC": atc.state_dict()}, jn.PARTS / f"J28_modelsa{sfx(smoke)}.pt")
    (jn.PARTS / f"J28_fita{sfx(smoke)}.json").write_text(json.dumps(jsonable(dict(selection=dict(chosen=bi, configs=rec))), indent=1))
    print("J28 fita done", flush=True)


def load(smoke):
    import torch
    import joint_atc as ja
    import joint_nfc as jn
    import joint_nsc as js
    R, fl, elig, st, pools, zs, zl, tr, Xn, X, zt = setup(smoke)
    K = json.loads((jn.PARTS / f"J28_fitk{sfx(smoke)}.json").read_text()); A_ = json.loads((jn.PARTS / f"J28_fita{sfx(smoke)}.json").read_text())
    fits = K["fits"]; s = K["selection"]; Wk = torch.load(jn.PARTS / f"J28_modelsk{sfx(smoke)}.pt"); Wa = torch.load(jn.PARTS / f"J28_modelsa{sfx(smoke)}.pt")
    i_f, i_n, i_a = s["NFC"]["chosen"], s["NSC"]["chosen"], A_["selection"]["chosen"]
    cg, cn, ca = s["NFC"]["configs"][i_f]["cfg"], s["NSC"]["configs"][i_n]["cfg"], A_["selection"]["configs"][i_a]["cfg"]
    models = {"NFC": jn.make_model(X.shape[1], cg, jn.start(cg, fits["STR"], i_f)), "NSC": js.make_nsc(X.shape[1], cn, fits["STR"]), "ATC": ja.make_atc(Xn.shape[1], ca)}
    for a, m in models.items():
        m.load_state_dict((Wa if a == "ATC" else Wk)[a]); m.eval()
    return R, st, pools, fits, Xn, X, models, K, A_


# ------------------------------------------------------------------------------------------------ stage 3: readings
def run(smoke):
    from scipy.special import ndtr
    import joint_an as jan
    import joint_an_decision as jxa
    import joint_atc as ja
    import joint_atc_diag as jd
    import joint_nfc as jn
    R, st, pools, fits, Xn, X, models, K, A_ = load(smoke)
    if smoke:
        jan.K_AN = 2                                                  # the smoke training set has 2 rows in one burden class
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = jan.analog_sets(R); p, t = PRIMARY
    out = dict(origin=0, k_analog=jan.K_AN, train_years="2014-2017, 2023-2025", test_years="2018-2022", fits=fits,
               selection=dict(NFC=K["selection"]["NFC"], NSC=K["selection"]["NSC"], ATC=A_["selection"]), seeds={})
    for sd in SEEDS:
        E0, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd; storms_te = np.unique(R["g"][te])
        use = storms_te[:30] if smoke else storms_te
        EAN = jan.an_draws(R, A, P4, Y4, te, pos, sd, use); rS = jxa.str_ranks(R, params, sd, use, te, pos)
        E = {"POOL-IND": E0["IND"], "AN-IND": EAN}
        for a in DEP:
            E[f"POOL-{a}"] = np.zeros_like(EAN); E[f"AN-{a}"] = np.zeros_like(EAN)
        for s in use:
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; key = int(s) % (2 ** 31)
            sp, sa = np.sort(E["POOL-IND"][p_], axis=1), np.sort(EAN[p_], axis=1)
            for a in DEP:
                if a == "STR":
                    rk = rS[p_].astype(np.int64)
                else:
                    lat = ja.atc_latents(models[a], Xn, R, m, [base, key, 11]) if a == "ATC" else jn.latents(models[a], X, R, m, [base, key, 7])
                    rk = np.argsort(np.argsort(lat, axis=1), axis=1)
                E[f"POOL-{a}"][p_] = np.take_along_axis(sp, rk, axis=1); E[f"AN-{a}"][p_] = np.take_along_axis(sa, rk, axis=1)
        if smoke:
            tu = te[np.isin(R["g"][te], use)]; pt = pos[tu]; jev = [R["lags"].index(L) for L in EVAL]
            keep = all(np.array_equal(np.sort(E[f"{mg}-{a}"][pt], axis=1), np.sort(E[f"{mg}-IND"][pt], axis=1)) for mg in MARGS for a in DEP)
            str_ok = np.array_equal(E["POOL-STR"][pt], E0["STR"][pt])
            m0 = np.flatnonzero(R["g"] == use[0]); U0 = ndtr(np.random.default_rng([base, int(use[0]) % (2 ** 31)]).standard_normal((len(m0), MDRAW)))
            j0 = A[m0][np.arange(len(m0))[:, None], np.minimum((U0 * jan.K_AN).astype(np.int64), jan.K_AN - 1)]
            S0 = np.clip(R["pred"][m0][:, jev][:, None, :] + EAN[pos[m0]].astype(np.float64), 0, 1.5)
            print(f"  smoke J28 seed {sd}: test rows {len(tu)} | finite {all(np.isfinite(E[a][pt]).all() for a in E)} | arms keep their margin's draws {keep} | "
                  f"POOL-STR = generate's STR {str_ok} | AN outcomes are analog outcomes {bool(np.allclose(S0, Y4[j0], atol=1e-5))} | "
                  f"analogs from training years only {bool((R['fold'][A[te]] < jh.TEST).all())}", flush=True)
            te = tu
        del E0
        res = {}
        for L in (24, 48, "w"):
            rs = SEED + (7 if L == "w" else L); v, y, Sf, st0 = jd.target(R, E, pos, te, L)
            members, r_storm, _, _ = regions(R, v, np.random.default_rng(rs)); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
            TY = np.array([y[mm].sum() for mm in members]); T0 = np.maximum(np.array([st0[mm].sum() for mm in members]), 1.0)
            SS = {a: Sf(a) for a in E}; TS = {a: np.array([SS[a][mm].sum(0) for mm in members]) for a in E}
            cpit = {mg: jan.rpit(SS[f"{mg}-IND"], y, np.random.default_rng(SEED + 41)) for mg in MARGS}; del SS
            TC, facs, cal_ok = jd.calibrate({a: TS[a] for a in ("POOL-IND", "AN-IND")}, TY, r_storm, members, [SEED, 21, sd]); allT = {**TS, **TC}
            rpt = {a: jan.rpit(T, TY, np.random.default_rng(SEED + 43)) for a, T in allT.items()}
            if smoke:
                print(f"  smoke J28 seed {sd} target {L}: regions {len(members)} | storms {len(bs)} | finite totals {all(np.isfinite(T).all() for T in allT.values())} "
                      f"| calibration ok {cal_ok}", flush=True)
            else:
                rc = {a: np.bincount(bi, crps(T, TY) / T0, minlength=len(bs)) for a, T in allT.items()}
                res["workload" if L == "w" else f"L{L}"] = dict(
                    regions=len(members), storms=len(bs), gains={f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], np.random.default_rng(rs + 2)) for x, y_ in CRPS_COMP},
                    rcrps={a: float(v_.sum() / len(members)) for a, v_ in rc.items()}, coverage90={a: float(cover(T, TY)[0].mean()) for a, T in allT.items()},
                    county_pit={mg: dict(below05=float(np.mean(q < .05)), above95=float(np.mean(q > .95))) for mg, q in cpit.items()},
                    regional_pit={a: dict(below05=float(np.mean(q < .05)), above95=float(np.mean(q > .95))) for a, q in rpt.items()})
            if L != "w":
                continue
            plans = {pl: allT[pl.replace("CONF", "INDC")] for pl in PLANS}
            storms = sorted(set(r_storm.tolist())); reg = {s: np.flatnonzero(r_storm == s) for s in storms}
            orc = np.array([C_STAGE * TY[reg[s]].sum() for s in storms])
            absr = {pl: np.array([realized(solve(T[reg[s]], p, t), TY[reg[s]], p, t) for s in storms]) - orc for pl, T in plans.items()}
            rel = {pl: r / orc for pl, r in absr.items()}
            if smoke:
                print(f"  smoke J28 seed {sd}: decision storms {len(storms)} | regrets finite {all(np.isfinite(r).all() for r in absr.values())} | "
                      f"CONF differs from IND {not np.allclose(plans['AN-CONF'], plans['AN-IND'])} | AN totals differ from POOL {not np.allclose(plans['AN-IND'], plans['POOL-IND'])}", flush=True)
                continue
            o = np.argsort(-orc); terc = np.digitize(orc, np.quantile(orc, [1 / 3, 2 / 3]))
            res["decision"] = dict(
                storms=len(storms), share_of_oracle_top={k: float(orc[o[:k]].sum() / orc.sum()) for k in (1, 3, 10, 50)},
                pooled_regret={pl: float(r.sum() / orc.sum()) for pl, r in absr.items()}, mean_relative_regret={pl: float(r.mean()) for pl, r in rel.items()},
                pooled_gain={f"{x}_vs_{y_}": boot_seed(absr[x], absr[y_], SEED + 31) for x, y_ in DEC_COMP},
                relative_gain={f"{x}_vs_{y_}": boot_seed(rel[x], rel[y_], SEED + int(10 * p + t)) for x, y_ in DEC_COMP},
                pooled_gain_without_top={f"{x}_vs_{y_}": {k: float(1 - np.delete(absr[x], o[:k]).sum() / np.delete(absr[y_], o[:k]).sum()) for k in (1, 3, 10)}
                                         for x, y_ in DEC_COMP},
                relative_gain_by_size_tercile={f"{x}_vs_{y_}": [boot_seed(rel[x][terc == q], rel[y_][terc == q], SEED + 32 + q) for q in range(3)] for x, y_ in DEC_COMP},
                share_of_difference_top={f"{x}_vs_{y_}": {k: float((absr[y_] - absr[x])[o[:k]].sum() / (absr[y_] - absr[x]).sum()) for k in (1, 3, 10)} for x, y_ in DEC_COMP})
        if smoke:
            continue
        out["seeds"][str(sd)] = res
        f = lambda g: f"{100 * g[0]:+.2f} [{100 * g[1]:+.2f}, {100 * g[2]:+.2f}]"  # noqa: E731
        d_ = res["decision"]
        print(f"  J28 seed {sd}: CRPS 48 h AN-IND vs POOL-IND {f(res['L48']['gains']['AN-IND_vs_POOL-IND'])} | workload AN-NSC vs AN-IND "
              f"{f(res['workload']['gains']['AN-NSC_vs_AN-IND'])} | pooled regret AN-NSC vs AN-IND {f(d_['pooled_gain']['AN-NSC_vs_AN-IND'])}, AN-ATC vs AN-IND "
              f"{f(d_['pooled_gain']['AN-ATC_vs_AN-IND'])} | storms {d_['storms']}", flush=True)
        del E, EAN
    if not smoke:
        (jn.PARTS / "J28.json").write_text(json.dumps(jsonable(out), indent=1))
    return out


def collect():
    import joint_nfc as jn
    d = json.loads((jn.PARTS / "J28.json").read_text()); S = [str(s) for s in SEEDS]
    G = lambda sd, blk, kind, c: d["seeds"][sd][blk][kind][c]  # noqa: E731
    dec = {"J28a_pooled_regret_AN_NSC_beats_AN_IND": all(G(sd, "decision", "pooled_gain", "AN-NSC_vs_AN-IND")[1] > 0 for sd in S),
           "J28b_pooled_regret_AN_ATC_beats_AN_IND": all(G(sd, "decision", "pooled_gain", "AN-ATC_vs_AN-IND")[1] > 0 for sd in S),
           "J28c_crps48_AN_beats_POOL": all(G(sd, "L48", "gains", "AN-IND_vs_POOL-IND")[1] > 0 for sd in S),
           "J28d_crps_workload_AN_NSC_beats_AN_IND": all(G(sd, "workload", "gains", "AN-NSC_vs_AN-IND")[1] > 0 for sd in S)}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J28)", "primary": f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}", **d, "decision": dec}
    OUTP.write_text(json.dumps(jsonable(out), indent=1)); print("decision", json.dumps(dec), "->", OUTP, flush=True)


if __name__ == "__main__":
    stage, smoke = (_ARGS[0] if _ARGS else ""), ("smoke" in _ARGS)
    {"gbm": lambda: gbm(smoke), "fitk": lambda: fitk(smoke), "fita": lambda: fita(smoke), "run": lambda: run(smoke), "collect": collect}[stage]()
