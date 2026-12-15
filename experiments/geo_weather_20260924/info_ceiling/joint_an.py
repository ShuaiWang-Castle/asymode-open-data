"""J26 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): calibrated county margins. Do the joint-scenario conclusions survive when the
residual-pool margin, which misses only on the fast-restoration side in both test periods (TX17), is replaced by an analog margin?
Peak origin, both splits (2023-25 and 2014-17 test storms), both scenario seeds; J21's fitted models and random numbers.
  margins  POOL  the registered residual pool (joint_holdout.generate's IND draws)
           AN    the K = 100 training rows of the split nearest in the four lead host predictions (standardized by the training
                 rows' mean and SD), within the row's burden class; each scenario takes the four lead outcomes of one analog row,
                 chosen by generate's IND uniforms; an analog at full restoration gives exactly zero (K chosen on fold 4 of the
                 2018-22 training period by cross-fitted county CRPS, TX20)
  arms     IND, NFC, NSC, ATC, ATCL with J21's weights (not refitted; TX20: refitting NSC on the analog PIT scores did not help) and
           J21's latent random numbers; under each margin the latent ranks reorder that margin's draws per county and lead
  scores   J21's targets, regions, CRPS, 90% coverage, split-conformal calibrated totals (suffix C) and storm bootstrap
The POOL arms are J21's scenarios (checked: J21's gains reproduce). The latent ranks are saved (uint8) for later decision tests.
  python joint_an.py smoke      40 storms of J4: shapes and checks only, no readings
  python joint_an.py run J4     -> nfc_parts/J26_J4.json (+ J26_J4_s{seed}_ranks.npz)
  python joint_an.py collect    -> results/v1/info_ceiling/joint_an.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from sklearn.neighbors import NearestNeighbors  # noqa: E402
import joint_atc as ja  # noqa: E402
import joint_atc_decision as jx  # noqa: E402
import joint_atc_diag as jd  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
from joint_field import boot_gain, regions  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTA = RES / "joint_an.json"
K_AN = 100
DEP = ("IND", "NFC", "NSC", "ATC", "ATCL")
MARGS = ("POOL", "AN")
PAIRS_RAW = (("NSC", "IND"), ("NSC", "ATC"), ("NSC", "ATCL"), ("NSC", "NFC"), ("ATC", "IND"), ("ATCL", "IND"), ("NFC", "IND"), ("ATCL", "ATC"))
COMP = (*[(f"AN-{a}", f"POOL-{a}") for a in DEP], *[(f"{mg}-{x}", f"{mg}-{y}") for mg in MARGS for x, y in PAIRS_RAW],
        *[(f"AN-{x}C", f"AN-{y}C") for x, y in PAIRS_RAW], ("AN-INDC", "POOL-INDC"), ("AN-NSCC", "POOL-NSCC"))
assert MDRAW <= 256


def analog_sets(R):
    """[rows, K_AN] indices of each test row's analog training rows (same burden class, standardized four-lead host predictions)."""
    fl = R["fold"]; jev = [R["lags"].index(L) for L in EVAL]; P4 = R["pred"][:, jev]; Y4 = R["Y"][:, jev]
    tr = (fl < jh.TEST) & np.isfinite(Y4).all(1); trrows = np.flatnonzero(tr); te = np.flatnonzero(fl == jh.TEST)
    mu, sd = P4[tr].mean(0), P4[tr].std(0); Z = (P4 - mu) / sd; A = np.full((len(R["g"]), K_AN), -1, np.int64)
    for c in np.unique(R["bcls"][te]):
        q = te[R["bcls"][te] == c]; ref = trrows[R["bcls"][trrows] == c]
        assert len(ref) >= K_AN, f"burden class {c} has {len(ref)} training rows"
        _, ix = NearestNeighbors(n_neighbors=K_AN).fit(Z[ref]).kneighbors(Z[q]); A[q] = ref[ix]
    assert (A[te] >= 0).all() and (fl[A[te]] < jh.TEST).all()
    return A, P4, Y4


def an_draws(R, A, P4, Y4, te, pos, sd, storms):
    """Analog residual draws [test rows, MDRAW, 4] (so that pred + draw is the analog's outcome; zero outcomes exactly zero)."""
    out = np.zeros((len(te), MDRAW, len(EVAL)), np.float32); base = SEED + sd
    for s in storms:
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]
        U = ndtr(np.random.default_rng([base, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)))      # generate's IND uniforms
        j = A[m][np.arange(len(m))[:, None], np.minimum((U * K_AN).astype(np.int64), K_AN - 1)]; Yj = Y4[j]
        out[p_] = np.where(Yj <= 0, -P4[m][:, None, :] - 1e-3, Yj - P4[m][:, None, :]).astype(np.float32)
    return out


def rpit(S, y, rng):
    return (S < y[:, None]).mean(1) + (S == y[:, None]).mean(1) * rng.random(len(y))


def run(split, smoke):
    R, st, pools, fits, Xn, X, models = jx.load_models(split, False)
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = analog_sets(R)
    j21 = json.loads((jn.PARTS / f"J21_{split}.json").read_text())
    out = dict(split=split, origin=0, k_analog=K_AN, seeds={})
    for sd in jd.SEEDS:
        E0, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd; storms_te = np.unique(R["g"][te])
        use = storms_te[:40] if smoke else storms_te
        EAN = an_draws(R, A, P4, Y4, te, pos, sd, use); E = {"POOL-IND": E0["IND"], "AN-IND": EAN}; del E0
        for a in models:
            E[f"POOL-{a}"] = np.empty_like(EAN); E[f"AN-{a}"] = np.empty_like(EAN)
        ranks = {a: np.zeros((len(te), MDRAW, len(EVAL)), np.uint8) for a in models}
        for s in use:
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; key = int(s) % (2 ** 31)
            sp, sa = np.sort(E["POOL-IND"][p_], axis=1), np.sort(EAN[p_], axis=1)
            for a, mdl in models.items():
                lat = ja.atc_latents(mdl, Xn, R, m, [base, key, 11]) if a in ("ATC", "ATCL") else jn.latents(mdl, X, R, m, [base, key, 7])
                rk = np.argsort(np.argsort(lat, axis=1), axis=1); ranks[a][p_] = rk.astype(np.uint8)
                E[f"POOL-{a}"][p_] = np.take_along_axis(sp, rk, axis=1); E[f"AN-{a}"][p_] = np.take_along_axis(sa, rk, axis=1)
        if smoke:
            te = te[np.isin(R["g"][te], use)]; pt = pos[te]
            keep = all(np.array_equal(np.sort(E[f"{mg}-{a}"][pt], axis=1), np.sort(E[f"{mg}-IND"][pt], axis=1)) for mg in MARGS for a in models)
            jev = [R["lags"].index(L) for L in EVAL]; S_an = np.clip(R["pred"][te][:, jev][:, None, :] + EAN[pt].astype(np.float64), 0, 1.5)
            m0 = np.flatnonzero(R["g"] == use[0]); U0 = ndtr(np.random.default_rng([base, int(use[0]) % (2 ** 31)]).standard_normal((len(m0), MDRAW)))
            j0 = A[m0][np.arange(len(m0))[:, None], np.minimum((U0 * K_AN).astype(np.int64), K_AN - 1)]
            S0 = np.clip(R["pred"][m0][:, jev][:, None, :] + EAN[pos[m0]].astype(np.float64), 0, 1.5)
            print(f"  smoke {split} seed {sd}: rows {len(te)} | finite {all(np.isfinite(E[a][pt]).all() for a in E)} | arms keep their margin's "
                  f"draws {keep} | AN scenarios in [0, 1.5] {bool((S_an >= 0).all() and (S_an <= 1.5).all())} | AN outcomes are analog outcomes "
                  f"{bool(np.allclose(S0, Y4[j0], atol=1e-5) and np.array_equal(S0 == 0, Y4[j0] <= 0))} | ranks max {max(int(r[pt].max()) for r in ranks.values())}", flush=True)
            continue
        np.savez(jn.PARTS / f"J26_{split}_s{sd}_ranks.npz", te=te, **ranks)
        cnt = dict(zip(*np.unique(R["g"][te], return_counts=True))); res = {}; rep = 0.0; cal_all = True
        for L in (*EVAL, "w"):
            rs = SEED + (7 if L == "w" else L); v, y, Sf, st0 = jd.target(R, E, pos, te, L)
            members, r_storm, _, _ = regions(R, v, np.random.default_rng(rs)); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
            TY = np.array([y[mm].sum() for mm in members]); T0 = np.maximum(np.array([st0[mm].sum() for mm in members]), 1.0)
            SS = {a: Sf(a) for a in E}; TS = {a: np.array([SS[a][mm].sum(0) for mm in members]) for a in E}
            cpit = {mg: rpit(SS[f"{mg}-IND"], y, np.random.default_rng(SEED + 41)) for mg in MARGS}
            rpt = {a: rpit(T, TY, np.random.default_rng(SEED + 43)) for a, T in TS.items()}; del SS
            TC, facs, cal_ok = jd.calibrate(TS, TY, r_storm, members, [SEED, 21, sd]); cal_all &= cal_ok
            allT = {**TS, **TC}; rc = {a: np.bincount(bi, crps(T, TY) / T0, minlength=len(bs)) for a, T in allT.items()}
            gains = {f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], np.random.default_rng(rs + 2)) for x, y_ in COMP}
            ref = j21["seeds"][str(sd)]["workload" if L == "w" else f"L{L}"]["gains"]
            for c, rv in ref.items():
                x, y_ = c.split("_vs_")
                if x in DEP and y_ in DEP and x[-1] != "C" and y_[-1] != "C":
                    g = boot_gain(rc[f"POOL-{x}"], rc[f"POOL-{y_}"], np.random.default_rng(rs + 2)); rep = max(rep, max(abs(a_ - b_) for a_, b_ in zip(g, rv)))
            e = dict(regions=len(members), storms=len(bs), coverage90={a: float(cover(T, TY)[0].mean()) for a, T in allT.items()},
                     rcrps={a: float(v_.sum() / len(members)) for a, v_ in rc.items()}, gains=gains, conformal_factors=facs,
                     county_pit={mg: dict(below05=float(np.mean(p < .05)), above95=float(np.mean(p > .95)), median=float(np.median(p))) for mg, p in cpit.items()},
                     regional_pit={a: dict(below05=float(np.mean(p < .05)), above95=float(np.mean(p > .95))) for a, p in rpt.items()})
            if L in (48, "w"):
                size_of = np.array([cnt[s_] for s_ in bs])
                e["by_storm_size"] = {f"{x}_vs_{y_}": jd.by_size(rc, bs, size_of, x, y_, rs + 5) for x, y_ in (("AN-NSC", "AN-ATC"), ("POOL-NSC", "POOL-ATC"))}
            res["workload" if L == "w" else f"L{L}"] = e
        res["reproduces_J21"] = rep; res["calibration_ok"] = bool(cal_all); out["seeds"][str(sd)] = res
        w, l48 = res["workload"]["gains"], res["L48"]["gains"]
        sel = ("AN-IND_vs_POOL-IND", "AN-NSC_vs_AN-IND", "AN-NSC_vs_AN-ATC", "POOL-NSC_vs_POOL-ATC", "AN-NSC_vs_AN-ATCL", "AN-NSC_vs_AN-NFC", "AN-NSCC_vs_AN-ATCC")
        print(f"  {split} seed {sd}: reproduces J21 {rep:.1e} | calibration ok {cal_all} | work " + json.dumps({c: [round(100 * x, 2) for x in w[c]] for c in sel})
              + " | L48 " + json.dumps({c: [round(100 * x, 2) for x in l48[c]] for c in sel}), flush=True)
        del E, EAN
    if not smoke:
        (jn.PARTS / f"J26_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    parts = {sp: json.loads((jn.PARTS / f"J26_{sp}.json").read_text()) for sp in jd.SPLITS}; S = [str(s) for s in jd.SEEDS]

    def G(sp, sd, c, L):
        return parts[sp]["seeds"][sd]["workload" if L == "w" else f"L{L}"]["gains"][c]
    dec = {"reproduces_J21": all(parts[sp]["seeds"][sd]["reproduces_J21"] < 1e-6 for sp in jd.SPLITS for sd in S),
           "J26a_AN_margin_better_48h": {sp: all(G(sp, sd, "AN-IND_vs_POOL-IND", 48)[1] > 0 for sd in S) for sp in jd.SPLITS},
           "J26b_NSC_better_than_IND_under_AN_workload": {sp: all(G(sp, sd, "AN-NSC_vs_AN-IND", "w")[1] > 0 for sd in S) for sp in jd.SPLITS},
           "J26c_NSC_noninferior_to_ATC_under_AN": {sp: all(G(sp, sd, "AN-NSC_vs_AN-ATC", 48)[1] > ja.MARGIN_L and G(sp, sd, "AN-NSC_vs_AN-ATC", "w")[1] > ja.MARGIN_W
                                                            for sd in S) for sp in jd.SPLITS}}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J26)", "k_analog": K_AN, "margins": dict(lags=ja.MARGIN_L, workload=ja.MARGIN_W),
           **parts, "decision": dec}
    OUTA.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTA, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        run("J4", True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
