"""J14 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): data efficiency of the dependence models at the peak origin on both held-out
periods. The training storms are subsampled (fractions 1/32, 1/8, 1/2; two random subsamples each; whole storms, folds kept); the
marginals and IND's residual pools stay those of J4 / J11 (full training data), so only the dependence model sees less data.
On each subsample:
  STR    fitted by joint_struct's composite likelihood (J4's procedure)
  STRB   fitted by J6's procedure
  NFC    M1's configuration selected for the split (generic start), NFCS M1's NFCS configuration (STR start), NSC J13's
         configuration (STR start): each trained on the subsample's folds 0-3 with early stopping on its fold 4 (M1's protocol:
         validation every 50 steps, patience 400, at most 2000 steps), then refitted on the whole subsample for the selected steps;
         starts from STR fitted on folds 0-3 for the selection and on the whole subsample for the refit; features standardized on
         the subsample
Scenarios: test storms of J4 / J11, scenario seed 0, random numbers as J4 / J12 / J13 (IND from joint_holdout.generate with the
subsample's STR fit; STRB's slope from key 7; learned latents from key 7).
  python joint_lc.py smoke              tiny subsample, few steps: shapes and checks only, no readings
  python joint_lc.py run J4 8 0         split, 1/fraction, replicate -> nfc_parts/J14_J4_f8_r0.json
  python joint_lc.py collect            -> results/v1/info_ceiling/joint_lc.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_endog import fit_endog  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTL = RES / "joint_lc.json"
ARMS = ("IND", "STR", "STRB", "NFC", "NFCS", "NSC")
COMP = (("NSC", "NFC"), ("NSC", "NFCS"), ("NSC", "STR"), ("NFC", "STR"), ("NFCS", "STR"), ("STRB", "STR"), ("NSC", "STRB"),
        ("NSC", "IND"), ("NFC", "IND"), ("NFCS", "IND"), ("STR", "IND"), ("STRB", "IND"))
SPLITS, INV_FRACS, REPS, SD, ORIGIN = ("J4", "J11"), (32, 8, 2), (0, 1), 0, 0
MARGIN_W = -0.005


def subsample(R, inv, rep):
    """Whole training storms, a random 1/inv of them (folds kept)."""
    g, fl = R["g"], R["fold"]; st = np.unique(g[fl < jh.TEST])
    pick = np.sort(np.random.default_rng([SEED, 1400, inv, rep]).choice(st, max(10, int(round(len(st) / inv))), replace=False))
    return np.isin(g, pick) & (fl < jh.TEST), len(pick)


def capped_pairs(R, mask):
    pi, pj, dd = pairs(R, mask)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    return pi, pj, dd


def configs(split, smoke):
    """(builder name, configuration, index) per learned arm: M1's selections for NFC / NFCS, J13's for NSC (peak origin)."""
    if smoke:
        return {"NFC": (jn.GRIDS["NFC"][0], 0), "NFCS": (jn.GRIDS["NFCS"][0], 0), "NSC": (js.GRIDS["NSC"][0], 0)}
    m1 = json.loads((jn.PARTS / f"{split}_o{ORIGIN}.json").read_text()); j13 = json.loads((jn.PARTS / f"J13_{split}_o{ORIGIN}.json").read_text())
    out = {}
    for arm, src in (("NFC", m1), ("NFCS", m1), ("NSC", j13)):
        cf = src["selection"][arm]["configs"]; i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); out[arm] = (cf[i_]["cfg"], i_)
    return out


def build(arm, d, cfg, p_str, i_):
    return js.make_nsc(d, cfg, p_str) if arm == "NSC" else jn.make_model(d, cfg, jn.start(cfg, p_str, i_))


def run(split, inv, rep, smoke):
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, ORIGIN, smoke); fl = R["fold"]; TEST = jh.TEST
    elig, st, pools, zs, zl = jh.strata_h(R)
    sub, nst = subsample(R, inv, rep); sub &= elig
    pi, pj, dd = capped_pairs(R, sub); zsub = zl.copy(); zsub[~sub] = np.nan
    fits, _ = jn.stored(split, ORIGIN); steps_t = 30 if smoke else T_STEPS
    p_str = fit_template("STR", zsub, pi, pj, dd, steps_t); p_strb = fit_endog(zsub, b, pi, pj, dd, steps_t)
    X = torch.as_tensor(jn.features(R, sub)); zt = torch.as_tensor(np.nan_to_num(zsub), dtype=torch.float32)
    rw = np.flatnonzero(sub & np.isfinite(zsub).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == jn.VAL_FOLD, fl[pi] == jn.VAL_FOLD
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zsub.copy(); z03[fl == jn.VAL_FOLD] = np.nan
    str03 = fit_template("STR", z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), steps_t)
    models, sel = {}, {}
    for arm, (cfg, i_) in configs(split, smoke).items():
        h = jn.train(build(arm, X.shape[1], cfg, str03, i_), X, zt, *tr_set, cfg, 30 if smoke else jn.STEPS_MAX, val=va_set, seed=i_)
        mdl = build(arm, X.shape[1], cfg, p_str, i_)
        jn.train(mdl, X, zt, *full, cfg, 10 if smoke else h["best_step"], val=None, seed=100 + i_); models[arm] = mdl
        sel[arm] = dict(cfg=cfg, best_step=h["best_step"], best_val=h["best_val"], curve=h["curve"])
        print(f"  {split} 1/{inv} rep {rep} {arm}: stopped at {h['best_step']} val {h['best_val']:.5f}", flush=True)
    out = dict(split=split, inv_frac=inv, rep=rep, storms=int(nst), rows=int(len(rw)), pairs=int(len(pi)), STR_fit=p_str, STRB_fit=p_strb,
               selection=sel, NSC_globals=models["NSC"].globals_(), STR_val_nll=float(jn.mean_nll(build("NFCS", X.shape[1], dict(init="STR", K=4, wd=0.0, kernel=True), str03, 0), X, zt, *va_set)))
    params = {"COP": fits["COP"], "SEP": fits["SEP"], "STR": p_str}; jf.ARMS, jf.COMP = ARMS, COMP; nl = len(EVAL); hv = np.array(EVAL, float) / EVAL[-1]
    E, te, pos = jh.generate(R, st, pools, params, SD); base = SEED + SD
    for a in ("STRB", *models):
        E[a] = np.empty_like(E["IND"])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
        rs = np.random.default_rng([base, key, 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        d = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); K = np.exp(-d / p_strb["ell"])
        S = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(p_strb["ss"] * K + (p_strb["sc"] + 1e-9) * np.eye(len(m))), Xi,
                      np.linalg.cholesky(gmat_np(p_strb["theta"]) + 1e-12 * np.eye(nl)))
        gg = np.sqrt(b[m] / (b[m] + p_strb["bh"])); Le = np.linalg.cholesky(p_strb["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(len(m)))
        S = S + (Le @ np.random.default_rng([base, key, 7]).standard_normal((len(m), MDRAW)))[:, :, None] * hv[None, None, :]
        E["STRB"][p_] = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
        for a, mdl in models.items():
            lat = jn.latents(mdl, X, R, m, [base, key, 7])
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
    if smoke:
        ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("STR", "STRB", *models))
        r = jf.one_lag(R, E, pos, te, 48, SEED, extra=False); w = jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  smoke {split} 1/{inv} rep {rep}: storms {nst} | finite {all(np.isfinite(E[a]).all() for a in ARMS)} | arms keep IND's draws {ok}"
              f" | fits finite {np.isfinite([v for k, v in {**p_str, **p_strb}.items() if k != 'nll']).all()} | keys {sorted(r)} {sorted(w)}", flush=True)
        return out
    out["lags"] = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + L, extra=False) for L in (24, 48)}
    out["workload"] = jf.one_work(R, E, pos, te, SEED + 7)
    print(f"  {split} 1/{inv} rep {rep}: storms {nst} | work " + json.dumps({c: [round(100 * x, 2) for x in out["workload"]["gains"][c]]
                                                                          for c in ("NSC_vs_NFC", "NSC_vs_NFCS", "NSC_vs_STR", "NFC_vs_STR")}), flush=True)
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J14_{split}_f{inv}_r{rep}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J14)", "arms": ARMS, "inv_fracs": INV_FRACS, "reps": REPS, "margin_workload": MARGIN_W}
    for s in SPLITS:
        for inv in INV_FRACS:
            for r in REPS:
                out[f"{s}_f{inv}_r{r}"] = json.loads((jn.PARTS / f"J14_{s}_f{inv}_r{r}.json").read_text())
    W_ = lambda s, inv, r, c: out[f"{s}_f{inv}_r{r}"]["workload"]["gains"][c]  # noqa: E731
    out["decision"] = {
        "J14a_NSC_beats_NFC_at_1_8": {s: bool(all(W_(s, 8, r, "NSC_vs_NFC")[1] > 0 for r in REPS)) for s in SPLITS},
        "J14b_NSC_beats_NFCS_at_1_8": {s: bool(all(W_(s, 8, r, "NSC_vs_NFCS")[1] > 0 for r in REPS)) for s in SPLITS},
        "J14c_NSC_noninferior_to_STR_at_1_32": {s: bool(all(W_(s, 32, r, "NSC_vs_STR")[1] > MARGIN_W for r in REPS)) for s in SPLITS}}
    OUTL.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTL, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            run(sp, 32, 0, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), int(_ARGS[3]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
