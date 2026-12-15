"""J16 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): do the dependence models extrapolate to storms more severe than any they were
trained on? Peak origin, both held-out periods (J4: fit 2018-22, test 2023-25; J11: fit 2018-25, test 2014-17).
Storm severity S = the storm's total customers out at the peak (sum of the counties' peak outages). The dependence models are
trained only on the training storms with S <= the 80th percentile of training-storm S (the threshold q); the marginals and IND's
residual pools stay those of J4 / J11 (full training data), as in J14, so only the dependence model is restricted.
  restricted:  STR, STRB (their procedures), NFC, NFCS, NSC (M1's / J13's configurations; J14's selection: folds 0-3 with early
               stopping on fold 4, refit on all restricted storms for the selected steps, starts from STR fitted on the same rows)
  full (reference, not in the decisions): NSCF, NFCF = NSC and NFC trained on all training storms as in J13 / M1 (stored steps)
Scenarios: test storms of J4 / J11, scenario seeds 0 and 1, random numbers as J13 (IND from joint_holdout.generate with the
restricted STR fit; STRB's slope from key 7; learned latents from key 7). Scored on two strata of test storms: beyond (S > q) and
within (S <= q): regional workload (primary), 24 h and 48 h.
  python joint_extrap.py smoke            small subset, few steps: shapes and checks only, no readings
  python joint_extrap.py run J4           -> nfc_parts/J16_J4.json
  python joint_extrap.py collect          -> results/v1/info_ceiling/joint_extrap.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_lc as jl  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_endog import fit_endog  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_struct import T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTX = RES / "joint_extrap.json"
ARMS = ("IND", "STR", "STRB", "NFC", "NFCS", "NSC", "NSCF", "NFCF")
COMP = (("NSC", "NFC"), ("NSC", "NFCS"), ("NSC", "STR"), ("NSC", "STRB"), ("NFC", "STR"), ("NFCS", "STR"), ("STRB", "STR"),
        ("NSC", "IND"), ("NFC", "IND"), ("STR", "IND"), ("NSCF", "NSC"), ("NFCF", "NFC"), ("NSCF", "NFCF"), ("NSCF", "IND"), ("NFCF", "IND"))
SPLITS, SEEDS, QS = ("J4", "J11"), (0, 1), 0.8


def severity(R):
    """Storm total of the counties' peak outages, per row (each row gets its storm's total)."""
    g = R["g"]; u, inv = np.unique(g, return_inverse=True); tot = np.bincount(inv, weights=R["stock"]); return tot[inv]


def full_model(arm, split, X_full, R, zl, tr_full, smoke):
    """NSC / NFC trained on all training storms as J13 / M1 did (configuration, steps and seed stored there)."""
    import torch
    src, grid = ("J13_", js.GRIDS["NSC"]) if arm == "NSC" else ("", jn.GRIDS["NFC"])
    if smoke:
        cfg, i_, steps = grid[0], 0, 5
    else:
        cf = json.loads((jn.PARTS / f"{src}{split}_o0.json").read_text())["selection"][arm]["configs"]
        i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg, steps = cf[i_]["cfg"], cf[i_]["best_step"]
    fits, _ = jn.stored(split, 0); pi, pj, dd = jl.capped_pairs(R, tr_full)
    zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32); full = (np.flatnonzero(tr_full & np.isfinite(zl).all(1)), pi, pj, dd.astype(np.float32))
    mdl = jl.build(arm, X_full.shape[1], cfg, fits["STR"], i_)
    jn.train(mdl, X_full, zt, *full, cfg, steps, val=None, seed=100 + i_)
    return mdl


def run(split, smoke):
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, 0, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R)
    S = severity(R); trn = (fl < jh.TEST); q = float(np.quantile(np.unique(np.c_[R["g"][trn], S[trn]], axis=0)[:, 1], QS))
    sub = trn & elig & (S <= q); tr_full = trn & elig
    pi, pj, dd = jl.capped_pairs(R, sub); zsub = zl.copy(); zsub[~sub] = np.nan
    fits, _ = jn.stored(split, 0); steps_t = 30 if smoke else T_STEPS
    p_str = fit_template("STR", zsub, pi, pj, dd, steps_t); p_strb = fit_endog(zsub, b, pi, pj, dd, steps_t)
    X = torch.as_tensor(jn.features(R, sub)); zt = torch.as_tensor(np.nan_to_num(zsub), dtype=torch.float32)
    rw = np.flatnonzero(sub & np.isfinite(zsub).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == jn.VAL_FOLD, fl[pi] == jn.VAL_FOLD
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zsub.copy(); z03[fl == jn.VAL_FOLD] = np.nan
    str03 = fit_template("STR", z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), steps_t)
    models, sel = {}, {}
    for arm, (cfg, i_) in jl.configs(split, smoke).items():
        h = jn.train(jl.build(arm, X.shape[1], cfg, str03, i_), X, zt, *tr_set, cfg, 30 if smoke else jn.STEPS_MAX, val=va_set, seed=i_)
        mdl = jl.build(arm, X.shape[1], cfg, p_str, i_)
        jn.train(mdl, X, zt, *full, cfg, 10 if smoke else h["best_step"], val=None, seed=100 + i_); models[arm] = mdl
        sel[arm] = dict(cfg=cfg, best_step=h["best_step"], best_val=h["best_val"], curve=h["curve"])
        print(f"  {split} restricted {arm}: stopped at {h['best_step']} val {h['best_val']:.5f}", flush=True)
    Xf = torch.as_tensor(jn.features(R, tr_full)); feats = {a: X for a in models}
    for a, src in (("NSCF", "NSC"), ("NFCF", "NFC")):
        models[a] = full_model(src, split, Xf, R, zl, tr_full, smoke); feats[a] = Xf
    te_all = np.flatnonzero(fl == jh.TEST); g_te = R["g"][te_all]
    out = dict(split=split, q=q, quantile=QS, train_storms=int(len(np.unique(R["g"][trn]))), restricted_storms=int(len(np.unique(R["g"][sub]))),
               restricted_rows=int(len(rw)), pairs=int(len(pi)), test_storms_beyond=int(len(np.unique(g_te[S[te_all] > q]))),
               test_storms_within=int(len(np.unique(g_te[S[te_all] <= q]))), STR_fit=p_str, STRB_fit=p_strb, selection=sel,
               NSC_globals=models["NSC"].globals_(), NSCF_globals=models["NSCF"].globals_(), seeds={})
    params = {"COP": fits["COP"], "SEP": fits["SEP"], "STR": p_str}; jf.ARMS, jf.COMP = ARMS, COMP; nl = len(EVAL); hv = np.array(EVAL, float) / EVAL[-1]
    for sd in (SEEDS[:1] if smoke else SEEDS):
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in ("STRB", *models):
            E[a] = np.empty_like(E["IND"])
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            rs = np.random.default_rng([base, key, 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
            d = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); K = np.exp(-d / p_strb["ell"])
            Sx = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(p_strb["ss"] * K + (p_strb["sc"] + 1e-9) * np.eye(len(m))), Xi,
                           np.linalg.cholesky(gmat_np(p_strb["theta"]) + 1e-12 * np.eye(nl)))
            gg = np.sqrt(b[m] / (b[m] + p_strb["bh"])); Le = np.linalg.cholesky(p_strb["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(len(m)))
            Sx = Sx + (Le @ np.random.default_rng([base, key, 7]).standard_normal((len(m), MDRAW)))[:, :, None] * hv[None, None, :]
            E["STRB"][p_] = np.take_along_axis(srt, np.argsort(np.argsort(Sx + Nu, axis=1), axis=1), axis=1)
            for a, mdl in models.items():
                lat = jn.latents(mdl, feats[a], R, m, [base, key, 7])
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
        strata = {"beyond": te[S[te] > q], "within": te[S[te] <= q]}
        if smoke:
            ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ARMS[1:])
            from joint_field import regions
            w = {k: jf.one_work(R, E, pos, v, SEED + 7) for k, v in {"all": te, **strata}.items() if len(regions(R, v, np.random.default_rng(0))[0]) >= 2}
            print(f"  smoke {split}: q {q:.0f} | restricted storms {out['restricted_storms']} of {out['train_storms']} | strata rows "
                  f"{ {k: len(v) for k, v in strata.items()} } | finite {all(np.isfinite(E[a]).all() for a in ARMS)} | arms keep IND's draws {ok}"
                  f" | fits finite {np.isfinite([v for k, v in {**p_str, **p_strb}.items() if k != 'nll']).all()} | work keys {sorted(w)}", flush=True)
            return out
        res = {}
        for k, v in strata.items():
            res[k] = dict(workload=jf.one_work(R, E, pos, v, SEED + 7), lags={f"L{L}": jf.one_lag(R, E, pos, v, L, SEED + L, extra=False) for L in (24, 48)})
        out["seeds"][str(sd)] = res
        print(f"  {split} seed {sd}: beyond work " + json.dumps({c: [round(100 * x, 2) for x in res["beyond"]["workload"]["gains"][c]]
                                                             for c in ("NSC_vs_NFC", "NSC_vs_STR", "NFC_vs_STR", "NSCF_vs_NSC", "NFCF_vs_NFC")})
              + " | within work " + json.dumps({c: [round(100 * x, 2) for x in res["within"]["workload"]["gains"][c]] for c in ("NSC_vs_NFC", "NSC_vs_STR")}), flush=True)
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J16_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J16)", "arms": ARMS, "seeds": SEEDS, "quantile": QS}
    for s in SPLITS:
        out[s] = json.loads((jn.PARTS / f"J16_{s}.json").read_text())
    W_ = lambda s, sd, c: out[s]["seeds"][str(sd)]["beyond"]["workload"]["gains"][c]  # noqa: E731
    out["decision"] = {
        "J16a_NSC_beats_NFC_beyond": {s: bool(all(W_(s, sd, "NSC_vs_NFC")[1] > 0 for sd in SEEDS)) for s in SPLITS},
        "J16b_NSC_beats_STR_beyond": {s: bool(all(W_(s, sd, "NSC_vs_STR")[1] > 0 for sd in SEEDS)) for s in SPLITS}}
    OUTX.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTX, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            run(sp, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
