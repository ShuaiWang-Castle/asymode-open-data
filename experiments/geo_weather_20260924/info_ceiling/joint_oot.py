"""J18 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): out-of-time composite likelihood of the dependence models. The registered
comparisons so far (J13, J14, J16, J17) score regional totals by rCRPS; M4 showed on known truth that this barely separates even
the true dependence from independence on small regions, so it is a weak instrument for choosing a dependence model. The held-out
composite likelihood scores the dependence model alone, on every within-storm county pair and every lead pair, with the objective
the models were trained on.
Test normal scores: randomized PIT of each eligible test row's residual within its stratum's training pool (IND's pools), lead by
lead (fixed seed), z = Phi^-1(u). Terms: the six lead pairs of each eligible test row and the sixteen lead combinations of every
within-storm county pair (chordal distance <= PAIR_KM) of the test storms; pairwise Gaussian NLL as in training.
Models: IND (r = 0), STR (stored fit, through NFC's STR start), NFC and NSC trained as in J13 / M1 (configuration, steps and seed
stored there); at the peak origin also J17's held-out-lead models (STRH, NSCH, NFCHC, NFCHL for L* = 48 and 24), scored on all
terms and on the terms that involve L*.
Mean NLL per term; differences of two models by storm-cluster bootstrap (2000 draws of whole test storms).
  python joint_oot.py smoke          small subset, few steps: shapes and checks only, no readings
  python joint_oot.py run J4         -> nfc_parts/J18_J4.json
  python joint_oot.py collect        -> results/v1/info_ceiling/joint_oot.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_holdout as jh  # noqa: E402
import joint_lc as jl  # noqa: E402
import joint_lead as jd  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import B, EVAL, SEED  # noqa: E402
from joint_struct import T_STEPS  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTO = RES / "joint_oot.json"
SPLITS, ORIGINS = ("J4", "J11"), (0, 12)
COMPS = (("NSC", "NFC"), ("NSC", "STR"), ("NFC", "STR"), ("NSC", "IND"), ("NFC", "IND"), ("STR", "IND"))
COMPS_HO = (("NSCH", "NFCHC"), ("NSCH", "NFCHL"), ("NSCH", "STRH"), ("NSCH", "NSC"), ("NFCHC", "NFC"), ("NFCHL", "NFC"), ("NSCH", "IND"),
            ("NFCHC", "IND"), ("NFCHL", "IND"), ("STRH", "IND"))
NL = len(EVAL)


def test_z(R, st, pools, rows_, seed):
    """Randomized PIT of each row's residual within its stratum's training pool, lead by lead; z = Phi^-1(u)."""
    jev = [R["lags"].index(L) for L in EVAL]; res = (R["Y"] - R["pred"])[:, jev]; z = np.full((len(R["g"]), NL), np.nan)
    rng = np.random.default_rng([SEED, 1800, seed])
    for s in np.unique(st[rows_]):
        m = rows_[st[rows_] == s]
        for k in range(NL):
            pr = np.sort(res[pools[s], k]); lo, hi = np.searchsorted(pr, res[m, k], "left"), np.searchsorted(pr, res[m, k], "right")
            z[m, k] = ndtri((lo + rng.random(len(m)) * (hi - lo) + 0.5) / (len(pr) + 1))
    return z


def masks(lead):
    """Within-county lead pairs and cross-county lead combinations to score: all, or those that involve lead index `lead`."""
    if lead is None:
        return np.ones(len(jn.IU[0]), bool), np.ones((NL, NL), bool)
    a = np.arange(NL)
    return (jn.IU[0] == lead) | (jn.IU[1] == lead), (a[:, None] == lead) | (a[None, :] == lead)


def storm_sums(model, X, zt, rw, pi, pj, d, gw, gp, nst, lead=None, chunk=100_000):
    """Per test storm: NLL sum and number of terms (model's pairwise Gaussian NLL, jn.terms without any lead restriction)."""
    import torch
    mw, mx = masks(lead)
    with torch.no_grad():
        tw, _ = jd._TERMS0(model, X, zt, rw, pi[:0], pj[:0], d[:0]); tw = tw.double().numpy()[:, mw]
        S = np.bincount(gw, tw.sum(1), minlength=nst); N = np.bincount(gw, np.full(len(rw), float(mw.sum())), minlength=nst)
        for c in range(0, len(pi), chunk):
            _, tx = jd._TERMS0(model, X, zt, rw[:0], pi[c:c + chunk], pj[c:c + chunk], d[c:c + chunk]); tx = tx.double().numpy()[:, mx]
            S += np.bincount(gp[c:c + chunk], tx.sum(1), minlength=nst); N += np.bincount(gp[c:c + chunk], np.full(len(tx), float(mx.sum())), minlength=nst)
    return S, N


def ind_sums(z, rw, pi, pj, gw, gp, nst, lead=None, chunk=100_000):
    """The same sums for independence (r = 0): (a^2 + b^2) / 2 per term."""
    mw, mx = masks(lead); a, b = z[rw][:, jn.IU[0]], z[rw][:, jn.IU[1]]
    S = np.bincount(gw, ((a ** 2 + b ** 2) / 2)[:, mw].sum(1), minlength=nst)
    for c in range(0, len(pi), chunk):
        zi, zj = z[pi[c:c + chunk]], z[pj[c:c + chunk]]
        S += np.bincount(gp[c:c + chunk], ((zi[:, :, None] ** 2 + zj[:, None, :] ** 2) / 2)[:, mx].sum(1), minlength=nst)
    return S


def boot_diff(Sa, Sb, N, rng):
    """(sum Sa - sum Sb) / sum N over test storms with terms; storm-cluster bootstrap."""
    k_ = N > 0; Sa, Sb, N = Sa[k_], Sb[k_], N[k_]; pt = (Sa.sum() - Sb.sum()) / N.sum(); k = len(N); d = np.empty(B)
    for t in range(B):
        i = rng.integers(0, k, k); d[t] = (Sa[i].sum() - Sb[i].sum()) / N[i].sum()
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def full_model_o(arm, split, origin, X, R, zl, tr, smoke):
    """NSC / NFC trained on all training storms and leads as J13 / M1 did at this origin (configuration, steps, seed stored there)."""
    import torch
    src, grid = ("J13_", js.GRIDS["NSC"]) if arm == "NSC" else ("", jn.GRIDS["NFC"])
    if smoke:
        cfg, i_, steps = grid[0], 0, 5
    else:
        cf = json.loads((jn.PARTS / f"{src}{split}_o{origin}.json").read_text())["selection"][arm]["configs"]
        i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg, steps = cf[i_]["cfg"], cf[i_]["best_step"]
    fits, _ = jn.stored(split, origin); pi, pj, dd = jl.capped_pairs(R, tr)
    zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32); full = (np.flatnonzero(tr & np.isfinite(zl).all(1)), pi, pj, dd.astype(np.float32))
    mdl = jl.build(arm, X.shape[1], cfg, fits["STR"], i_); jn.train(mdl, X, zt, *full, cfg, steps, val=None, seed=100 + i_)
    return mdl


def held_models(split, R, X, zl, tr, smoke):
    """J17's held-out-lead models (same procedure, seeds and starts)."""
    import torch
    fl = R["fold"]; pi, pj, dd = jl.capped_pairs(R, tr); steps_t = 30 if smoke else T_STEPS
    zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == jn.VAL_FOLD, fl[pi] == jn.VAL_FOLD
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zl.copy(); z03[fl == jn.VAL_FOLD] = np.nan; confs = jl.configs(split, smoke); held, info = {}, {}
    for ho in jd.DESIGNS:
        k_ho = EVAL.index(ho); jd.KEEP = [k for k in range(NL) if k != k_ho]
        s03 = jd.fit_str_keep(z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), steps_t, jd.KEEP)
        sH = jd.fit_str_keep(zl, pi, pj, dd, steps_t, jd.KEEP); mods, steps = {}, {}
        for arm in ("NFC", "NSC"):
            cfg, i_ = confs[arm]
            h = jn.train(jl.build(arm, X.shape[1], cfg, s03, i_), X, zt, *tr_set, cfg, 30 if smoke else jn.STEPS_MAX, val=va_set, seed=i_)
            mdl = jl.build(arm, X.shape[1], cfg, sH, i_)
            jn.train(mdl, X, zt, *full, cfg, 10 if smoke else h["best_step"], val=None, seed=100 + i_); mods[arm] = mdl; steps[arm] = h["best_step"]
        jd.KEEP = None
        held[ho] = dict(STRH=str_model(X, sH), NSCH=jd.HeldOut(mods["NSC"], ho, "nugget"), NFCHC=jd.HeldOut(mods["NFC"], ho, "copy"),
                        NFCHL=jd.HeldOut(mods["NFC"], ho, "loglin"))
        info[str(ho)] = dict(STRH_fit=sH, selected_steps=steps)
        print(f"  {split} held-out {ho} h trained: steps {steps}", flush=True)
    return held, info


def str_model(X, p):
    """STR as NFC's exact STR start (A0 = sqrt(ss) chol G, W0 = sqrt(sc) chol G, psi = 1, MLP output zero)."""
    return jn.make_model(X.shape[1], dict(kernel=True), jn.start(dict(init="STR"), p, 0))


def run(split, smoke):
    import torch
    torch.set_num_threads(2)
    out = dict(split=split, origins={})
    for origin in ORIGINS:
        R, _ = rows_b(split, origin, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
        te = np.flatnonzero((fl == jh.TEST) & elig); z = test_z(R, st, pools, te, origin)
        pi, pj, dd = pairs(R, (fl == jh.TEST) & elig); d32 = dd.astype(np.float32)
        tst = np.unique(R["g"][te]); gw, gp, nst = np.searchsorted(tst, R["g"][te]), np.searchsorted(tst, R["g"][pi]), len(tst)
        X = torch.as_tensor(jn.features(R, tr)); zt = torch.as_tensor(np.nan_to_num(z), dtype=torch.float32); fits, _ = jn.stored(split, origin)
        models = {"STR": str_model(X, fits["STR"]), **{a: full_model_o(a, split, origin, X, R, zl, tr, smoke) for a in ("NFC", "NSC")}}
        S = {a: storm_sums(m, X, zt, te, pi, pj, d32, gw, gp, nst) for a, m in models.items()}; N = S["STR"][1]
        S = {a: v[0] for a, v in S.items()}; S["IND"] = ind_sums(z, te, pi, pj, gw, gp, nst)
        rng = lambda k: np.random.default_rng([SEED, 1801, origin, k])  # noqa: E731
        res = dict(test_rows=int(len(te)), test_pairs=int(len(pi)), test_storms=int(nst), terms=float(N.sum()),
                   nll={a: float(S[a].sum() / N.sum()) for a in S},
                   diff={f"{a}_minus_{b}": boot_diff(S[a], S[b], N, rng(k)) for k, (a, b) in enumerate(COMPS)})
        if smoke:
            m0 = jn.make_model(X.shape[1], dict(kernel=True), jn.start(dict(init="STR"), dict(ss=1e-12, sc=1e-12, ell=100.0, theta=fits["STR"]["theta"]), 0))
            S0, _ = storm_sums(m0, X, zt, te, pi, pj, d32, gw, gp, nst)
            ident = abs(S["STR"].sum() / N.sum() - jn.str_form_nll(fits["STR"], np.nan_to_num(z), te, pi, pj, dd))
            print(f"  smoke {split} origin {origin}: z finite {np.isfinite(z[te]).all()} | terms {int(N.sum())} = 6 x rows + 16 x pairs "
                  f"{int(N.sum()) == 6 * len(te) + 16 * len(pi)} | IND sums = near-zero-loading model {np.allclose(S0, S['IND'], rtol=1e-4, atol=1e-3)}"
                  f" | STR via NFC start = STR formula, |diff| {ident:.1e} | diff keys {sorted(res['diff'])}", flush=True)
        if origin == 0:
            held, info = held_models(split, R, X, zl, tr, smoke); res["held_out"] = {}
            for ho, hm in held.items():
                k_ho = EVAL.index(ho); sub = {}
                for scope, lead in (("terms_with_L", k_ho), ("all_terms", None)):
                    Sh = {a: storm_sums(m, X, zt, te, pi, pj, d32, gw, gp, nst, lead) for a, m in {**hm, "NSC": models["NSC"], "NFC": models["NFC"]}.items()}
                    Nh = Sh["NSC"][1]; Sh = {a: v[0] for a, v in Sh.items()}; Sh["IND"] = ind_sums(z, te, pi, pj, gw, gp, nst, lead)
                    sub[scope] = dict(terms=float(Nh.sum()), nll={a: float(Sh[a].sum() / Nh.sum()) for a in Sh},
                                      diff={f"{a}_minus_{b}": boot_diff(Sh[a], Sh[b], Nh, rng(100 + 10 * ho + k)) for k, (a, b) in enumerate(COMPS_HO)})
                    if smoke:
                        print(f"  smoke {split} held-out {ho} {scope}: terms {int(Nh.sum())} = expected "
                              f"{int(Nh.sum()) == (3 * len(te) + 7 * len(pi) if lead is not None else 6 * len(te) + 16 * len(pi))} | finite "
                              f"{all(np.isfinite(v).all() for v in Sh.values())}", flush=True)
                res["held_out"][str(ho)] = dict(**sub, **info[str(ho)])
        out["origins"][str(origin)] = res
        if not smoke:
            print(f"  {split} origin {origin}: NLL x1000 vs IND " + json.dumps({a: round(1000 * (res['nll'][a] - res['nll']['IND']), 2) for a in res["nll"]})
                  + " | NSC-NFC x1000 " + json.dumps([round(1000 * x, 2) for x in res["diff"]["NSC_minus_NFC"]]), flush=True)
            for ho, v in res.get("held_out", {}).items():
                print(f"    held-out {ho} h, terms with L*: x1000 " + json.dumps({c: [round(1000 * x, 2) for x in v["terms_with_L"]["diff"][c]]
                                                                              for c in ("NSCH_minus_NFCHC", "NSCH_minus_NFCHL", "NSCH_minus_STRH", "NSCH_minus_NSC")}), flush=True)
    if not smoke:
        jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J18_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J18)", "comparisons": COMPS, "held_out_comparisons": COMPS_HO}
    for s in SPLITS:
        out[s] = json.loads((jn.PARTS / f"J18_{s}.json").read_text())
    D_ = lambda s, o, c: out[s]["origins"][str(o)]["diff"][c]  # noqa: E731
    H_ = lambda s, ho, c: out[s]["origins"]["0"]["held_out"][str(ho)]["terms_with_L"]["diff"][c]  # noqa: E731
    out["decision"] = {
        "J18a_NSC_beats_NFC_peak": {s: bool(D_(s, 0, "NSC_minus_NFC")[2] < 0) for s in SPLITS},
        "J18b_NSC_beats_STR_peak": {s: bool(D_(s, 0, "NSC_minus_STR")[2] < 0) for s in SPLITS},
        "J18c_NSCH_beats_both_NFC_rules_held_out_48h": {s: bool(H_(s, 48, "NSCH_minus_NFCHC")[2] < 0 and H_(s, 48, "NSCH_minus_NFCHL")[2] < 0) for s in SPLITS},
        "J18d_NSC_beats_NFC_plus12": {s: bool(D_(s, 12, "NSC_minus_NFC")[2] < 0) for s in SPLITS}}
    OUTO.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTO, flush=True)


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
