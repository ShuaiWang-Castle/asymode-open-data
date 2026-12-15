"""J17 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): lead extrapolation. Can a dependence model give scenarios at a lead time it was
never trained on? Peak origin, both held-out periods (J4: fit 2018-22, test 2023-25; J11: fit 2018-25, test 2014-17).
Two designs: 48 h held out (trained on the 6, 12 and 24 h normal scores: extrapolation) and 24 h held out (trained on 6, 12 and
48 h: interpolation). Training rows, pairs, features, marginals and IND's residual pools stay those of J4 / J11; the
composite-likelihood terms that involve the held-out lead L* are dropped, so no dependence model sees the normal scores at L*
(the host's forecast at L* stays a county feature, as it is at forecast time).
Arms at L*:
  NSCH   NSC (J13's configuration) trained without L*. The clock G_theta, the slope L/48 and the hump h(L) give its loadings at
         every lead; the nugget at L* is copied from the nearest trained lead (24 h for L* = 48, 12 h for L* = 24)
  NFCHC  NFC (M1's configuration) trained without L*; loadings a, w and nugget psi at L* copied from the nearest trained lead
  NFCHL  the same trained NFC; a, w and log psi at L* linear in log lead (L* = 48: x48 = 2 x24 - x12; L* = 24: x24 = (x12 + x48) / 2)
  STRH   the four-constant template fitted without L* (its nugget is the same at every lead)
  references (they saw L*): STR (stored fit), NSCF and NFCF = NSC and NFC trained on all four leads as in J16
Training follows J14 / J16: folds 0-3 with early stopping on fold 4 (validation NLL on the kept leads), refit on all training
folds for the selected steps; NSC starts from STRH fitted on the same rows. The parameters that only the held-out terms could move
are recorded before and after training (they must not move).
Scenarios: test storms of J4 / J11, scenario seeds 0 and 1, random numbers as J16 (IND and STR from joint_holdout.generate with the
stored fits, STRH from STR's random numbers, learned latents from key 7). Scored at L* (regional rCRPS, coverage, gap vs
pseudo-regions) and on the regional workload.
  python joint_lead.py smoke        small subset, few steps: shapes and checks only, no readings
  python joint_lead.py run J4       -> nfc_parts/J17_J4.json
  python joint_lead.py collect      -> results/v1/info_ceiling/joint_lead.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_extrap as jx  # noqa: E402
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_lc as jl  # noqa: E402
import joint_nfc as jn  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_struct import T_INIT, T_LR, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTD = RES / "joint_lead.json"
ARMS = ("IND", "STR", "STRH", "NSCH", "NFCHC", "NFCHL", "NSCF", "NFCF")
COMP = (("NSCH", "NFCHC"), ("NSCH", "NFCHL"), ("NSCH", "STRH"), ("NSCH", "NSCF"), ("NFCHC", "NFCF"), ("NFCHL", "NFCF"), ("STRH", "STR"),
        ("NSCH", "IND"), ("NFCHC", "IND"), ("NFCHL", "IND"), ("STRH", "IND"), ("NSCF", "NFCF"), ("NSCF", "IND"), ("NFCF", "IND"),
        ("STR", "IND"))
SPLITS, SEEDS, MARGIN = ("J4", "J11"), (0, 1), -0.0025
DESIGNS = {48: dict(near=24, lin=(12, 24)), 24: dict(near=12, lin=(12, 48))}
_TERMS0, KEEP = jn.terms, None


def terms_keep(model, X, zt, rw, pi, pj, d):
    """jn.terms restricted to the lead pairs inside KEEP (all pairs when KEEP is None)."""
    import torch
    tw, tx = _TERMS0(model, X, zt, rw, pi, pj, d)
    if KEEP is None:
        return tw, tx
    k = torch.as_tensor(KEEP); wc = torch.as_tensor([c for c in range(len(jn.IU[0])) if jn.IU[0][c] in KEEP and jn.IU[1][c] in KEEP])
    return tw[:, wc], tx[:, k][:, :, k]


jn.terms = terms_keep


def fit_str_keep(z, pi, pj, dd, steps, keep):
    """fit_template('STR') with only the lead pairs inside keep (same start, rate and steps)."""
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(2)
    w = np.flatnonzero(np.isfinite(z).all(1)); kk = torch.as_tensor(keep)
    zw, zi, zj = (torch.tensor(v, dtype=torch.float64) for v in (z[w], z[pi], z[pj])); d = torch.tensor(dd, dtype=torch.float64)
    p = {k: torch.tensor(np.log(v), dtype=torch.float64, requires_grad=True) for k, v in T_INIT.items()}
    Lg = torch.tensor(EVAL, dtype=torch.float64); lo, hi = torch.minimum(Lg[:, None], Lg[None, :]), torch.maximum(Lg[:, None], Lg[None, :])
    iu = [(a, b) for a in keep for b in keep if a < b]; i0, i1 = torch.as_tensor([a for a, _ in iu]), torch.as_tensor([b for _, b in iu])
    opt = torch.optim.Adam(list(p.values()), lr=T_LR); hist = []

    def nll2(r, a, b):
        r = r.clamp(-0.999, 0.999)
        return 0.5 * torch.log1p(-r ** 2) + (a ** 2 - 2 * r * a * b + b ** 2) / (2 * (1 - r ** 2))
    for t in range(steps):
        ss, sc, ell, th = (torch.exp(p[k]) for k in ("ss", "sc", "ell", "theta"))
        G = 2 * th * lo - 2 * th ** 2 * (1 - torch.exp(-lo / th)) + th ** 2 * (1 - torch.exp(-lo / th)) * (1 - torch.exp(-(hi - lo) / th))
        G = G / G[-1, -1]; V = (ss + sc) * torch.diagonal(G) + 1.0; sq = torch.sqrt(V[:, None] * V[None, :])
        tw = nll2(((ss + sc) * G / sq)[i0, i1][None, :], zw[:, i0], zw[:, i1])
        tx = nll2(((ss * G / sq)[None, :, :] * torch.exp(-d / ell)[:, None, None])[:, kk][:, :, kk], zi[:, kk][:, :, None], zj[:, kk][:, None, :])
        nll = (tw.sum() + tx.sum()) / (tw.numel() + tx.numel())
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    out = {k: float(torch.exp(v.detach())) for k, v in p.items()}; out["nll"] = hist
    return out


class HeldOut:
    """A trained model whose lead-L* loadings come from a rule: 'nugget' (kernel models: copy psi only), 'copy' or 'loglin'."""

    def __init__(self, inner, ho, rule):
        dz = DESIGNS[ho]; l1, l2 = dz["lin"]
        self.inner, self.k, self.rule, self.near = inner, EVAL.index(ho), rule, EVAL.index(dz["near"])
        self.i1, self.i2, self.t = EVAL.index(l1), EVAL.index(l2), (np.log(ho) - np.log(l1)) / (np.log(l2) - np.log(l1))

    def __call__(self, x):
        import torch
        a, w, psi = (v.clone() for v in self.inner(x)); k, n_ = self.k, self.near
        if self.rule == "nugget":
            psi[:, k] = psi[:, n_]
        elif self.rule == "copy":
            a[:, k], w[:, k], psi[:, k] = a[:, n_], w[:, n_], psi[:, n_]
        else:
            t, i1, i2 = self.t, self.i1, self.i2
            a[:, k] = a[:, i1] + t * (a[:, i2] - a[:, i1]); w[:, k] = w[:, i1] + t * (w[:, i2] - w[:, i1])
            psi[:, k] = torch.exp(torch.log(psi[:, i1]) + t * (torch.log(psi[:, i2]) - torch.log(psi[:, i1])))
        return a, w, psi

    def kap(self, dist):
        return self.inner.kap(dist)


def ho_params(mdl, arm, k):
    """Flattened copy of the parameters that only the lead-k terms can move."""
    import torch
    with torch.no_grad():
        if arm == "NSC":
            return torch.cat([mdl.base[5 + k:6 + k], mdl.head.weight[5 + k], mdl.head.bias[5 + k:6 + k]]).clone()
        K = mdl.K; rows_ = list(range(k * K, (k + 1) * K)) + list(range(4 * K + k * K, 4 * K + (k + 1) * K)) + [8 * K + k]
        return torch.cat([mdl.A0[k], mdl.W0[k], mdl.lpsi0[k:k + 1], mdl.head.weight[rows_].reshape(-1), mdl.head.bias[rows_]]).clone()


def run(split, smoke):
    global KEEP
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, 0, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    pi, pj, dd = jl.capped_pairs(R, tr); fits, gains_ref = jn.stored(split, 0); steps_t = 30 if smoke else T_STEPS
    X = torch.as_tensor(jn.features(R, tr)); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == jn.VAL_FOLD, fl[pi] == jn.VAL_FOLD
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zl.copy(); z03[fl == jn.VAL_FOLD] = np.nan; confs = jl.configs(split, smoke)
    KEEP = None
    refs = {a: jx.full_model(src, split, X, R, zl, tr, smoke) for a, src in (("NSCF", "NSC"), ("NFCF", "NFC"))}
    out = dict(split=split, rows=int(len(rw)), pairs=int(len(pi)), test_storms=int(len(np.unique(R["g"][fl == jh.TEST]))),
               NSCF_globals=refs["NSCF"].globals_(), designs={}, seeds={})
    held = {}
    for ho in DESIGNS:
        k_ho = EVAL.index(ho); KEEP = [k for k in range(len(EVAL)) if k != k_ho]
        s03 = fit_str_keep(z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), steps_t, KEEP)
        sH = fit_str_keep(zl, pi, pj, dd, steps_t, KEEP); mods, sel, moved = {}, {}, {}
        for arm in ("NFC", "NSC"):
            cfg, i_ = confs[arm]; m03 = jl.build(arm, X.shape[1], cfg, s03, i_); b03 = ho_params(m03, arm, k_ho)
            h = jn.train(m03, X, zt, *tr_set, cfg, 30 if smoke else jn.STEPS_MAX, val=va_set, seed=i_)
            mdl = jl.build(arm, X.shape[1], cfg, sH, i_); b0 = ho_params(mdl, arm, k_ho)
            jn.train(mdl, X, zt, *full, cfg, 10 if smoke else h["best_step"], val=None, seed=100 + i_); mods[arm] = mdl
            moved[arm] = max(float((ho_params(m03, arm, k_ho) - b03).abs().max()), float((ho_params(mdl, arm, k_ho) - b0).abs().max()))
            sel[arm] = dict(cfg=cfg, best_step=h["best_step"], best_val=h["best_val"], curve=h["curve"])
            print(f"  {split} held-out {ho} h {arm}: stopped at {h['best_step']} | held-out parameters moved {moved[arm]:.1e}", flush=True)
        KEEP = None
        held[ho] = dict(STRH=sH, NSCH=HeldOut(mods["NSC"], ho, "nugget"), NFCHC=HeldOut(mods["NFC"], ho, "copy"), NFCHL=HeldOut(mods["NFC"], ho, "loglin"))
        out["designs"][str(ho)] = dict(kept=[EVAL[k] for k in range(len(EVAL)) if k != k_ho], STRH_fit=sH, STRH03_fit=s03, selection=sel,
                                       held_out_parameters_moved=moved, NSCH_globals=mods["NSC"].globals_())
        if smoke:
            with torch.no_grad():
                xs = X[:50]; ok = True
                for a, rule in (("NSCH", "nugget"), ("NFCHC", "copy"), ("NFCHL", "loglin")):
                    inner = held[ho][a].inner(xs); hv_ = held[ho][a](xs); keep_ = [k for k in range(len(EVAL)) if k != k_ho]
                    ok &= all(torch.equal(u[:, keep_], v[:, keep_]) for u, v in zip(inner, hv_))
                    m_ = held[ho][a]; exp_ = {"nugget": inner[2][:, m_.near], "copy": inner[2][:, m_.near],
                                              "loglin": torch.exp(torch.log(inner[2][:, m_.i1]) + m_.t * (torch.log(inner[2][:, m_.i2]) - torch.log(inner[2][:, m_.i1])))}[rule]
                    ok &= bool(torch.allclose(hv_[2][:, k_ho], exp_))
                    if rule == "nugget":
                        ok &= torch.equal(hv_[0][:, k_ho], inner[0][:, k_ho]) and torch.equal(hv_[1][:, k_ho], inner[1][:, k_ho])
                    if rule == "copy":
                        ok &= torch.equal(hv_[0][:, k_ho], inner[0][:, m_.near])
                    if rule == "loglin":
                        ok &= bool(torch.allclose(hv_[0][:, k_ho], inner[0][:, m_.i1] + m_.t * (inner[0][:, m_.i2] - inner[0][:, m_.i1])))
            KEEP = list(range(len(EVAL))); ident = fit_str_keep(zl, pi, pj, dd, steps_t, KEEP); KEEP = None
            ref = fit_template("STR", zl, pi, pj, dd, steps_t)
            print(f"  smoke {split} held-out {ho}: rules act only at L* and as specified {ok} | STR fit on all leads reproduces fit_template "
                  f"{max(abs(ident[k] - ref[k]) for k in T_INIT):.1e} | held-out parameters moved {moved}", flush=True)
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; jf.ARMS, jf.COMP = ARMS, COMP; nl = len(EVAL)
    for sd in (SEEDS[:1] if smoke else SEEDS):
        E0, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        Eref = {"IND": E0["IND"], "STR": E0["STR"], **{a: np.empty_like(E0["IND"]) for a in refs}}; del E0
        Ed = {ho: {**Eref, **{a: np.empty_like(Eref["IND"]) for a in ("STRH", "NSCH", "NFCHC", "NFCHL")}} for ho in DESIGNS}
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(Eref["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            reorder = lambda lat: np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)  # noqa: E731
            rs = np.random.default_rng([base, key, 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
            d = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1)
            for a, mdl in refs.items():
                Eref[a][p_] = reorder(jn.latents(mdl, X, R, m, [base, key, 7]))
            for ho in DESIGNS:
                p = held[ho]["STRH"]
                S = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(p["ss"] * np.exp(-d / p["ell"]) + (p["sc"] + 1e-9) * np.eye(len(m))), Xi,
                              np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
                Ed[ho]["STRH"][p_] = reorder(S + Nu)
                for a in ("NSCH", "NFCHC", "NFCHL"):
                    Ed[ho][a][p_] = reorder(jn.latents(held[ho][a], X, R, m, [base, key, 7]))
        if smoke:
            ok = all(np.array_equal(np.sort(Ed[ho][a], axis=1), np.sort(Eref["IND"], axis=1)) for ho in DESIGNS for a in ARMS)
            sc_ = {ho: sorted(jf.one_lag(R, Ed[ho], pos, te, ho, SEED + ho, extra=False)) for ho in DESIGNS}
            print(f"  smoke {split}: finite {all(np.isfinite(Ed[ho][a]).all() for ho in DESIGNS for a in ARMS)} | arms keep IND's draws {ok}"
                  f" | score keys {sc_}", flush=True)
            return out
        res = {}
        for ho in DESIGNS:
            lag = jf.one_lag(R, Ed[ho], pos, te, ho, SEED + ho, extra=False)
            res[str(ho)] = dict(lag=lag, workload=jf.one_work(R, Ed[ho], pos, te, SEED + 7),
                                reproduces_STR_vs_IND=max(abs(x - y) for x, y in zip(lag["gains"]["STR_vs_IND"], gains_ref[str(sd)][f"L{ho}"])))
        out["seeds"][str(sd)] = res
        for ho in DESIGNS:
            r_ = res[str(ho)]
            print(f"  {split} seed {sd} held-out {ho} h: reproduces {r_['reproduces_STR_vs_IND']:.1e} | at L* " + json.dumps(
                {c: [round(100 * x, 2) for x in r_["lag"]["gains"][c]] for c in ("NSCH_vs_NFCHC", "NSCH_vs_NFCHL", "NSCH_vs_NSCF", "NSCH_vs_STRH",
                                                                                 "NFCHC_vs_NFCF", "NFCHL_vs_NFCF")})
                + " | work " + json.dumps({c: [round(100 * x, 2) for x in r_["workload"]["gains"][c]] for c in ("NSCH_vs_NFCHC", "NSCH_vs_NFCHL", "NSCH_vs_NSCF")}),
                flush=True)
        del Ed, Eref
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J17_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J17)", "arms": ARMS, "seeds": SEEDS, "margin": MARGIN,
           "designs": {str(k): v for k, v in DESIGNS.items()}}
    for s in SPLITS:
        out[s] = json.loads((jn.PARTS / f"J17_{s}.json").read_text())
    G_ = lambda s, sd, ho, c: out[s]["seeds"][str(sd)][str(ho)]["lag"]["gains"][c]  # noqa: E731
    al = lambda f: {s: bool(all(f(s, sd) for sd in SEEDS)) for s in SPLITS}  # noqa: E731
    out["decision"] = {
        "reproduces_STR_vs_IND": bool(max(out[s]["seeds"][str(sd)][str(ho)]["reproduces_STR_vs_IND"] for s in SPLITS for sd in SEEDS for ho in DESIGNS) < 1e-12),
        "held_out_parameters_never_moved": bool(max(v for s in SPLITS for ho in DESIGNS for v in out[s]["designs"][str(ho)]["held_out_parameters_moved"].values()) == 0.0),
        "J17a_NSCH_beats_both_NFC_rules_at_held_out_48h": al(lambda s, sd: G_(s, sd, 48, "NSCH_vs_NFCHC")[1] > 0 and G_(s, sd, 48, "NSCH_vs_NFCHL")[1] > 0),
        "J17b_NSCH_noninferior_to_NSCF_at_48h": al(lambda s, sd: G_(s, sd, 48, "NSCH_vs_NSCF")[1] > MARGIN),
        "J17c_NSCH_beats_STRH_at_48h": al(lambda s, sd: G_(s, sd, 48, "NSCH_vs_STRH")[1] > 0),
        "J17d_NSCH_beats_both_NFC_rules_at_held_out_24h": al(lambda s, sd: G_(s, sd, 24, "NSCH_vs_NFCHC")[1] > 0 and G_(s, sd, 24, "NSCH_vs_NFCHL")[1] > 0)}
    OUTD.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTD, flush=True)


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
