"""M1 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): learned-dependence baselines against the derived four-parameter template (STR)
on the two held-out periods: J4 (fit 2018-2022, test 2023-2025) and J11 (fit 2018-2025, test 2014-2017). Rows, marginals, residual
pools, regions, pseudo-regions, metrics, random numbers and bootstrap are those of J4 / J11, and the COP / SEP / STR parameters are
read from their result files, so IND / SEP / STR / PERM reproduce J4 / J11 exactly (checked against the stored gains). Only the
dependence model of the new arms differs: a neural factor copula on the lag-wise normal scores T_iL (lags 6, 12, 24, 48 h),
    Cov(T_iL, T_jL') = (a_iL . a_jL') k_ij                         counties i != j of one storm, k_ij = exp(-d_ij / ell) or 1
    Cov(T_iL, T_iL') = a_iL . a_iL' + w_iL . w_iL' + delta_LL' psi_iL
with a_i = A0 + MLP_A(x_i) (4 x K), w_i = W0 + MLP_W(x_i), psi_i = psi0 exp(MLP_psi(x_i)); x_i = 17 county features (regional burden
context, outage size, customers, kernel counts, location, the forecast at the four lags, burden class; no date). Positive
semi-definite by construction (Schur products). Fitted by STR's pairwise Gaussian composite likelihood on the same capped pair set.
  NFC   generic start (seeded random A0, W0; psi0 = 1; ell = 100 km): a learned copula that knows nothing of the template.
        Grid: K in {2, 4} x weight decay in {0, 1e-3} x distance kernel in {on, off}; hidden width 64.
  NFCS  starts exactly at STR (K = 4, A0 = sqrt(ss) chol G, W0 = sqrt(sc) chol G, MLP output zero): learning on top of the
        template. Grid: weight decay in {0, 1e-3}.
Selection: every configuration is trained on training folds 0-3 with early stopping on fold 4 (validation composite NLL every 50
steps, patience 400, at most 2000 steps of Adam on random 20% subsets of the terms); STR refitted on folds 0-3 gives the reference
validation NLL. The chosen configuration of each arm is refitted on all training folds for its selected number of steps.
Scenarios reorder IND's draws lag by lag by the model's latent ranks (as STR), so every county keeps its marginal draws exactly.
  python joint_nfc.py smoke          few storms, few steps: shapes and checks only, no readings
  python joint_nfc.py run J4 0       one split x origin -> nfc_parts/J4_o0.json in the runs directory
  python joint_nfc.py collect        -> results/v1/info_ceiling/joint_nfc.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
from joint_field import pairs, rows  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_period3 import combine, load_p3  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import CACHE_DIR, RES  # noqa: E402

OUTN, PARTS = RES / "joint_nfc.json", CACHE_DIR.parent / "nfc_parts"
ARMS = ("IND", "SEP", "STR", "PERM", "NFC", "NFCS")
COMP = (("STR", "NFC"), ("NFCS", "STR"), ("NFCS", "NFC"), ("NFC", "IND"), ("NFCS", "IND"), ("STR", "IND"), ("NFC", "SEP"),
        ("NFC", "PERM"), ("STR", "SEP"))
GRIDS = {"NFC": [dict(init="generic", K=K, wd=wd, kernel=kn) for K in (2, 4) for wd in (0.0, 1e-3) for kn in (True, False)],
         "NFCS": [dict(init="STR", K=4, wd=wd, kernel=True) for wd in (0.0, 1e-3)]}
HIDDEN, STEPS_MAX, EVAL_EVERY, PATIENCE, LR, FRAC = 64, 2000, 50, 400, 3e-3, 0.2
VAL_FOLD, MARGIN = 4, -0.0025
SPLITS, ORIGINS, SEEDS = ("J4", "J11"), (0, 12), (0, 1)
IU = np.triu_indices(len(EVAL), 1)


def features(R, tr):
    """County features, standardized on the training rows; no date or year."""
    jev = [R["lags"].index(L) for L in EVAL]; ctx = R["ctx"]; pr = R["pred"][:, jev]
    mu, sd = ctx[tr].mean(0), ctx[tr].std(0); sd[sd < 1e-9] = 1.0
    pm, ps = pr[tr].mean(0), pr[tr].std(0); ps[ps < 1e-9] = 1.0
    return np.column_stack([(ctx - mu) / sd, R["xyz"] / 6371.0, (pr - pm) / ps, np.eye(3)[np.clip(R["bcls"], 0, 2)]]).astype(np.float32)


def start(cfg, p_str, seed):
    """A0, W0, log psi0, ell at the start: exactly STR (init STR, K = 4) or a seeded generic start."""
    if cfg["init"] == "STR":
        C = np.linalg.cholesky(gmat_np(p_str["theta"]) + 1e-12 * np.eye(4))
        return np.sqrt(p_str["ss"]) * C, np.sqrt(p_str["sc"]) * C, np.zeros(4), p_str["ell"]
    r = np.random.default_rng([SEED, 31, seed]); K = cfg["K"]
    return r.normal(0, 0.3 / np.sqrt(K), (4, K)), r.normal(0, 0.5 / np.sqrt(K), (4, K)), np.zeros(4), 100.0


def make_model(d, cfg, init):
    import torch
    A0, W0, lpsi0, ell = init; K = A0.shape[1]

    class NFC(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.K, self.kernel = K, cfg["kernel"]
            self.body = torch.nn.Sequential(torch.nn.Linear(d, HIDDEN), torch.nn.SiLU(), torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.SiLU())
            self.head = torch.nn.Linear(HIDDEN, 8 * K + 4)
            torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)
            f = lambda v: torch.nn.Parameter(torch.tensor(np.asarray(v, float), dtype=torch.float32))  # noqa: E731
            self.A0, self.W0, self.lpsi0, self.lell = f(A0), f(W0), f(lpsi0), f(np.log(ell))

        def forward(self, x):
            o = self.head(self.body(x)); n = x.shape[0]
            return (self.A0 + o[:, :4 * K].reshape(n, 4, K), self.W0 + o[:, 4 * K:8 * K].reshape(n, 4, K), torch.exp(self.lpsi0 + o[:, 8 * K:]))

        def kap(self, dist):
            return torch.exp(-dist / torch.exp(self.lell)) if self.kernel else torch.ones_like(dist)
    torch.manual_seed(SEED)
    return NFC()


def nll2(r, a, b):
    import torch
    r = r.clamp(-0.999, 0.999)
    return 0.5 * torch.log1p(-r ** 2) + (a ** 2 - 2 * r * a * b + b ** 2) / (2 * (1 - r ** 2))


def terms(model, X, zt, rw, pi, pj, d):
    """Within-county terms (6 lag pairs per row) and cross-county terms (16 lag combinations per pair)."""
    import torch
    i0, i1 = torch.as_tensor(IU[0]), torch.as_tensor(IU[1])
    need = np.unique(np.concatenate([rw, pi, pj])); loc = np.full(X.shape[0], -1); loc[need] = np.arange(len(need))
    a, w, psi = model(X[torch.as_tensor(need)]); V = (a ** 2).sum(-1) + (w ** 2).sum(-1) + psi
    r = torch.as_tensor(loc[rw]); aw, ww, Vw = a[r], w[r], V[r]
    Cw = (torch.einsum("nlk,nmk->nlm", aw, aw) + torch.einsum("nlk,nmk->nlm", ww, ww)) / torch.sqrt(Vw[:, :, None] * Vw[:, None, :])
    zw = zt[torch.as_tensor(rw)]; tw = nll2(Cw[:, i0, i1], zw[:, i0], zw[:, i1])
    ia, ja = torch.as_tensor(loc[pi]), torch.as_tensor(loc[pj]); kap = model.kap(torch.as_tensor(d))
    Cx = torch.einsum("plk,pmk->plm", a[ia], a[ja]) * kap[:, None, None] / torch.sqrt(V[ia][:, :, None] * V[ja][:, None, :])
    tx = nll2(Cx, zt[torch.as_tensor(pi)][:, :, None], zt[torch.as_tensor(pj)][:, None, :])
    return tw, tx


def mean_nll(model, X, zt, rw, pi, pj, d, chunk=100_000):
    import torch
    with torch.no_grad():
        tw, _ = terms(model, X, zt, rw, pi[:0], pj[:0], d[:0]); s, n = float(tw.sum()), tw.numel()
        for c in range(0, len(pi), chunk):
            _, tx = terms(model, X, zt, rw[:0], pi[c:c + chunk], pj[c:c + chunk], d[c:c + chunk]); s += float(tx.sum()); n += tx.numel()
    return s / max(n, 1)


def train(model, X, zt, rw, pi, pj, d, cfg, steps, val=None, seed=0):
    """Adam(W) on random 20% subsets of the terms; with val = (rw, pi, pj, d) keeps the state with the best validation NLL."""
    import torch
    torch.manual_seed(SEED + seed); rng = np.random.default_rng([SEED, seed, 17])
    mlp = [p for n_, p in model.named_parameters() if n_.startswith(("body", "head"))]
    base = [p for n_, p in model.named_parameters() if not n_.startswith(("body", "head"))]
    opt = torch.optim.AdamW([dict(params=mlp, weight_decay=cfg["wd"]), dict(params=base, weight_decay=0.0)], lr=LR)
    best, best_t, state, hist, wait = np.inf, 0, None, [], 0
    if val is not None:
        best = mean_nll(model, X, zt, *val); state = {k: v.clone() for k, v in model.state_dict().items()}; hist.append((0, best))
    for t in range(1, steps + 1):
        bw = rng.choice(len(rw), max(1, int(FRAC * len(rw))), replace=False); bp = rng.choice(len(pi), max(1, int(FRAC * len(pi))), replace=False)
        tw, tx = terms(model, X, zt, rw[bw], pi[bp], pj[bp], d[bp]); loss = (tw.sum() + tx.sum()) / (tw.numel() + tx.numel())
        opt.zero_grad(); loss.backward(); opt.step()
        if val is not None and t % EVAL_EVERY == 0:
            v = mean_nll(model, X, zt, *val); hist.append((t, v))
            if v < best - 1e-7:
                best, best_t, wait = v, t, 0; state = {k: x.clone() for k, x in model.state_dict().items()}
            else:
                wait += EVAL_EVERY
                if wait >= PATIENCE:
                    break
    if val is not None:
        model.load_state_dict(state)
    return dict(best_val=float(best), best_step=int(best_t), curve=[(int(a), float(b)) for a, b in hist])


def latents(model, X, R, m, key):
    """Latent normal scores [rows, MDRAW, lags] for the rows m of one storm from the model's full covariance."""
    import torch
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
    n, K = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(4 * n, K), w.reshape(4 * n, K); one = np.ones((4, 4))
    C = (Ab @ Ab.T) * np.kron(kap, one) + (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1))
    Z = np.linalg.cholesky(C + 1e-9 * np.eye(4 * n)) @ np.random.default_rng(key).standard_normal((4 * n, MDRAW))
    return Z.reshape(n, 4, MDRAW).transpose(0, 2, 1)


def split_rows(split, origin, smoke):
    if split == "J4":
        R = jh.rows_h(origin, False)
    else:
        R, _ = combine(rows(origin, False), load_p3(origin, False), jh.TEST)
    if smoke:
        keep = np.concatenate([np.unique(R["g"][R["fold"] == jh.TEST])[:400], np.unique(R["g"][R["fold"] < jh.TEST])[:500]])
        sel = np.isin(R["g"], keep); R = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
    return R


def stored(split, origin):
    """Fits and seed-wise STR_vs_IND gains of J4 / J11."""
    d = json.load(open(RES / ("joint_holdout.json" if split == "J4" else "joint_period3.json")))[f"origin_{origin}"]
    lg = (lambda sd: d["seeds"][sd]) if split == "J4" else (lambda sd: d["seeds"][sd]["lags"])
    return d["fits"], {str(sd): {f"L{L}": lg(str(sd))[f"L{L}"]["gains"]["STR_vs_IND"] for L in EVAL} for sd in SEEDS}


def str_form_nll(p, z, rw, pi, pj, d):
    """STR's composite NLL with fit_template's formulas (numpy), for the smoke identity check."""
    G = gmat_np(p["theta"]); ss, sc, ell = p["ss"], p["sc"], p["ell"]; V = (ss + sc) * np.diag(G) + 1.0; sq = np.sqrt(np.outer(V, V))

    def n2(r, a, b):
        r = np.clip(r, -0.999, 0.999)
        return 0.5 * np.log1p(-r ** 2) + (a ** 2 - 2 * r * a * b + b ** 2) / (2 * (1 - r ** 2))
    tw = n2(((ss + sc) * G / sq)[IU][None, :], z[rw][:, IU[0]], z[rw][:, IU[1]])
    tx = n2((ss * G / sq)[None, :, :] * np.exp(-np.asarray(d, float) / ell)[:, None, None], z[pi][:, :, None], z[pj][:, None, :])
    return (tw.sum() + tx.sum()) / (tw.size + tx.size)


def run(split, origin, smoke):
    import torch
    torch.set_num_threads(2)
    R = split_rows(split, origin, smoke); TEST = jh.TEST; fl = R["fold"]
    elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, gains_ref = stored(split, origin)
    X = torch.as_tensor(features(R, tr)); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == VAL_FOLD, fl[pi] == VAL_FOLD
    assert (fl[pi] == fl[pj]).all()
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zl.copy(); z03[fl == VAL_FOLD] = np.nan
    str03 = fit_template("STR", z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), 30 if smoke else T_STEPS)
    str_val = mean_nll(make_model(X.shape[1], dict(kernel=True), start(dict(init="STR"), str03, 0)), X, zt, *va_set)
    sel, models = {}, {}
    for arm, grid in GRIDS.items():
        sel[arm] = []
        for c, cfg in enumerate(grid[:1] if smoke else grid):
            h = train(make_model(X.shape[1], cfg, start(cfg, str03, c)), X, zt, *tr_set, cfg, 30 if smoke else STEPS_MAX, val=va_set, seed=c)
            sel[arm].append(dict(cfg=cfg, **h))
            print(f"  {split} origin {origin} {arm} {cfg}: stopped at {h['best_step']}", flush=True)
        b = min(range(len(sel[arm])), key=lambda i: sel[arm][i]["best_val"]); cfg = sel[arm][b]["cfg"]
        mdl = make_model(X.shape[1], cfg, start(cfg, fits["STR"], b))
        train(mdl, X, zt, *full, cfg, 10 if smoke else sel[arm][b]["best_step"], val=None, seed=100 + b); models[arm] = mdl
    out = dict(split=split, origin=origin, str_val_nll=float(str_val), str03=str03, seeds={},
               selection={a: dict(chosen=min(s, key=lambda r: r["best_val"])["cfg"], chosen_val_nll=min(r["best_val"] for r in s),
                                  configs=[dict(cfg=r["cfg"], best_val=r["best_val"], best_step=r["best_step"], curve=r["curve"]) for r in s])
                          for a, s in sel.items()},
               ell={a: (float(torch.exp(m.lell.detach())) if m.kernel else None) for a, m in models.items()},
               training_rows=int(len(rw)), pairs=int(len(pi)), test_rows=int((fl == TEST).sum()))
    if smoke:
        m0 = make_model(X.shape[1], dict(kernel=True), start(dict(init="STR"), fits["STR"], 0))
        out["init_identity"] = abs(mean_nll(m0, X, zt, *full) - str_form_nll(fits["STR"], np.nan_to_num(zl), *full))
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; jf.ARMS, jf.COMP = ARMS, COMP
    for sd in SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for arm in models:
            E[arm] = np.empty_like(E["IND"])
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1)
            for arm, mdl in models.items():
                lat = latents(mdl, X, R, m, [base, int(s) % (2 ** 31), 7])
                E[arm][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
        if smoke:
            ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in models)
            r = jf.one_lag(R, E, pos, te, 48, SEED, extra=True); w = jf.one_work(R, E, pos, te, SEED + 7)
            print(f"  smoke {split} origin {origin}: finite {all(np.isfinite(E[a]).all() for a in models)} | learned arms keep IND's draws {ok}"
                  f" | NFC(STR start) objective = STR objective, |diff| {out['init_identity']:.1e} | keys {sorted(r)} {sorted(w)}"
                  f" | profile arms {sorted(k for k in r['pair_correlation'] if k in ARMS)}", flush=True)
            return out
        lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=True) for L in EVAL}
        rep = max(abs(a - b) for L in EVAL for a, b in zip(lags[f"L{L}"]["gains"]["STR_vs_IND"], gains_ref[str(sd)][f"L{L}"]))
        out["seeds"][str(sd)] = dict(lags=lags, workload=jf.one_work(R, E, pos, te, SEED + 100 * origin + 7), reproduces_stored_STR_vs_IND_maxdiff=rep)
        print(f"  {split} origin {origin} seed {sd}: reproduces J4/J11 {rep:.1e} | " + " | ".join(
            f"L{L} " + json.dumps({k: [round(100 * x, 2) for x in lags[f'L{L}']['gains'][k]] for k in ("STR_vs_NFC", "NFCS_vs_STR")}) for L in EVAL), flush=True)
        del E
    PARTS.mkdir(parents=True, exist_ok=True); (PARTS / f"{split}_o{origin}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (M1)", "arms": ARMS, "grids": GRIDS, "margin": MARGIN,
           "steps": dict(max=STEPS_MAX, eval_every=EVAL_EVERY, patience=PATIENCE, lr=LR, frac=FRAC, hidden=HIDDEN, val_fold=VAL_FOLD)}
    keys = {(s, o): f"{s}_origin_{o}" for s in SPLITS for o in ORIGINS}
    for (s, o), k in keys.items():
        out[k] = json.loads((PARTS / f"{s}_o{o}.json").read_text())
    SD = [str(x) for x in SEEDS]
    rep = max(out[k]["seeds"][sd]["reproduces_stored_STR_vs_IND_maxdiff"] for k in keys.values() for sd in SD)
    G_ = lambda s, o, sd, L, c: out[keys[(s, o)]]["seeds"][sd]["lags"][f"L{L}"]["gains"][c]  # noqa: E731
    W_ = lambda s, o, sd, c: out[keys[(s, o)]]["seeds"][sd]["workload"]["gains"][c]  # noqa: E731
    al = lambda f: {s: bool(all(f(s, o, sd) for o in ORIGINS for sd in SD)) for s in SPLITS}  # noqa: E731
    out["decision"] = {
        "reproduces_J4_J11": bool(rep < 1e-12),
        "M1a_learned_fits_training_period_better": {k: {a: bool(out[k]["selection"][a]["chosen_val_nll"] < out[k]["str_val_nll"]) for a in GRIDS}
                                                    for k in keys.values()},
        "M1b_STR_noninferior_to_NFC_24_48h": al(lambda s, o, sd: all(G_(s, o, sd, L, "STR_vs_NFC")[1] > MARGIN for L in (24, 48))),
        "M1b_STR_noninferior_to_NFC_workload": al(lambda s, o, sd: W_(s, o, sd, "STR_vs_NFC")[1] > MARGIN),
        "M1c_STR_better_than_NFC_48h": al(lambda s, o, sd: G_(s, o, sd, 48, "STR_vs_NFC")[1] > 0),
        "M1c_NFC_better_than_STR_48h": al(lambda s, o, sd: G_(s, o, sd, 48, "STR_vs_NFC")[2] < 0),
        "M1d_NFCS_better_than_STR_48h": al(lambda s, o, sd: G_(s, o, sd, 48, "NFCS_vs_STR")[1] > 0),
        "M1d_NFCS_worse_than_STR_48h": al(lambda s, o, sd: G_(s, o, sd, 48, "NFCS_vs_STR")[2] < 0)}
    OUTN.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTN, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            for org in ORIGINS:
                run(sp, org, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
