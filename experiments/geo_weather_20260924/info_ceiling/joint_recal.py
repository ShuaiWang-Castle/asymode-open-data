"""J23 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): a conditional recalibration layer for the host's county marginals, alone and under
the dependence layer. Both splits, both origins, both scenario seeds. Rows, host, pools, normal scores, regions, pseudo-regions,
metrics, random numbers and bootstrap are those of J13 / J19; NSC is J13's, retrained exactly as in J13 / J19.
Recalibration: per lag, a location-scale model of the within-stratum normal score given the county state (scikit-learn gradient
boosting: 300 trees, learning rate 0.05, 31 leaves, >= 100 rows per leaf), fitted on the training rows (out-of-fold host residuals).
The scale model is fitted on out-of-fold squared errors of the mean model; mu and sigma of training rows are out-of-fold as well.
Arms:
  IND    the host's draws (stratum pools)
  INDM   IND's draws recalibrated per county and lag: z' = mu(x) + sigma(x) z on the pool's normal-score scale, mapped back through
         the pool's quantiles (keeps IND's cross-lag pairing)
  STR    J4 / J11's template coupling IND
  NSC    J13's NSC coupling IND;  NSCM  the same latents coupling INDM
  NSCS   NSC refitted (J13's configuration, steps and seed) on the standardized training scores (z - mu) / sigma, coupling INDM
  python joint_recal.py smoke        few storms, few steps: shapes and checks only, no readings
  python joint_recal.py run J4 0     one split x origin -> nfc_parts/J23_J4_o0.json
  python joint_recal.py collect      -> results/v1/info_ceiling/joint_recal.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_atc as ja  # noqa: E402
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, SEED, cover  # noqa: E402
from joint_struct import PAIR_CAP  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTR = RES / "joint_recal.json"
ARMS = ("IND", "INDM", "STR", "NSC", "NSCM", "NSCS")
COMP = (("NSCM", "NSC"), ("INDM", "IND"), ("NSCS", "NSCM"), ("NSCS", "NSC"), ("NSC", "IND"), ("NSCM", "IND"), ("NSCS", "IND"),
        ("NSCM", "INDM"), ("STR", "IND"))
HP = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0)
SPLITS, ORIGINS, SEEDS = ("J4", "J11"), (0, 12), (0, 1)


def location_scale(Xn, zl, fl, rw, rows_out, smoke):
    """Per lag: out-of-fold (mu, sigma) for the training rows rw and full-fit (mu, sigma) for rows_out."""
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    hp = dict(HP, max_iter=20) if smoke else HP; folds = np.unique(fl[rw]); nl = zl.shape[1]
    mu_tr, sg_tr = np.zeros((len(rw), nl)), np.ones((len(rw), nl)); mu_o, sg_o = np.zeros((len(rows_out), nl)), np.ones((len(rows_out), nl))
    for k in range(nl):
        y = zl[rw, k]; oof = np.empty(len(rw))
        for f in folds:
            a = fl[rw] != f; oof[~a] = HGB(**hp).fit(Xn[rw[a]], y[a]).predict(Xn[rw[~a]])
        e2 = (y - oof) ** 2; s_oof = np.empty(len(rw))
        for f in folds:
            a = fl[rw] != f; s_oof[~a] = HGB(loss="poisson", **hp).fit(Xn[rw[a]], e2[a]).predict(Xn[rw[~a]])
        mu_tr[:, k], sg_tr[:, k] = oof, np.sqrt(np.maximum(s_oof, 1e-3))
        mu_o[:, k] = HGB(**hp).fit(Xn[rw], y).predict(Xn[rows_out])
        sg_o[:, k] = np.sqrt(np.maximum(HGB(loss="poisson", **hp).fit(Xn[rw], e2).predict(Xn[rows_out]), 1e-3))
    return mu_tr, sg_tr, mu_o, sg_o


def run(split, origin, smoke):
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, origin, smoke); fl = R["fold"]
    elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, gains_ref = jn.stored(split, origin)
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); full = (rw, pi, pj, dd.astype(np.float32))
    models = ja.retrain_j13(split, origin, R, X, zt, full, fits, smoke); nsc = models["NSC"]; nsc.eval()
    te = np.flatnonzero(fl == jh.TEST); mu_tr, sg_tr, mu_te, sg_te = location_scale(Xn, zl, fl, rw, te, smoke)
    zs = np.full_like(zl, np.nan); zs[rw] = (zl[rw] - mu_tr) / sg_tr
    if smoke:
        cfg_n, i_n, st_n = js.GRIDS["NSC"][0], 0, 5
    else:
        cf = json.loads((jn.PARTS / f"J13_{split}_o{origin}.json").read_text())["selection"]["NSC"]["configs"]
        i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg_n, st_n = cf[i_n]["cfg"], cf[i_n]["best_step"]
    nscs = js.make_nsc(X.shape[1], cfg_n, fits["STR"])
    jn.train(nscs, X, torch.as_tensor(np.nan_to_num(zs), dtype=torch.float32), *full, cfg_n, st_n, val=None, seed=100 + i_n); nscs.eval()
    jev = [R["lags"].index(L) for L in EVAL]; res = (R["Y"] - R["pred"])[:, jev]; srt_pool = {s: np.sort(res[p], axis=0) for s, p in pools.items()}
    MU, SG = np.zeros((len(fl), len(EVAL))), np.ones((len(fl), len(EVAL))); MU[te], SG[te] = mu_te, sg_te
    out = dict(split=split, origin=origin, seeds={}, mean_abs_mu_test=np.abs(mu_te).mean(0).tolist(), mean_sigma_test=sg_te.mean(0).tolist(),
               nscs_globals=nscs.globals_(), nsc_globals=nsc.globals_())
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; jf.ARMS, jf.COMP = ARMS, COMP
    j19 = None if smoke else json.loads((jn.PARTS / f"J19_{split}_o{origin}.json").read_text())
    for sd in SEEDS:
        E, te_, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in ("INDM", "NSC", "NSCM", "NSCS"):
            E[a] = np.empty_like(E["IND"])
        storms_te = np.unique(R["g"][te]); use = storms_te; tt = te
        for i in tt:                                                    # recalibrate IND's draws county by county
            q = srt_pool[st[i]]; n = len(q); p_ = pos[i]; D = E["IND"][p_]               # float32 draws: rank them on the float32 pool
            for k in range(len(EVAL)):
                z = ndtri((np.minimum(np.searchsorted(q[:, k].astype(np.float32), D[:, k]), n - 1) + 0.5) / n)
                E["INDM"][p_, :, k] = q[np.minimum((ndtr(MU[i, k] + SG[i, k] * z) * n).astype(np.int64), n - 1), k]
        for s in use:
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; key = int(s) % (2 ** 31)
            rk = np.argsort(np.argsort(jn.latents(nsc, X, R, m, [base, key, 7]), axis=1), axis=1)
            rks = np.argsort(np.argsort(jn.latents(nscs, X, R, m, [base, key, 7]), axis=1), axis=1)
            sI, sM = np.sort(E["IND"][p_], axis=1), np.sort(E["INDM"][p_], axis=1)
            E["NSC"][p_] = np.take_along_axis(sI, rk, axis=1); E["NSCM"][p_] = np.take_along_axis(sM, rk, axis=1); E["NSCS"][p_] = np.take_along_axis(sM, rks, axis=1)
        cc = {}
        for k, L in enumerate(EVAL):
            j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = tt[np.isfinite(obs[tt])]
            cc[f"L{L}"] = {a: float(cover(np.clip(R["pred"][v, j][:, None] + E[a][pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None], obs[v])[0].mean())
                           for a in ("IND", "INDM")}
        if smoke:
            ok = all(np.array_equal(np.sort(E[a][pos[tt]], axis=1), np.sort(E[b_][pos[tt]], axis=1)) for a, b_ in (("NSC", "IND"), ("NSCM", "INDM"), ("NSCS", "INDM")))
            r = jf.one_lag(R, E, pos, tt, 48, SEED); w = jf.one_work(R, E, pos, tt, SEED + 7)
            print(f"  smoke {split} origin {origin} seed {sd}: finite {all(np.isfinite(E[a][pos[tt]]).all() for a in ARMS)} | couplings keep their marginals {ok} | "
                  f"county coverage keys {sorted(cc)} | score keys {sorted(r)} {sorted(w)}", flush=True)
            return out
        lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L) for L in EVAL}
        wk = jf.one_work(R, E, pos, te, SEED + 100 * origin + 7); G = lambda L, c: lags[f"L{L}"]["gains"][c]  # noqa: E731
        rep = max(abs(x - y) for L in EVAL for x, y in zip(G(L, "STR_vs_IND"), gains_ref[str(sd)][f"L{L}"]))
        rep19 = max([abs(G(L, "NSC_vs_IND")[0] - j19["seeds"][str(sd)]["lags"][f"L{L}"]["gains"]["NSC_vs_IND"][0]) for L in EVAL]
                    + [abs(wk["gains"]["NSC_vs_IND"][0] - j19["seeds"][str(sd)]["workload"]["gains"]["NSC_vs_IND"][0])])
        out["seeds"][str(sd)] = dict(lags=lags, workload=wk, county_coverage90=cc, reproduces_STR_vs_IND=rep, reproduces_J19_NSC_vs_IND=rep19)
        print(f"  {split} origin {origin} seed {sd}: reproduces {rep:.1e} / J19 {rep19:.1e} | county cov L48 {json.dumps({a: round(x, 3) for a, x in cc['L48'].items()})} | "
              + " | ".join(f"L{L} " + json.dumps({c: [round(100 * x, 2) for x in G(L, c)] for c in ("NSCM_vs_NSC", "INDM_vs_IND", "NSCS_vs_NSCM")}) for L in (24, 48))
              + " | work " + json.dumps({c: [round(100 * x, 2) for x in wk["gains"][c]] for c in ("NSCM_vs_NSC", "INDM_vs_IND", "NSCS_vs_NSCM")}), flush=True)
        del E
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J23_{split}_o{origin}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    parts = {(sp, o): json.loads((jn.PARTS / f"J23_{sp}_o{o}.json").read_text()) for sp in SPLITS for o in ORIGINS}
    S = [str(s) for s in SEEDS]
    G = lambda P, sd, c, L: (P["seeds"][sd]["workload"] if L == "w" else P["seeds"][sd]["lags"][f"L{L}"])["gains"][c]  # noqa: E731

    def three(P, c, L):
        v = [G(P, sd, c, L) for sd in S]
        return "better" if all(x[1] > 0 for x in v) else ("worse" if all(x[2] < 0 for x in v) else "tie")
    dec = {"reproduces": all(P["seeds"][sd]["reproduces_STR_vs_IND"] < 1e-9 and P["seeds"][sd]["reproduces_J19_NSC_vs_IND"] < 1e-5
                             for P in parts.values() for sd in S),
           "J23a_NSCM_better_than_NSC_peak_48h": {sp: all(G(parts[(sp, 0)], sd, "NSCM_vs_NSC", 48)[1] > 0 for sd in S) for sp in SPLITS},
           "J23b_INDM_better_than_IND_peak_48h": {sp: all(G(parts[(sp, 0)], sd, "INDM_vs_IND", 48)[1] > 0 for sd in S) for sp in SPLITS},
           "J23c_NSCS_vs_NSCM_peak": {sp: {"L48": three(parts[(sp, 0)], "NSCS_vs_NSCM", 48), "workload": three(parts[(sp, 0)], "NSCS_vs_NSCM", "w")} for sp in SPLITS},
           "J23d_plus12_NSCM_vs_NSC": {sp: {"L48": three(parts[(sp, 12)], "NSCM_vs_NSC", 48), "workload": three(parts[(sp, 12)], "NSCM_vs_NSC", "w")} for sp in SPLITS}}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J23)", "arms": ARMS, **{f"{sp}_origin_{o}": P for (sp, o), P in parts.items()}, "decision": dec}
    OUTR.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTR, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            run(sp, 0, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
