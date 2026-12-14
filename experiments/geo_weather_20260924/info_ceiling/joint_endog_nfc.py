"""J12 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): the theory-derived endogenous-sharing template (J6, Corollary 16.1; six
parameters) against M1's learned copulas (NFC, NFCS; about 8k parameters) on both held-out periods, with the rows, marginals,
regions, random numbers and bootstrap of J4 / J6 / J11 / M1.
  STR   J4 / J11's four-parameter template (stored fits)
  STRB  J6's template: STR + s_e sqrt(g_i g_j) K_ij L L' / 48^2, g = b / (b + b_h), b the county's regional burden at the peak.
        J4 split: J6's stored fit (2018-2022). J11 split: fitted here by J6's procedure on sample I's training pairs (2018-2025);
        period III's burden comes from its own cache (stage b150). J6's random numbers.
  NFC, NFCS  M1's selected configurations, retrained exactly as in M1 (same starts, steps, seeds, pairs).
Checks: STR_vs_IND reproduces J4 / J11, STRB_vs_STR reproduces J6 on the J4 split, STR_vs_NFC and NFCS_vs_STR reproduce M1.
  AO_EVIDENCE_CACHE=<period-III cache> python joint_endog_nfc.py b150   period III's burden, row-aligned with J11's rows
  python joint_endog_nfc.py smoke        few storms, few steps: shapes and checks only, no readings
  python joint_endog_nfc.py run J11 0    one split x origin -> nfc_parts/J12_J11_o0.json
  python joint_endog_nfc.py collect      -> results/v1/info_ceiling/joint_endog_nfc.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_period3 import P3  # noqa: E402
from restoration_curves import CACHE_DIR, RES  # noqa: E402

OUTB = RES / "joint_endog_nfc.json"
ARMS = ("IND", "STR", "STRB", "NFC", "NFCS")
COMP = (("STRB", "STR"), ("STRB", "NFC"), ("STRB", "NFCS"), ("STR", "NFC"), ("NFCS", "STR"), ("STRB", "IND"), ("NFC", "IND"), ("STR", "IND"))
SPLITS, ORIGINS, SEEDS, MARGIN = ("J4", "J11"), (0, 12), (0, 1), -0.0025


def b150():
    assert CACHE_DIR == P3, "b150 runs in the period-III cache"
    from cohort_kernel import data
    for o in ORIGINS:
        b = data(o, False)[0].b150.to_numpy(float); n = len(np.load(P3 / f"j11_rows_o{o}.npz")["g"])
        assert len(b) == n and np.isfinite(b).all()
        np.save(P3 / f"j12_b150_o{o}.npy", b); print(f"origin {o}: period-III burden rows {n}", flush=True)


def rows_b(split, origin, smoke):
    """J4 / J11 rows and the county burden b150 in the same order (smoke: the M1 smoke subset)."""
    import joint_holdout as jh
    from cohort_kernel import data
    from joint_field import rows
    from joint_period3 import combine, load_p3
    b = data(origin, False)[0].b150.to_numpy(float)
    if split == "J4":
        R = jh.rows_h(origin, False)
    else:
        R, _ = combine(rows(origin, False), load_p3(origin, False), jh.TEST); b = np.concatenate([b, np.load(P3 / f"j12_b150_o{origin}.npy")])
    assert len(b) == len(R["g"]) and np.isfinite(b).all()
    if smoke:
        keep = np.concatenate([np.unique(R["g"][R["fold"] == jh.TEST])[:400], np.unique(R["g"][R["fold"] < jh.TEST])[:500]])
        sel = np.isin(R["g"], keep); R = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in R.items()}; b = b[sel]
    return R, b


def by_class(R, E, pos, te, L, rng_seed):
    """Regions by median burden class (>= 30 regions): STRB vs NFC and vs STR, and the pair-correlation profile (descriptive)."""
    import joint_flex as jf
    from joint_dyn import profile
    from joint_field import boot_gain, regions
    from joint_gap import EVAL, crps
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]; pv = pos[v]
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(rng_seed)); st0 = R["stock"][v]
    SS = {a: np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * st0[:, None] for a in jf.ARMS}
    TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
    per = {a: crps(np.array([SS[a][mm].sum(0) for mm in members]), TY) / np.maximum(T0, 1.0) for a in SS}
    cls = np.array([int(np.median(R["bcls"][v[mm]])) for mm in members]); out = {}
    for c in range(3):
        mk = cls == c
        if mk.sum() < 30:
            continue
        bsc = np.unique(r_storm[mk]); bic = np.searchsorted(bsc, r_storm[mk]); agg = lambda a: np.bincount(bic, per[a][mk], minlength=len(bsc))  # noqa: E731
        out[str(c)] = dict(regions=int(mk.sum()), STRB_vs_NFC=boot_gain(agg("STRB"), agg("NFC"), np.random.default_rng(rng_seed + 4)),
                           STRB_vs_STR=boot_gain(agg("STRB"), agg("STR"), np.random.default_rng(rng_seed + 4)),
                           NFC_vs_STR=boot_gain(agg("NFC"), agg("STR"), np.random.default_rng(rng_seed + 4)),
                           pair_correlation=profile(SS, y, [members[q] for q in np.flatnonzero(mk)], np.random.default_rng(rng_seed + 5)))
    return out


def run(split, origin, smoke):
    import torch
    import joint_flex as jf
    import joint_holdout as jh
    import joint_nfc as jn
    from joint_endog import fit_endog
    from joint_field import pairs
    from joint_gap import EVAL, MDRAW, SEED
    from joint_struct import PAIR_CAP, T_STEPS, gmat_np
    torch.set_num_threads(2)
    R, b = rows_b(split, origin, smoke); TEST = jh.TEST; fl = R["fold"]
    elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, gains_ref = jn.stored(split, origin)
    if split == "J4":
        pB = json.load(open(RES / "joint_endog.json"))[f"origin_{origin}"]["fits"]["STRB"]
        j6 = {str(sd): {f"L{L}": json.load(open(RES / "joint_endog.json"))[f"origin_{origin}"]["seeds"][str(sd)][f"L{L}"]["gains"]["STRB_vs_STR"]
                        for L in EVAL} for sd in SEEDS}
    else:
        pB = fit_endog(zl, b, pi, pj, dd, 30 if smoke else T_STEPS); j6 = None
    X = torch.as_tensor(jn.features(R, tr)); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); full = (rw, pi, pj, dd.astype(np.float32))
    m1 = None if smoke else json.loads((jn.PARTS / f"{split}_o{origin}.json").read_text()); models = {}
    for arm in ("NFC", "NFCS"):
        if smoke:
            i_, cfg, steps = 0, jn.GRIDS[arm][0], 5
        else:
            cf = m1["selection"][arm]["configs"]; i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg, steps = cf[i_]["cfg"], cf[i_]["best_step"]
        mdl = jn.make_model(X.shape[1], cfg, jn.start(cfg, fits["STR"], i_)); jn.train(mdl, X, zt, *full, cfg, steps, val=None, seed=100 + i_); models[arm] = mdl
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; jf.ARMS, jf.COMP = ARMS, COMP; nl = len(EVAL); hv = np.array(EVAL, float) / EVAL[-1]
    out = dict(split=split, origin=origin, STRB_fit=pB, STRB_fitted_here=(split == "J11"), seeds={})
    for sd in SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in ("STRB", *models):
            E[a] = np.empty_like(E["IND"])
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            rs = np.random.default_rng([base, key, 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
            d = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); K = np.exp(-d / pB["ell"])
            Xs = np.random.default_rng([base, key, 7]).standard_normal((len(m), MDRAW))
            S = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(pB["ss"] * K + (pB["sc"] + 1e-9) * np.eye(len(m))), Xi,
                          np.linalg.cholesky(gmat_np(pB["theta"]) + 1e-12 * np.eye(nl)))
            gg = np.sqrt(b[m] / (b[m] + pB["bh"])); Le = np.linalg.cholesky(pB["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(len(m)))
            S = S + (Le @ Xs)[:, :, None] * hv[None, None, :]
            E["STRB"][p_] = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
            for a, mdl in models.items():
                lat = jn.latents(mdl, X, R, m, [base, key, 7])
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
        if smoke:
            ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("STRB", *models))
            r = jf.one_lag(R, E, pos, te, 48, SEED, extra=True); w = jf.one_work(R, E, pos, te, SEED + 7); bc = by_class(R, E, pos, te, 48, SEED)
            print(f"  smoke {split} origin {origin}: STRB fit finite {np.isfinite([v for k, v in pB.items() if k != 'nll']).all()} | arms keep IND's draws {ok}"
                  f" | keys {sorted(r)} {sorted(w)} | classes {sorted(bc)}", flush=True)
            return out
        lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=True) for L in EVAL}
        G = lambda L, c: lags[f"L{L}"]["gains"][c]  # noqa: E731
        m1s = m1["seeds"][str(sd)]["lags"]
        rep = dict(STR_vs_IND=max(abs(x - y) for L in EVAL for x, y in zip(G(L, "STR_vs_IND"), gains_ref[str(sd)][f"L{L}"])),
                   M1=max(abs(x - y) for L in EVAL for c in ("STR_vs_NFC", "NFCS_vs_STR") for x, y in zip(G(L, c), m1s[f"L{L}"]["gains"][c])),
                   J6=(max(abs(x - y) for L in EVAL for x, y in zip(G(L, "STRB_vs_STR"), j6[str(sd)][f"L{L}"])) if j6 else None))
        out["seeds"][str(sd)] = dict(lags=lags, workload=jf.one_work(R, E, pos, te, SEED + 100 * origin + 7),
                                     by_burden_class_L48=by_class(R, E, pos, te, 48, SEED + 100 * origin + 48), reproduces=rep)
        print(f"  {split} origin {origin} seed {sd}: reproduces {json.dumps({k: (None if v is None else float(f'{v:.1e}')) for k, v in rep.items()})} | "
              + " | ".join(f"L{L} " + json.dumps({c: [round(100 * x, 2) for x in G(L, c)] for c in ("STRB_vs_STR", "STRB_vs_NFC")}) for L in EVAL), flush=True)
        del E
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J12_{split}_o{origin}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    import joint_nfc as jn
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J12)", "arms": ARMS, "margin": MARGIN}
    for s in SPLITS:
        for o in ORIGINS:
            out[f"{s}_origin_{o}"] = json.loads((jn.PARTS / f"J12_{s}_o{o}.json").read_text())
    SD = [str(x) for x in SEEDS]
    G_ = lambda s, o, sd, c: out[f"{s}_origin_{o}"]["seeds"][sd]["lags"]["L48"]["gains"][c]  # noqa: E731
    rep = {k: max(out[f"{s}_origin_{o}"]["seeds"][sd]["reproduces"][k] or 0.0 for s in SPLITS for o in ORIGINS for sd in SD) for k in ("STR_vs_IND", "M1", "J6")}
    out["decision"] = {
        "reproduces": {k: bool(v < 1e-12) for k, v in rep.items()}, "reproduction_maxdiff": rep,
        "J12a_STRB_beats_STR_2014_2017_peak_48h": bool(all(G_("J11", 0, sd, "STRB_vs_STR")[1] > 0 for sd in SD)),
        "J12a_STRB_beats_STR_2014_2017_plus12_48h": bool(all(G_("J11", 12, sd, "STRB_vs_STR")[1] > 0 for sd in SD)),
        "J12b_STRB_noninferior_to_NFC_peak_48h": {s: bool(all(G_(s, 0, sd, "STRB_vs_NFC")[1] > MARGIN for sd in SD)) for s in SPLITS},
        "J12b_STRB_noninferior_to_NFCS_peak_48h": {s: bool(all(G_(s, 0, sd, "STRB_vs_NFCS")[1] > MARGIN for sd in SD)) for s in SPLITS},
        "J12c_STRB_noninferior_to_NFC_plus12_48h": {s: bool(all(G_(s, 12, sd, "STRB_vs_NFC")[1] > MARGIN for sd in SD)) for s in SPLITS}}
    OUTB.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTB, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "b150":
        b150()
    elif _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            for org in ORIGINS:
                run(sp, org, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
