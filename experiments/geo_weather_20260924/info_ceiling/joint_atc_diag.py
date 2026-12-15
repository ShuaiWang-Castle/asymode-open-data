"""J21 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): where the attention copula's peak-origin edge in J19 comes from. Peak origin, both
splits, both scenario seeds. J19's run is replicated call for call (same rows, models, random numbers), so every J19 arm and gain
reproduces; added:
  ATCL  ATC with D = 64 (J19's choice at the peak in both splits), the epoch cap raised from 40 to 160 and patience 6 (selection on
        fold 4, then refitted on all training folds for the selected number of epochs); the same scenario random numbers as ATC
  calibrated arms (suffix C): each arm's regional totals stretched about the region's median by a split-conformal factor (the rule of
        CONF in D2: the central 90% interval covers the observed total; per region-size bin 5-6, 7-9, 10-14, 15+ counties, and a bin
        with < 20 calibration regions uses the pooled factor), cross-fitted over two random halves of the test storms, so each
        region's factor comes from the other half's regions; the stretch is monotone, so it keeps the arm's ranks
Diagnostics (descriptive): (i) the NSC - ATC regional workload score difference by storm size (the 10 test storms with the most
counties, ranks 11-50, the rest); (ii) same-county correlation between lags, observed (PIT normal scores within IND's draws, which
carry every arm's marginal) vs each arm's implied; (iii) J19's same-region pair-correlation profile, with ATCL added.
  python joint_atc_diag.py smoke       few storms, few epochs: shapes and checks only, no readings
  python joint_atc_diag.py run J4      -> nfc_parts/J21_J4.json (and the models' weights)
  python joint_atc_diag.py collect     -> results/v1/info_ceiling/joint_atc_diag.json with the registered decisions
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_atc as ja  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
from joint_decision import TPTS, WTS  # noqa: E402
from joint_dyn import profile  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import boot_gain, pairs, regions  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from joint_struct import PAIR_CAP  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTD = RES / "joint_atc_diag.json"
ARMS = (*ja.ARMS, "ATCL")
EPOCHS_L, PAT_L, ALPHA, BINS, NCAL = 160, 6, 0.1, (5, 7, 10, 15), 20
RAW_COMP = (*ja.COMP, ("ATCL", "ATC"), ("NSC", "ATCL"), ("ATCL", "IND"), ("ATCL", "NFC"))
CAL_COMP = (("NSCC", "ATCC"), ("NSCC", "ATCLC"), ("NSCC", "NFCC"), ("NSCC", "INDC"), ("ATCC", "INDC"), ("ATCLC", "INDC"),
            ("NSCC", "NSC"), ("ATCC", "ATC"), ("INDC", "IND"), ("NFCC", "NFC"))
CLASSES = (("top10", 0, 10), ("rank11_50", 10, 50), ("rest", 50, None))
SPLITS, SEEDS = ("J4", "J11"), (0, 1)


def qhat(s):
    s = np.sort(s); k = math.ceil((len(s) + 1) * (1 - ALPHA))
    return float(s[min(k, len(s)) - 1])


def fit_all(split, smoke):
    """J19's fitting sequence at the peak origin, call for call, then ATCL."""
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, 0, smoke); fl = R["fold"]
    elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, gains_ref = jn.stored(split, 0)
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); full = (rw, pi, pj, dd.astype(np.float32))
    models = ja.retrain_j13(split, 0, R, X, zt, full, fits, smoke)
    it_tr = ja.storm_items(R, Xn, zl, rw[fl[rw] != jn.VAL_FOLD]); it_va = ja.storm_items(R, Xn, zl, rw[fl[rw] == jn.VAL_FOLD])
    it_all = ja.storm_items(R, Xn, zl, rw)
    sel = []
    for c, cfg in enumerate(ja.GRID[:1] if smoke else ja.GRID):
        h = ja.train_atc(ja.make_atc(Xn.shape[1], cfg), it_tr, 2 if smoke else ja.EPOCHS, val_items=it_va, seed=c); sel.append(dict(cfg=cfg, **h))
    bi = min(range(len(sel)), key=lambda i: sel[i]["best_val"]); cfg = sel[bi]["cfg"]
    atc = ja.make_atc(Xn.shape[1], cfg); ja.train_atc(atc, it_all, 1 if smoke else max(1, sel[bi]["best_epoch"]), val_items=None, seed=100 + bi)
    atc.eval(); models["ATC"] = atc
    rep_sel = None
    if not smoke:
        j19 = json.loads((jn.PARTS / f"J19_{split}_o0.json").read_text())["selection"]["configs"]
        rep_sel = max(max(abs(a["best_val"] - b_["best_val"]), abs(a["best_epoch"] - b_["best_epoch"])) for a, b_ in zip(sel, j19))
        print(f"  {split} J19's ATC selection reproduced: max |diff| {rep_sel:.1e}", flush=True)
    cfg_l = ja.GRID[0] if smoke else dict(D=64); pat0 = ja.PAT; ja.PAT = PAT_L
    torch.manual_seed(SEED + 1000); m = ja.make_atc(Xn.shape[1], cfg_l)
    hl = ja.train_atc(m, it_tr, 3 if smoke else EPOCHS_L, val_items=it_va, seed=1001); ja.PAT = pat0
    print(f"  {split} ATCL: best epoch {hl['best_epoch']} of at most {EPOCHS_L}" + ("" if smoke else f", val {hl['best_val']:.5f}"), flush=True)
    torch.manual_seed(SEED + 1100); atcl = ja.make_atc(Xn.shape[1], cfg_l)
    ja.train_atc(atcl, it_all, 1 if smoke else max(1, hl["best_epoch"]), val_items=None, seed=1101); atcl.eval(); models["ATCL"] = atcl
    return R, st, pools, fits, gains_ref, Xn, X, models, dict(atc=dict(chosen=cfg, configs=sel), atcl=dict(cfg=cfg_l, **hl), reproduces_J19_selection=rep_sel)


def target(R, E, pos, te, L):
    """(rows, observed values, scenario function, stock) of J19's 48 h / workload scores (joint_flex.one_lag / one_work)."""
    if L == "w":
        J = [R["lags"].index(x) for x in TPTS]; stock = R["stock"]; obs = R["Y"][:, J] * stock[:, None]
        v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]; y = WTS[0] * stv + (obs[v] * np.array(WTS[1:])).sum(1)

        def Sf(a):
            acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
            for k, (w, j) in enumerate(zip(WTS[1:], J)):
                acc = acc + w * np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            return acc
        return v, y, Sf, 48.0 * stv
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]
    v = te[np.isfinite(obs[te])]; pv = pos[v]; stv = R["stock"][v]
    return v, obs[v], (lambda a: np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]), stv


def calibrate(TS, TY, r_storm, members, key):
    """Cross-fitted split-conformal stretch of every arm's regional totals over two random halves of the storms."""
    us = np.unique(r_storm); half = np.zeros(len(us), int); half[np.random.default_rng(key).permutation(len(us))[: len(us) // 2]] = 1
    fr = half[np.searchsorted(us, r_storm)]; nb = np.searchsorted(BINS, [len(mm) for mm in members], side="right") - 1
    out, fac_out, cal_ok = {}, {}, True
    for a, T in TS.items():
        q05, md, q95 = np.quantile(T, [ALPHA / 2, 0.5, 1 - ALPHA / 2], axis=1)
        s = np.maximum((md - TY) / np.maximum(md - q05, 1e-9), (TY - md) / np.maximum(q95 - md, 1e-9)); fac = np.full(len(TY), np.nan); fq = {}
        for f in (0, 1):
            for j in range(len(BINS)):
                tg = (fr == f) & (nb == j)
                if not tg.any():
                    continue
                c = s[(fr != f) & (nb == j)]
                if len(c) < NCAL:
                    c = s[fr != f]
                fac[tg] = qhat(c); fq[f"{f}_{j}"] = fac[tg][0]; cal_ok &= bool(np.mean(c <= fac[tg][0]) >= 1 - ALPHA)
        out[a + "C"] = np.clip(md[:, None] + fac[:, None] * (T - md[:, None]), 0, None); fac_out[a] = fq
    return out, fac_out, cal_ok


def by_size(rc, bs, size_of, x, y_, seed):
    """Per storm-size class: the class's share of sum(x - y) and its gain of x over y."""
    order = np.lexsort((bs, -size_of)); rank = np.empty(len(bs), int); rank[order] = np.arange(len(bs)); tot = (rc[x] - rc[y_]).sum(); out = {}
    for name, lo, hi in CLASSES:
        msk = (rank >= lo) & (rank < (hi if hi is not None else len(bs)))
        out[name] = dict(storms=int(msk.sum()), counties=int(size_of[msk].sum()), share_of_difference=float((rc[x][msk] - rc[y_][msk]).sum() / tot),
                         share_of_score=float(rc[y_][msk].sum() / rc[y_].sum()),
                         gain=boot_gain(rc[x][msk], rc[y_][msk], np.random.default_rng(seed)) if msk.sum() >= 2 else None)
    return out


def crosslag(R, E, pos, te, rng):
    """Same-county correlation between lags: observed PIT normal scores (within IND's draws) vs each arm's implied (rank scores)."""
    J = [R["lags"].index(x) for x in TPTS]; stock = R["stock"]; obs = R["Y"][:, J] * stock[:, None]
    v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]; ob = obs[v]
    ref = ndtri((np.arange(MDRAW) + 0.5) / MDRAW); vz = float((ref ** 2).mean()); pr = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    val = lambda arm, k: np.clip(R["pred"][v, J[k]][:, None] + E[arm][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]  # noqa: E731
    zo = np.empty((len(v), 4))
    for k in range(4):
        D = val("IND", k); lo, eq = (D < ob[:, k][:, None]).sum(1), (D == ob[:, k][:, None]).sum(1)
        zo[:, k] = ndtri((lo + rng.random(len(v)) * (eq + 1)) / (MDRAW + 1))
    out = dict(rows=int(len(v)), observed={f"{TPTS[a]}-{TPTS[b]}": float(np.corrcoef(zo[:, a], zo[:, b])[0, 1]) for a, b in pr})
    for arm in ARMS:
        Z = np.empty((len(v), MDRAW, 4))
        for k in range(4):
            D = val(arm, k); Z[:, :, k] = ref[np.argsort(np.lexsort((rng.random(D.shape), D), axis=1), axis=1)]
        out[arm] = {f"{TPTS[a]}-{TPTS[b]}": float(((Z[:, :, a] * Z[:, :, b]).mean(1) / vz).mean()) for a, b in pr}
    return out


def run(split, smoke):
    import torch
    R, st, pools, fits, gains_ref, Xn, X, models, sel = fit_all(split, smoke)
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}
    out = dict(split=split, origin=0, selection=sel, seeds={}, atcl_parameters=int(sum(p.numel() for p in models["ATCL"].parameters())))
    j19 = None if smoke else json.loads((jn.PARTS / f"J19_{split}_o0.json").read_text())
    for sd in SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in models:
            E[a] = np.empty_like(E["IND"])
        storms_te = np.unique(R["g"][te])
        for s in (storms_te[:40] if smoke else storms_te):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            for a, mdl in models.items():
                lat = ja.atc_latents(mdl, Xn, R, m, [base, key, 11]) if a in ("ATC", "ATCL") else jn.latents(mdl, X, R, m, [base, key, 7])
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
        if smoke:
            te = te[np.isin(R["g"][te], storms_te[:40])]
        cnt = dict(zip(*np.unique(R["g"][te], return_counts=True))); res = {}; rep = 0.0; cal_all = True; med_ok = True
        for L in (*EVAL, "w"):
            rs = SEED + (7 if L == "w" else L); v, y, Sf, st0 = target(R, E, pos, te, L)
            members, r_storm, pseudo, _ = regions(R, v, np.random.default_rng(rs)); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
            ps = lambda vals: np.bincount(bi, vals, minlength=len(bs))  # noqa: E731
            TY = np.array([y[mm].sum() for mm in members]); T0 = np.maximum(np.array([st0[mm].sum() for mm in members]), 1.0)
            SS = {a: Sf(a) for a in ARMS}; TS = {a: np.array([SS[a][mm].sum(0) for mm in members]) for a in ARMS}
            TC, facs, cal_ok = calibrate(TS, TY, r_storm, members, [SEED, 21, sd]); cal_all &= cal_ok
            med_ok &= all(np.allclose(np.median(TC[a + "C"], 1), np.clip(np.median(TS[a], 1), 0, None)) for a in ARMS)
            allT = {**TS, **TC}; rc = {a: ps(crps(T, TY) / T0) for a, T in allT.items()}
            cov = {a: float(cover(T, TY)[0].mean()) for a, T in allT.items()}
            gains = {f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], np.random.default_rng(rs + 2)) for x, y_ in (*RAW_COMP, *CAL_COMP)}
            e = dict(regions=len(members), storms=len(bs), coverage90=cov, rcrps={a: float(v_.sum() / len(members)) for a, v_ in rc.items()},
                     gains=gains, conformal_factors=facs)
            if L == "w" or L == 48:
                size_of = np.array([cnt[s_] for s_ in bs])
                e["by_storm_size"] = {f"{x}_vs_{y_}": by_size(rc, bs, size_of, x, y_, rs + 5) for x, y_ in (("NSC", "ATC"), ("NSC", "ATCL"), ("NSCC", "ATCC"))}
            if L != "w":
                e["pair_correlation"] = profile(SS, y, members, np.random.default_rng(rs + 3))
            if j19 is not None:
                ref = j19["seeds"][str(sd)]["workload" if L == "w" else "lags"]
                ref = ref if L == "w" else ref[f"L{L}"]
                rep = max(rep, max(abs(a_ - b_) for c in ref["gains"] for a_, b_ in zip(gains[c], ref["gains"][c])))
            res["workload" if L == "w" else f"L{L}"] = e
        res["crosslag"] = crosslag(R, E, pos, te, np.random.default_rng([SEED, 33, sd])); res["reproduces_J19_gains"] = rep
        out["seeds"][str(sd)] = res
        if smoke:
            ok = all(np.array_equal(np.sort(E[a][pos[te]], axis=1), np.sort(E["IND"][pos[te]], axis=1)) for a in models)
            print(f"  smoke {split} seed {sd}: finite {all(np.isfinite(E[a][pos[te]]).all() for a in ARMS)} | arms keep IND's draws {ok} | calibration "
                  f"coverage >= 0.9 on every calibration set {cal_all} | calibrated medians = raw medians {med_ok} | keys {sorted(res)} | "
                  f"crosslag rows {res['crosslag']['rows']}", flush=True)
            continue
        w = res["workload"]["gains"]; l48 = res["L48"]["gains"]
        print(f"  {split} seed {sd}: reproduces J19 {rep:.1e} | calibration ok {cal_all} | work " + json.dumps(
            {c: [round(100 * x, 2) for x in w[c]] for c in ("NSC_vs_ATC", "ATCL_vs_ATC", "NSC_vs_ATCL", "NSCC_vs_ATCC", "NSCC_vs_NSC", "ATCC_vs_ATC")})
            + " | L48 " + json.dumps({c: [round(100 * x, 2) for x in l48[c]] for c in ("ATCL_vs_ATC", "NSC_vs_ATCL", "NSCC_vs_ATCC")}), flush=True)
        del E
    if not smoke:
        jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J21_{split}.json").write_text(json.dumps(out, indent=1))
        torch.save({a: m.state_dict() for a, m in models.items()}, jn.PARTS / f"J21_{split}_models.pt")
    return out


def collect():
    parts = {sp: json.loads((jn.PARTS / f"J21_{sp}.json").read_text()) for sp in SPLITS}
    G = lambda sp, sd, c, L: parts[sp]["seeds"][sd]["workload" if L == "w" else f"L{L}"]["gains"][c]  # noqa: E731
    S = [str(s) for s in SEEDS]

    def three(sp, c, L):
        v = [G(sp, sd, c, L) for sd in S]
        return "better" if all(x[1] > 0 for x in v) else ("worse" if all(x[2] < 0 for x in v) else "tie")
    ni = lambda sp, c: all(G(sp, sd, c, 48)[1] > ja.MARGIN_L and G(sp, sd, c, "w")[1] > ja.MARGIN_W for sd in S)  # noqa: E731
    dec = {"reproduces_J19": all(parts[sp]["seeds"][sd]["reproduces_J19_gains"] < 1e-9 and parts[sp]["selection"]["reproduces_J19_selection"] < 1e-9
                                 for sp in SPLITS for sd in S),
           "J21a_NSCC_noninferior_to_ATCC_peak": {sp: ni(sp, "NSCC_vs_ATCC") for sp in SPLITS},
           "J21b_ATCL_vs_ATC_peak": {sp: {"L48": three(sp, "ATCL_vs_ATC", 48), "workload": three(sp, "ATCL_vs_ATC", "w")} for sp in SPLITS},
           "J21c_NSC_noninferior_to_ATCL_peak": {sp: ni(sp, "NSC_vs_ATCL") for sp in SPLITS},
           "J21d_NSCC_noninferior_to_ATCLC_peak": {sp: ni(sp, "NSCC_vs_ATCLC") for sp in SPLITS}}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J21)", "arms": ARMS, "margins": dict(lags=ja.MARGIN_L, workload=ja.MARGIN_W),
           **{sp: P for sp, P in parts.items()}, "decision": dec}
    OUTD.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTD, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            run(sp, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
