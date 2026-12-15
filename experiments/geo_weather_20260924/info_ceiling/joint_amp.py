"""J15 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): does the learned copula separate the two mechanisms the theory predicts?
A county's amplitudes are identified only up to a common factor (correlations are invariant to scaling all of county i's terms),
so the tests use ratios:
  pi_i = s_i^2 / V_i(48)        the share of the county's 48 h score variance carried by the shared clock;
                                Proposition A (i): demographic (binomial) noise shrinks like 1/N0 and environmental noise does not, so pi
                                rises with the county's outage size N0 at the origin
  r_i  = log(e_i / s_i)         the congestion slope relative to the shared clock; Corollary 16.1: e_i / s_i = (sigma_e / sigma_s)
                                sqrt(g(b_i)), g(b) = b / (b + b_h), rising with the regional burden b and free of N0
NSC (J13's final model at the peak origin, retrained with J13's chosen configuration, steps and seed) is evaluated on the test
counties of J4 and J11. Statistics (storm-cluster bootstrap, 1000 draws):
  a  Spearman(pi, N0) within burden classes, averaged with class weights
  b  Spearman(r, b) within outage-size terciles, averaged with tercile weights
  descriptive: the same with the classes swapped (pi on b within size terciles; r on N0 within burden classes); OLS of logit pi
  and r on standardized log N0 and log(b + 1e-4); the same pi statistic for NFC (M1's final model, retrained); class means against
  J13's stored amplitudes (reproduction)
  python joint_amp.py smoke      small subset, few steps: shapes and checks only, no readings
  python joint_amp.py            -> results/v1/info_ceiling/joint_amp.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import rankdata

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, SEED  # noqa: E402
from joint_struct import PAIR_CAP  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTA, SPLITS, NB = RES / "joint_amp.json", ("J4", "J11"), 1000


def models(split, smoke):
    """J13's final NSC and M1's final NFC for the split at the peak origin (same configuration, steps and seed as there)."""
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, 0, smoke); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, _ = jn.stored(split, 0)
    X = torch.as_tensor(jn.features(R, tr)); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    full = (np.flatnonzero(tr & np.isfinite(zl).all(1)), pi, pj, dd.astype(np.float32)); out = {}
    for arm, src, grid in (("NSC", "J13_", js.GRIDS["NSC"]), ("NFC", "", jn.GRIDS["NFC"])):
        if smoke:
            cfg, i_, steps = grid[0], 0, 5
        else:
            cf = json.loads((jn.PARTS / f"{src}{split}_o0.json").read_text())["selection"][arm]["configs"]
            i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg, steps = cf[i_]["cfg"], cf[i_]["best_step"]
        mdl = js.make_nsc(X.shape[1], cfg, fits["STR"]) if arm == "NSC" else jn.make_model(X.shape[1], cfg, jn.start(cfg, fits["STR"], i_))
        jn.train(mdl, X, zt, *full, cfg, steps, val=None, seed=100 + i_); out[arm] = mdl
    return R, b, X, out


def within(x, y, strata):
    """Spearman correlation of x and y within each stratum, averaged with stratum weights."""
    tot, w = 0.0, 0
    for k in np.unique(strata):
        m = strata == k
        if m.sum() < 10:
            continue
        rx, ry = rankdata(x[m]), rankdata(y[m]); c = np.corrcoef(rx, ry)[0, 1]
        if np.isfinite(c):
            tot += c * m.sum(); w += m.sum()
    return tot / max(w, 1)


def one(split, smoke):
    import torch
    R, b, X, M = models(split, smoke); te = np.flatnonzero(R["fold"] == jh.TEST); nsc, nfc = M["NSC"], M["NFC"]
    with torch.no_grad():
        s, e, u, c, v, psi = (t.double().numpy() for t in nsc.amps(X[torch.as_tensor(te)]))
        a, w, ps = (t.double().numpy() for t in nfc(X[torch.as_tensor(te)]))
    gl = nsc.globals_(); h48 = js.hump_np(gl["tau_d"], gl["tau_r"])[-1]
    V = s ** 2 + c ** 2 + e ** 2 + (u ** 2 + v ** 2) * h48 ** 2 + psi[:, -1]; pi_ = s ** 2 / V; r = np.log(e / s)
    a48, w48 = a[:, -1, :], w[:, -1, :]; pi_nfc = (a48 ** 2).sum(1) / ((a48 ** 2).sum(1) + (w48 ** 2).sum(1) + ps[:, -1])
    N0, bb, cls, g = R["stock"][te], b[te], np.clip(R["bcls"][te], 0, 2), R["g"][te]
    size3 = np.digitize(np.log(N0), np.quantile(np.log(N0), [1 / 3, 2 / 3]))
    def stats(ix):
        return dict(a=within(pi_[ix], N0[ix], cls[ix]), b=within(r[ix], bb[ix], size3[ix]), a_swap=within(pi_[ix], bb[ix], size3[ix]),
                    b_swap=within(r[ix], N0[ix], cls[ix]), a_NFC=within(pi_nfc[ix], N0[ix], cls[ix]))
    pt = stats(np.arange(len(te))); st_ids = np.unique(g); grp = {k: np.flatnonzero(g == k) for k in st_ids}
    rng = np.random.default_rng([SEED, 1500, SPLITS.index(split)]); boot = {k: [] for k in pt}
    for _ in range(20 if smoke else NB):
        for k, val in stats(np.concatenate([grp[k_] for k_ in rng.choice(st_ids, len(st_ids), replace=True)])).items():
            boot[k].append(val)
    ci = {k: [float(pt[k]), float(np.quantile(boot[k], .025)), float(np.quantile(boot[k], .975))] for k in pt}
    Z = lambda x: (x - x.mean()) / x.std()  # noqa: E731
    D = np.column_stack([np.ones(len(te)), Z(np.log(N0)), Z(np.log(bb + 1e-4))])
    ols = {nm: np.linalg.lstsq(D, y, rcond=None)[0][1:].round(4).tolist() for nm, y in (("logit_pi", np.log(pi_ / (1 - pi_))), ("r", r))}
    j13 = None if smoke else json.loads((jn.PARTS / f"J13_{split}_o0.json").read_text())["amplitudes_test"]["NSC"]
    cm = {str(k): dict(s=float(s[cls == k].mean()), e=float(e[cls == k].mean()), pi=float(pi_[cls == k].mean()), pi_NFC=float(pi_nfc[cls == k].mean()),
                       r=float(r[cls == k].mean())) for k in range(3) if (cls == k).any()}
    rep = None if smoke else max(abs(cm[k][q] / j13[k][q] - 1) for k in cm for q in ("s", "e"))
    out = dict(split=split, test_rows=int(len(te)), stats=ci, ols_std=ols, class_means=cm, reproduces_J13_amplitudes_maxrel=rep, NSC_globals=gl)
    print(f"  {'smoke ' if smoke else ''}{split}: finite {np.isfinite(np.r_[pi_, r, pi_nfc]).all()} | pi in (0,1) {bool(((pi_ > 0) & (pi_ < 1)).all())} | rows {len(te)}"
          + ("" if smoke else f" | reproduces J13 {rep:.1e} | " + json.dumps({k: [round(x, 3) for x in v] for k, v in ci.items()}) + " | ols " + json.dumps(ols)), flush=True)
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J15)", "bootstrap": NB}
    for sp in SPLITS:
        out[sp] = one(sp, smoke)
    if smoke:
        return
    out["decision"] = {"J15a_shared_share_rises_with_size": {sp: bool(out[sp]["stats"]["a"][1] > 0) for sp in SPLITS},
                       "J15b_slope_to_clock_rises_with_burden": {sp: bool(out[sp]["stats"]["b"][1] > 0) for sp in SPLITS}}
    OUTA.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTA, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
