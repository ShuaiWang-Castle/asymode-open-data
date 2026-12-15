"""Exploratory, training period only (TX15; same rows, folds, protocol, metrics and draws as TX14 cal_clock.py). TX14: the calendar
clock alone (NSCT) describes the pair correlations by |dt| and lead much better than NSC (TX14b cal_diag.py), but removes the small
positive dependence of pairs whose origins are days apart (observed 0.02-0.05 at |dt| >= 96 h; NSCT 0.00-0.01), which adds up in large
regions; its regional 48 h CRPS was 1% worse than NSC's and the workload +0.2% (n.s.). Its fitted clock is a random walk (theta 0.17 h),
so the window edges are sharp while the recorded origin (the hour of the county's peak) is noisy.
Candidates (all from cal_lib.py):
  NSCT    as TX14
  NSCTJ   NSCT with origin-time jitter: county i's clock starts at t_i + eps_i, eps_i ~ N(0, sigma^2) independent, sigma learned
  NSCM    aligned clock (NSC's, amplitude s) + calendar clock (own amplitude sc from the same MLP body); starts at an even split of
          STR's shared variance, so at dt = 0 it starts exactly at NSC's start
  NSCMJ   NSCM with the jitter on the calendar clock"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import torch
import joint_flex as jf
import joint_holdout as jh
import joint_nfc as jn
from agg_lib import storm_totals
from cal_lib import JIT, MIX, cov_full, draw, make, mean_nll_t, terms_t, test_scores, train_t
from cohort_kernel import data
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs
from joint_gap import EVAL, SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
ARMS = ("IND", "NSC", "NSCT", "NSCTJ", "NSCM", "NSCMJ")
R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
D = data(0, False)[0]; assert len(D) == len(R["g"])
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
Xn = jn.features(R, tr); X = torch.as_tensor(Xn)
zl4 = test_scores(R, zl, st, tr, te_mask & elig); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)


def pset(mask, cap_seed):
    rw_ = np.flatnonzero(mask & np.isfinite(zl4).all(1)); pi_, pj_, dd_ = pairs(R, mask)
    if len(pi_) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, cap_seed]).choice(len(pi_), PAIR_CAP, replace=False)); pi_, pj_, dd_ = pi_[kk], pj_[kk], dd_[kk]
    ok = np.isfinite(zl4[pi_]).all(1) & np.isfinite(zl4[pj_]).all(1); pi_, pj_, dd_ = pi_[ok], pj_[ok], dd_[ok]
    return rw_, pi_, pj_, dd_.astype(np.float32), (tabs[pj_] - tabs[pi_]).astype(np.float32)


P_in = pset(tr & (fl < 3), 99); P_v3 = pset(tr & (fl == 3), 98); P_all = pset(tr, 99); P_4 = pset(te_mask & elig, 97)
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
with torch.no_grad():                                                     # NSCM starts at NSC's start for simultaneous pairs
    m_a, m_b = make("NSC", X.shape[1], cfg, fits["STR"]), make("NSCM", X.shape[1], cfg, fits["STR"]); sel = np.arange(3000)
    z0 = np.zeros(len(sel), np.float32); t_a = terms_t(m_a, X, zt, P_in[0][:500], P_in[1][sel], P_in[2][sel], P_in[3][sel], z0)
    t_b = terms_t(m_b, X, zt, P_in[0][:500], P_in[1][sel], P_in[2][sel], P_in[3][sel], z0)
assert max(float((t_a[0] - t_b[0]).abs().max()), float((t_a[1] - t_b[1]).abs().max())) < 1e-5, "NSCM at dt = 0 must start at NSC"
models, info = {}, {}
for kind in ARMS[1:]:
    m0 = make(kind, X.shape[1], cfg, fits["STR"]); bv, bt = train_t(m0, X, zt, *P_in, cfg, jn.STEPS_MAX, val=P_v3, seed=100 + i_n)
    mdl = make(kind, X.shape[1], cfg, fits["STR"]); train_t(mdl, X, zt, *P_all, cfg, max(bt, 1), val=None, seed=100 + i_n); mdl.eval(); models[kind] = mdl
    with torch.no_grad():
        _, tx = terms_t(mdl, X, zt, P_4[0][:0], P_4[1], P_4[2], P_4[3], P_4[4]); txp = tx.mean((1, 2)).double().numpy()
        xs = X[torch.as_tensor(P_all[0][:5000])]; s2 = float((mdl.amps(xs)[0] ** 2).mean()); c2 = float((mdl.sc(xs) ** 2).mean()) if kind in MIX else 0.0
    info[kind] = dict(val3=bv, step=bt, nll4=mean_nll_t(mdl, X, zt, *P_4), txp=txp)
    extra = (f" | sigma {float(torch.exp(mdl.lsig)):.2f} h" if kind in JIT else "") + (f" | mean s^2 {s2:.3f}, sc^2 {c2:.3f}" if kind in MIX else f" | mean s^2 {s2:.3f}")
    print(f"{kind}: fold-3 best NLL {bv:.5f} at step {bt} | fold-4 composite NLL {info[kind]['nll4']:.5f} | globals "
          + json.dumps({k: round(v, 2) for k, v in mdl.globals_().items()}) + extra, flush=True)
adt = np.abs(P_4[4]); gs = R["g"][P_4[1]]
for kind in ARMS[2:]:
    dlt = info[kind]["txp"] - info["NSC"]["txp"]; cells = []
    for t0, t1 in ((0, 6), (6, 24), (24, 48), (48, 1e9)):
        s_ = (adt >= t0) & (adt < t1); cells.append(f"|dt| [{t0:g},{t1:g}): {dlt[s_].mean():+.5f}±{dlt[s_].std() / np.sqrt(max(s_.sum(), 1)):.5f}")
    us = np.unique(gs); rng = np.random.default_rng(SEED + 3); tot = pd.Series(dlt).groupby(gs).sum().reindex(us).to_numpy(); cnt = pd.Series(dlt).groupby(gs).size().reindex(us).to_numpy()
    bs = [tot[k].sum() / cnt[k].sum() for k in (rng.integers(0, len(us), len(us)) for _ in range(400))]
    print(f"fold-4 cross-county NLL {kind} - NSC: overall {dlt.mean():+.5f} storm-boot 95% [{np.quantile(bs, .025):+.5f}, {np.quantile(bs, .975):+.5f}] | " + " | ".join(cells), flush=True)
te = np.flatnonzero(fl == jh.TEST); jf.ARMS = ARMS
jf.COMP = (("NSCM", "NSC"), ("NSCMJ", "NSC"), ("NSCTJ", "NSC"), ("NSCT", "NSC"), ("NSCMJ", "NSCM"), ("NSC", "IND"))
for sd in (0, 1):
    E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); base = SEED + sd; E = {"IND": E["IND"]}
    for a_ in ARMS[1:]:
        E[a_] = np.empty_like(E["IND"])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = [base, int(s) % (2 ** 31), 7]
        for a_ in ARMS[1:]:
            Z = draw(cov_full(models[a_], X, R, m, tabs), key)
            E[a_][p_] = np.take_along_axis(srt, np.argsort(np.argsort(Z, axis=1), axis=1), axis=1)
    print(f"seed {sd}:", flush=True)
    for L in (24, 48, "w"):
        r = jf.one_lag(R, E, pos, te, L, SEED + L) if L != "w" else jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  regions {L}: {r['regions']} regions | " + " | ".join(f"{a_} cov {r['arms'][a_]['coverage90_region']:.3f}" for a_ in ARMS)
              + " | gains " + json.dumps({c: [round(100 * x, 2) for x in g] for c, g in r["gains"].items()}), flush=True)
        if L == 24:
            continue
        ids, T = storm_totals(R, E, pos, te, L, SEED + (L if L != "w" else 7), ARMS)
        g = {f"{a_}_vs_NSC": [round(100 * x, 2) for x in boot_gain(T[a_][:, 0], T["NSC"][:, 0], np.random.default_rng(SEED + 9))] for a_ in ARMS[2:]}
        print(f"  storm totals {L}: {len(ids)} storms | gains " + json.dumps(g), flush=True)
