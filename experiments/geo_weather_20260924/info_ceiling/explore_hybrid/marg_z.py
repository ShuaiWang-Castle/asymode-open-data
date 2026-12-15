"""Exploratory, training period only (TX20; rows, folds and fold-4 protocol as TX15 cal_mix.py, scores as TX19 marg_var.py).
TX19: the analog marginal (observed Y of the K training rows nearest in the four lead predictions, same burden class) calibrates the
county margins (PIT < 0.05 for 5-6% of counties against 16-26% for the residual pool) and cuts the regional 48 h CRPS by 16-22%; K = 100
beat K = 400 at 24 h and on the workload. Two questions before a registered held-out test:
  (1) K chosen without the regional scores: cross-fitted county CRPS of the analog marginal on training folds 0-3 (analogs from the
      other training folds), K in 25 ... 800;
  (2) does the dependence layer need refitting on normal scores consistent with the new margin? NSC fitted to the residual-pool scores
      (POOLz, as all registered tests) against NSC fitted to the analog PIT of each training row (cross-fitted analogs), ties at full
      restoration by mid-rank (ANmid) or at random (ANrand). Each NSC: steps chosen on fold 3, refitted on folds 0-3 (TX15 protocol)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr, ndtri
from sklearn.neighbors import NearestNeighbors
import joint_holdout as jh
import joint_nfc as jn
from cal_lib import cov_full, draw, make, test_scores, train_t
from cohort_kernel import data
from joint_decision import TPTS, WTS
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs, regions
from joint_gap import EVAL, MDRAW, SEED, cover, crps
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
KS = (25, 50, 100, 200, 400, 800)
R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
D = data(0, False)[0]; assert len(D) == len(R["g"])
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
jev = [R["lags"].index(L) for L in EVAL]; P4 = R["pred"][:, jev]; Y4 = R["Y"][:, jev]
te = np.flatnonzero(te_mask); trrows = np.flatnonzero(tr); assert np.isfinite(Y4[trrows]).all()
mu_, sd_ = P4[tr].mean(0), P4[tr].std(0); ZP = (P4 - mu_) / sd_


def nn_idx(ref, q, K):
    _, ix = NearestNeighbors(n_neighbors=min(K, len(ref))).fit(ZP[ref]).kneighbors(ZP[q])
    return ref[ix]


def crps_emp(Xs, y):
    """CRPS of the empirical distribution of each row of Xs (sorted along axis 1) at y."""
    K = Xs.shape[1]; w = (2 * np.arange(1, K + 1) - K - 1) / K ** 2
    return np.abs(Xs - y[:, None]).mean(1) - (Xs * w).sum(1)


# (1) cross-fitted analogs for training rows (analogs from the other training folds, same burden class), K up to 800
ACF = np.full((len(R["g"]), max(KS)), -1, np.int64)
for f in np.unique(fl[trrows]):
    for c in np.unique(R["bcls"][trrows]):
        q = trrows[(fl[trrows] == f) & (R["bcls"][trrows] == c)]; ref = trrows[(fl[trrows] != f) & (R["bcls"][trrows] == c)]
        if len(q):
            ix = nn_idx(ref, q, max(KS)); ACF[q, :ix.shape[1]] = ix
assert (ACF[trrows] >= 0).all()
sk = R["stock"][trrows]; res_k = {}
for K in KS:
    cr = np.stack([crps_emp(np.sort(Y4[ACF[trrows, :K], k], axis=1), Y4[trrows, k]) for k in range(4)], 1)
    res_k[K] = (cr.mean(), float((cr.mean(1) * sk).sum() / sk.sum()), cr.mean(0))
    print(f"(1) K {K}: cross-fitted county CRPS mean {res_k[K][0]:.5f} | customer-weighted {res_k[K][1]:.5f} | by lead "
          + " ".join(f"{x:.5f}" for x in res_k[K][2]), flush=True)
KSTAR = min(KS, key=lambda K: res_k[K][0]); print(f"(1) chosen K = {KSTAR} (mean county CRPS); customer-weighted choice "
                                                  f"{min(KS, key=lambda K: res_k[K][1])}", flush=True)

# analog marginal for fold-4 rows (analogs from all training folds)
A4 = np.full((len(R["g"]), KSTAR), -1, np.int64)
for c in np.unique(R["bcls"][te]):
    q = te[R["bcls"][te] == c]; ref = trrows[R["bcls"][trrows] == c]; ix = nn_idx(ref, q, KSTAR); A4[q, :ix.shape[1]] = ix
assert (A4[te] >= 0).all()

# (2) normal scores: residual pool (POOLz) and analog PIT of each training row (cross-fitted, K*), ties mid-rank or random
zl4 = test_scores(R, zl, st, tr, te_mask & elig)
Zs = {"POOLz": zl4}
for nm in ("ANmid", "ANrand"):
    z = np.full_like(zl4, np.nan); rng = np.random.default_rng([SEED, 61])
    for k in range(4):
        ref = np.sort(Y4[ACF[trrows, :KSTAR], k], axis=1); y = Y4[trrows, k]
        lo = (ref < y[:, None]).sum(1); hi = (ref <= y[:, None]).sum(1)
        p = (lo + hi) / 2.0 if nm == "ANmid" else lo + rng.random(len(y)) * (hi - lo)
        z[trrows, k] = ndtri((p + 0.5) / (KSTAR + 1.0))
    Zs[nm] = z
    print(f"(2) {nm}: training z mean {np.nanmean(z[trrows], 0).round(3)} sd {np.nanstd(z[trrows], 0).round(3)} | share of rows at full restoration "
          f"{(Y4[trrows] <= 0).mean(0).round(3)}", flush=True)


def pset(mask, cap_seed, z):
    rw_ = np.flatnonzero(mask & np.isfinite(z).all(1)); pi_, pj_, dd_ = pairs(R, mask)
    if len(pi_) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, cap_seed]).choice(len(pi_), PAIR_CAP, replace=False)); pi_, pj_, dd_ = pi_[kk], pj_[kk], dd_[kk]
    ok = np.isfinite(z[pi_]).all(1) & np.isfinite(z[pj_]).all(1); pi_, pj_, dd_ = pi_[ok], pj_[ok], dd_[ok]
    return rw_, pi_, pj_, dd_.astype(np.float32), (tabs[pj_] - tabs[pi_]).astype(np.float32)


Xn = jn.features(R, tr); X = torch.as_tensor(Xn)
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
models = {}
for nm, z in Zs.items():
    zt = torch.as_tensor(np.nan_to_num(z), dtype=torch.float32); P_in = pset(tr & (fl < 3), 99, z); P_v3 = pset(tr & (fl == 3), 98, z); P_all = pset(tr, 99, z)
    m0 = make("NSC", X.shape[1], cfg, fits["STR"]); bv, bt = train_t(m0, X, zt, *P_in, cfg, jn.STEPS_MAX, val=P_v3, seed=100 + i_n)
    mdl = make("NSC", X.shape[1], cfg, fits["STR"]); train_t(mdl, X, zt, *P_all, cfg, max(bt, 1), val=None, seed=100 + i_n); mdl.eval(); models[nm] = mdl
    with torch.no_grad():
        xs = X[torch.as_tensor(P_all[0][:5000])]; s2 = float((mdl.amps(xs)[0] ** 2).mean())
    print(f"(2) NSC on {nm}: fold-3 NLL {bv:.5f} at step {bt} | mean shared-clock amplitude^2 {s2:.3f}", flush=True)


def gen(sd):
    """IND draws [test rows, MDRAW, 4]: residual pool (joint_holdout.generate) and the analog marginal, from the same uniforms."""
    E0, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); out = {"POOL": E0["IND"], "AN": np.empty_like(E0["IND"])}
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]
        U = ndtr(np.random.default_rng([SEED + sd, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)))
        j = A4[m][np.arange(len(m))[:, None], np.minimum((U * KSTAR).astype(np.int64), KSTAR - 1)]
        Yj = Y4[j]; Ed = np.where(Yj <= 0, -P4[m][:, None, :] - 1e-3, Yj - P4[m][:, None, :]); out["AN"][p_] = Ed.astype(np.float32)
    return out, pos


def rpit(S, y, rng):
    return (S < y[:, None]).mean(1) + (S == y[:, None]).mean(1) * rng.random(len(y))


ARMS = (("POOL", None), ("POOL", "POOLz"), ("AN", None), ("AN", "POOLz"), ("AN", "ANmid"), ("AN", "ANrand"))
COMP = (("AN-IND", "POOL-IND"), ("AN-POOLz", "POOL-POOLz"), ("AN-POOLz", "AN-IND"), ("AN-ANmid", "AN-IND"), ("AN-ANrand", "AN-IND"),
        ("AN-ANmid", "AN-POOLz"), ("AN-ANrand", "AN-POOLz"), ("POOL-POOLz", "POOL-IND"))
for sd in (0, 1):
    EM, pos = gen(sd); E = {}
    for mg, zn in ARMS:
        E[f"{mg}-{zn or 'IND'}"] = EM[mg] if zn is None else np.empty_like(EM[mg])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]
        for zn, mdl in models.items():
            rk = np.argsort(np.argsort(draw(cov_full(mdl, X, R, m, tabs), [SEED + sd, int(s) % (2 ** 31), 7]), axis=1), axis=1)
            for mg, z2 in ARMS:
                if z2 == zn:
                    E[f"{mg}-{zn}"][p_] = np.take_along_axis(np.sort(EM[mg][p_], axis=1), rk, axis=1)
    for L in (24, 48, "w"):
        if L == "w":
            J = [R["lags"].index(x) for x in TPTS]; obs = R["Y"][:, J] * R["stock"][:, None]; v = te[np.isfinite(obs[te]).all(1)]
            y = WTS[0] * R["stock"][v] + (obs[v] * np.array(WTS[1:])).sum(1); st0 = 48.0 * R["stock"][v]

            def Sf(a):
                return WTS[0] * R["stock"][v][:, None] + sum(w * np.clip(R["pred"][v, j][:, None] + E[a][pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]
                                                         for k, (w, j) in enumerate(zip(WTS[1:], J)))
        else:
            k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]; st0 = R["stock"][v]

            def Sf(a):
                return np.clip(R["pred"][v, j][:, None] + E[a][pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + (L if L != "w" else 7)))
        bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm); TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
        rc, line = {}, []
        for a in E:
            S = Sf(a); pc = rpit(S, y, np.random.default_rng(SEED + 41)); cc = crps(S, y) / np.maximum(st0, 1.0)
            TS = np.array([S[mm].sum(0) for mm in members]); pr = rpit(TS, TY, np.random.default_rng(SEED + 43)); r90, _ = cover(TS, TY)
            rcr = crps(TS, TY) / np.maximum(T0, 1.0); rc[a] = np.bincount(bi, rcr, minlength=len(bs))
            line.append(f"{a}: county CRPS {cc.mean():.4f} PIT<.05 {np.mean(pc < .05):.3f} >.95 {np.mean(pc > .95):.3f} | regional CRPS {rcr.mean():.4f} cov90 {r90.mean():.3f} "
                        f"PIT<.05 {np.mean(pr < .05):.3f} >.95 {np.mean(pr > .95):.3f}")
        g = {f"{x}_vs_{y_}": [round(100 * t, 2) for t in boot_gain(rc[x], rc[y_], np.random.default_rng(SEED + 2))] for x, y_ in COMP}
        print(f"seed {sd} | {L} ({len(members)} regions):\n    " + "\n    ".join(line) + "\n    regional gains " + json.dumps(g), flush=True)
