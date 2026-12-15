"""Exploratory, training period only (TX23; rows, folds, fold-4 protocol and NSC as TX20 marg_z.py). Which calibrated margin: the analog
margin (AN, K = 100, analogs from folds 0-3) or the out-of-fold LightGBM quantile host of D1' (QR; joint_qr_gbm.py, 13 levels,
rearranged, clipped to [0, 1.5], extended linearly to 0 and 1; its folds pool all years, so for these rows it was fitted on other
storms of every year, which favours QR). County margins: CRPS and randomized PIT tails. Regional: IND keeps the analog draws'
within-county ranks across lags for both margins (QR's 200 stratified draws reordered by AN-IND's ranks), NSC reorders either margin
by its latent ranks; regional CRPS, 90% coverage and PIT tails at 24 h, 48 h and on the workload."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from sklearn.neighbors import NearestNeighbors
import joint_holdout as jh
import joint_nfc as jn
from cal_lib import cov_full, draw, make, test_scores, train_t
from cohort_kernel import data
from joint_decision import TPTS, WTS
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs, regions
from joint_gap import EVAL, MDRAW, SEED, cover, crps
from joint_qr_gbm import OUTQ, TAUS
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
K = 100
R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
D = data(0, False)[0]; assert len(D) == len(R["g"])
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
jev = [R["lags"].index(L) for L in EVAL]; P4 = R["pred"][:, jev]; Y4 = R["Y"][:, jev]; te = np.flatnonzero(te_mask); trrows = np.flatnonzero(tr)
# QR quantile functions [rows, 4, 15] at TAU_EXT and its 200 stratified draws (ascending) per row and lag
TAU_EXT = np.r_[0.0, TAUS, 1.0]; zq = np.load(OUTQ(0)); assert zq["q"].shape[0] == len(R["g"]) and tuple(zq["jlags"]) == tuple(EVAL)
q = np.sort(zq["q"], axis=2); lo = q[:, :, 0] - (q[:, :, 1] - q[:, :, 0]) * TAUS[0] / (TAUS[1] - TAUS[0]); hi = q[:, :, -1] + (q[:, :, -1] - q[:, :, -2]) * (1 - TAUS[-1]) / (TAUS[-1] - TAUS[-2])
QE = np.clip(np.concatenate([lo[:, :, None], q, hi[:, :, None]], axis=2), 0, 1.5); u = (np.arange(MDRAW) + 0.5) / MDRAW
iu = np.clip(np.searchsorted(TAU_EXT, u, side="right") - 1, 0, len(TAU_EXT) - 2); wu = (u - TAU_EXT[iu]) / (TAU_EXT[iu + 1] - TAU_EXT[iu])
SQ = QE[te][:, :, iu] * (1 - wu) + QE[te][:, :, iu + 1] * wu; SQ = np.transpose(SQ, (0, 2, 1))           # [test rows, MDRAW, 4], ascending
# analog margin (TX20's K* = 100)
mu_, sd_ = P4[tr].mean(0), P4[tr].std(0); ZP = (P4 - mu_) / sd_; A4 = np.full((len(R["g"]), K), -1, np.int64)
for c in np.unique(R["bcls"][te]):
    qq = te[R["bcls"][te] == c]; ref = trrows[R["bcls"][trrows] == c]; _, ix = NearestNeighbors(n_neighbors=K).fit(ZP[ref]).kneighbors(ZP[qq]); A4[qq] = ref[ix]
fits, _ = jn.stored("J4", 0)
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zl4 = test_scores(R, zl, st, tr, te_mask & elig); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)
cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]; i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]


def pset(mask, cap_seed):
    rw_ = np.flatnonzero(mask & np.isfinite(zl4).all(1)); pi_, pj_, dd_ = pairs(R, mask)
    if len(pi_) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, cap_seed]).choice(len(pi_), PAIR_CAP, replace=False)); pi_, pj_, dd_ = pi_[kk], pj_[kk], dd_[kk]
    ok = np.isfinite(zl4[pi_]).all(1) & np.isfinite(zl4[pj_]).all(1); pi_, pj_, dd_ = pi_[ok], pj_[ok], dd_[ok]
    return rw_, pi_, pj_, dd_.astype(np.float32), (tabs[pj_] - tabs[pi_]).astype(np.float32)


P_in, P_v3, P_all = pset(tr & (fl < 3), 99), pset(tr & (fl == 3), 98), pset(tr, 99)
m0 = make("NSC", X.shape[1], cfg, fits["STR"]); bv, bt = train_t(m0, X, zt, *P_in, cfg, jn.STEPS_MAX, val=P_v3, seed=100 + i_n)
nsc = make("NSC", X.shape[1], cfg, fits["STR"]); train_t(nsc, X, zt, *P_all, cfg, max(bt, 1), val=None, seed=100 + i_n); nsc.eval()
pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te))


def rpit(S, y, rng):
    return (S < y[:, None]).mean(1) + (S == y[:, None]).mean(1) * rng.random(len(y))


for sd in (0, 1):
    S = {"AN-IND": np.empty((len(te), MDRAW, 4)), "QR-IND": np.empty((len(te), MDRAW, 4)), "AN-NSC": np.empty((len(te), MDRAW, 4)), "QR-NSC": np.empty((len(te), MDRAW, 4))}
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]
        U = ndtr(np.random.default_rng([SEED + sd, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)))
        j = A4[m][np.arange(len(m))[:, None], np.minimum((U * K).astype(np.int64), K - 1)]; San = Y4[j]                 # [n, MDRAW, 4]
        rk_an = np.argsort(np.argsort(San + 1e-9 * np.random.default_rng([SEED, 5, int(s) % (2 ** 31)]).random(San.shape), axis=1), axis=1)
        S["AN-IND"][p_] = San; S["QR-IND"][p_] = np.take_along_axis(SQ[p_], rk_an, axis=1)
        rk = np.argsort(np.argsort(draw(cov_full(nsc, X, R, m, tabs), [SEED + sd, int(s) % (2 ** 31), 7]), axis=1), axis=1)
        S["AN-NSC"][p_] = np.take_along_axis(np.sort(San, axis=1), rk, axis=1); S["QR-NSC"][p_] = np.take_along_axis(SQ[p_], rk, axis=1)
    if sd == 0:
        for k, L in enumerate(EVAL):
            ok = np.isfinite(Y4[te, k]); y = Y4[te[ok], k]
            for mg in ("AN", "QR"):
                Sk = S[f"{mg}-IND"][ok, :, k]; pc = rpit(Sk, y, np.random.default_rng(SEED + 41))
                print(f"county {L} h {mg}: CRPS {crps(Sk, y).mean():.5f} | PIT <.05 {np.mean(pc < .05):.3f} >.95 {np.mean(pc > .95):.3f} median {np.median(pc):.3f} | "
                      f"P(S=0) {(Sk <= 0).mean():.3f} vs observed {(y <= 0).mean():.3f} | mean width 10-90 {np.mean(np.quantile(Sk, .9, axis=1) - np.quantile(Sk, .1, axis=1)):.4f}", flush=True)
    for L in (24, 48, "w"):
        if L == "w":
            J = [R["lags"].index(x) for x in TPTS]; obs = R["Y"][:, J] * R["stock"][:, None]; v = te[np.isfinite(obs[te]).all(1)]
            y = WTS[0] * R["stock"][v] + (obs[v] * np.array(WTS[1:])).sum(1); st0 = 48.0 * R["stock"][v]

            def Sf(a):
                return WTS[0] * R["stock"][v][:, None] + sum(w * S[a][pos[v], :, k] * R["stock"][v][:, None] for k, w in enumerate(WTS[1:]))
        else:
            k = EVAL.index(L); obs = Y4[:, k] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]; st0 = R["stock"][v]

            def Sf(a):
                return S[a][pos[v], :, k] * R["stock"][v][:, None]
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + (L if L != "w" else 7)))
        bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm); TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
        rc, line = {}, []
        for a in S:
            Sa = Sf(a); TS = np.array([Sa[mm].sum(0) for mm in members]); pr = rpit(TS, TY, np.random.default_rng(SEED + 43)); r90, _ = cover(TS, TY)
            rcr = crps(TS, TY) / np.maximum(T0, 1.0); rc[a] = np.bincount(bi, rcr, minlength=len(bs))
            line.append(f"{a}: regional CRPS {rcr.mean():.4f} cov90 {r90.mean():.3f} PIT<.05 {np.mean(pr < .05):.3f} >.95 {np.mean(pr > .95):.3f}")
        g = {f"{x}_vs_{y_}": [round(100 * t, 2) for t in boot_gain(rc[x], rc[y_], np.random.default_rng(SEED + 2))]
             for x, y_ in (("QR-IND", "AN-IND"), ("QR-NSC", "AN-NSC"), ("AN-NSC", "AN-IND"), ("QR-NSC", "QR-IND"))}
        print(f"seed {sd} | {L} ({len(members)} regions):\n    " + "\n    ".join(line) + "\n    regional gains " + json.dumps(g), flush=True)
