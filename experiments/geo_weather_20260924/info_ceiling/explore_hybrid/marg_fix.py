"""Exploratory, training period only (TX18; rows, folds, protocol and NSC as TX16 pit_split.py). TX17: in both held-out periods and
at both origins the host marginals miss on the fast side only (randomized county PIT below 0.05 for 6-30% of counties, above 0.95 for
3-7%; regional IND totals below their 5% quantile in 10-34% of regions, above the 95% in 3-9%). Suspected cause: the marginals add a
residual of another county of the same stratum (burden class x tercile of the 12 h prediction) to the county's own prediction and clip
at zero, so a pool county that was fully restored (residual -pred_j) does not make this county fully restored unless pred_i <= pred_j.
(A) observed share of full restoration (Y = 0) against the marginal's P(S = 0), by lead and by tercile of the prediction.
(B) marginals (all share the IND uniform draws and the NSC latent ranks):
  POOL   current: own prediction + a residual from the stratum pool
  AN     analog: the observed Y of one of the K = 400 training rows nearest to the county in its four lead predictions (standardized),
         same burden class (no addition, no clipping; the four leads of one analog row stay together)
  LR     local residual: own prediction + the residual of one of the same K analogs, clipped as POOL
Scores on fold 4 for each marginal with IND and NSC dependence: county CRPS / stock and randomized-PIT tails; regional CRPS, 90% coverage
and PIT tails at 24 h, 48 h and on the workload; both scenario seeds."""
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
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
K_AN = 400
R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
D = data(0, False)[0]
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
jev = [R["lags"].index(L) for L in EVAL]; P4 = R["pred"][:, jev]; Y4 = R["Y"][:, jev]; RES = Y4 - P4
te = np.flatnonzero(te_mask)

# analog pools: K nearest training rows in the standardized four-lead prediction, same burden class
mu, sd = P4[tr].mean(0), P4[tr].std(0); Zp = (P4 - mu) / sd; trrows = np.flatnonzero(tr); AN = np.full((len(R["g"]), K_AN), -1, np.int64)
for c in np.unique(R["bcls"][te]):
    ref = trrows[R["bcls"][trrows] == c]; q = te[R["bcls"][te] == c]
    nn = NearestNeighbors(n_neighbors=min(K_AN, len(ref))).fit(Zp[ref]); _, ix = nn.kneighbors(Zp[q]); AN[q, :ix.shape[1]] = ref[ix]
assert (AN[te] >= 0).all()


def gen_marg(sd):
    """IND draws [test rows, MDRAW, 4] for POOL (joint_holdout.generate), AN and LR, from the same uniforms."""
    E0, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); out = {"POOL": E0["IND"]}
    out["AN"], out["LR"] = np.empty_like(out["POOL"]), np.empty_like(out["POOL"]); base = SEED + sd
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]
        U = ndtr(np.random.default_rng([base, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)))       # generate's IND uniforms
        j = AN[m][np.arange(len(m))[:, None], np.minimum((U * K_AN).astype(np.int64), K_AN - 1)]            # [n, MDRAW] analog rows
        out["AN"][p_] = (Y4[j] - P4[m][:, None, :]).astype(np.float32)
        out["LR"][p_] = RES[j].astype(np.float32)
    return out, pos


fits, _ = jn.stored("J4", 0)
# (A) full restoration: observed share against the marginal's mass at zero (fold 4, POOL)
E1, pos = gen_marg(0)
for k, L in enumerate(EVAL):
    ok = te[np.isfinite(Y4[te, k])]; z_obs = Y4[ok, k] <= 0; terc = np.digitize(P4[ok, k], np.quantile(P4[tr, k], [1 / 3, 2 / 3]))
    cells = []
    for a in ("POOL", "AN", "LR"):
        pz = (np.clip(P4[ok, k][:, None] + E1[a][pos[ok], :, k], 0, 1.5) <= 0).mean(1)
        cells.append(f"{a} P(S=0) {pz.mean():.3f} [by tercile " + "/".join(f"{pz[terc == t].mean():.2f}" for t in range(3)) + "]")
    print(f"(A) {L} h: observed Y=0 {z_obs.mean():.3f} [by tercile " + "/".join(f"{z_obs[terc == t].mean():.2f}" for t in range(3)) + "] | " + " | ".join(cells), flush=True)

# NSC latents (as TX16)
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zl4 = test_scores(R, zl, st, tr, te_mask & elig); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)
cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]; i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
nsc = make("NSC", X.shape[1], cfg, fits["STR"]); rw = np.flatnonzero(tr & np.isfinite(zl4).all(1)); qi, qj, qd = pairs(R, tr)
if len(qi) > PAIR_CAP:
    kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(qi), PAIR_CAP, replace=False)); qi, qj, qd = qi[kk], qj[kk], qd[kk]
qok = np.isfinite(zl4[qi]).all(1) & np.isfinite(zl4[qj]).all(1); qi, qj, qd = qi[qok], qj[qok], qd[qok]
train_t(nsc, X, zt, rw, qi, qj, qd.astype(np.float32), (tabs[qj] - tabs[qi]).astype(np.float32), cfg, 100, val=None, seed=100 + i_n); nsc.eval()


def rpit(S, y, rng):
    return (S < y[:, None]).mean(1) + (S == y[:, None]).mean(1) * rng.random(len(y))


MARG = ("POOL", "AN", "LR")
for sd in (0, 1):
    EM, pos = gen_marg(sd); E = {}
    for a in MARG:
        E[f"{a}-IND"] = EM[a]; E[f"{a}-NSC"] = np.empty_like(EM[a])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; rk = np.argsort(np.argsort(draw(cov_full(nsc, X, R, m, tabs), [SEED + sd, int(s) % (2 ** 31), 7]), axis=1), axis=1)
        for a in MARG:
            E[f"{a}-NSC"][p_] = np.take_along_axis(np.sort(EM[a][p_], axis=1), rk, axis=1)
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
        g = {f"{x}_vs_{y_}": [round(100 * t, 2) for t in boot_gain(rc[x], rc[y_], np.random.default_rng(SEED + 2))]
             for x, y_ in (("AN-IND", "POOL-IND"), ("LR-IND", "POOL-IND"), ("AN-NSC", "POOL-NSC"), ("LR-NSC", "POOL-NSC"), ("POOL-NSC", "POOL-IND"), ("AN-NSC", "AN-IND"), ("LR-NSC", "LR-IND"))}
        print(f"seed {sd} | {L} ({len(members)} regions):\n    " + "\n    ".join(line) + "\n    regional gains " + json.dumps(g), flush=True)
