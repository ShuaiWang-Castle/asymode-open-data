"""Exploratory, training period only (J4 split: storms 2018-22, peak origin). Fold 4 plays the test: pools, normal scores, models and
the recalibration are fitted on training folds 0-3 only; no test-period data. Question: does a conditional recalibration of the
host's county marginals close the marginal part of the regional shortfall? The within-stratum normal score of a county's residual is
not N(0, 1) given the county's state (TX2), so: per lag, a location-scale model of the score given the state (gradient boosting;
the scale model is fitted on fold-wise out-of-fold squared errors of the mean model). Arms:
  IND    the host's draws (stratum pools)
  INDM   IND's draws recalibrated per county and lag: z' = mu(x) + sigma(x) z on the pool's normal-score scale, mapped back through the
         pool's quantiles (keeps IND's cross-lag pairing)
  NSC    NSC (trained on folds 0-3; J13's configuration and steps) coupling IND;  NSCM  the same latents coupling INDM
Reports county coverage, regional coverage, gap to pseudo-regions and regional CRPS at 48 h and on the workload (both scenario seeds).
(NSC starts from the stored template fit, which saw fold 4: a small leak, acceptable for an exploratory check.)"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.special import ndtr, ndtri
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import joint_flex as jf
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL, MDRAW, SEED, cover
from joint_struct import PAIR_CAP
torch.set_num_threads(2)

R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
if len(pi) > PAIR_CAP:
    kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd.astype(np.float32), cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
te = np.flatnonzero(fl == jh.TEST); MU, SG = np.zeros((len(fl), 4)), np.ones((len(fl), 4)); hp = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0)
for k in range(4):
    oof = np.empty(len(rw))
    for f in range(4):
        a_ = fl[rw] != f; oof[~a_] = HGB(**hp).fit(Xn[rw[a_]], zl[rw[a_], k]).predict(Xn[rw[~a_]])
    mu = HGB(**hp).fit(Xn[rw], zl[rw, k]); sc = HGB(loss="poisson", **hp).fit(Xn[rw], (zl[rw, k] - oof) ** 2)
    MU[te, k], SG[te, k] = mu.predict(Xn[te]), np.sqrt(np.maximum(sc.predict(Xn[te]), 1e-3))
print("fold-4 rows", len(te), "| mean |mu| by lag", np.round(np.abs(MU[te]).mean(0), 3), "| mean sigma by lag", np.round(SG[te].mean(0), 3), flush=True)
jev = [R["lags"].index(L) for L in EVAL]; res = (R["Y"] - R["pred"])[:, jev]; srt_pool = {s: np.sort(res[p], axis=0) for s, p in pools.items()}
jf.ARMS = ("IND", "INDM", "NSC", "NSCM"); jf.COMP = (("INDM", "IND"), ("NSCM", "NSC"), ("NSC", "IND"), ("NSCM", "INDM"), ("NSCM", "IND"))
for sd in (0, 1):
    E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); base = SEED + sd
    for a in ("INDM", "NSC", "NSCM"):
        E[a] = np.empty_like(E["IND"])
    for i in te:                                                    # recalibrate IND's draws county by county
        q = srt_pool[st[i]]; n = len(q); p_ = pos[i]; D = E["IND"][p_]        # [MDRAW, 4] float32: rank on the float32 pool
        for k in range(4):
            z = ndtri((np.minimum(np.searchsorted(q[:, k].astype(np.float32), D[:, k]), n - 1) + 0.5) / n); u2 = ndtr(MU[i, k] + SG[i, k] * z)
            E["INDM"][p_, :, k] = q[np.minimum((u2 * n).astype(np.int64), n - 1), k]
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; key = int(s) % (2 ** 31)
        rk = np.argsort(np.argsort(jn.latents(nsc, X, R, m, [base, key, 7]), axis=1), axis=1)
        E["NSC"][p_] = np.take_along_axis(np.sort(E["IND"][p_], axis=1), rk, axis=1); E["NSCM"][p_] = np.take_along_axis(np.sort(E["INDM"][p_], axis=1), rk, axis=1)
    cc = {}
    for k, L in enumerate(EVAL):
        j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = te[np.isfinite(obs[te])]
        cc[L] = {a: float(cover(np.clip(R["pred"][v, j][:, None] + E[a][pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None], obs[v])[0].mean()) for a in ("IND", "INDM")}
    print(f"seed {sd}: county 90% coverage by lag " + json.dumps({L: {a: round(x, 3) for a, x in d.items()} for L, d in cc.items()}), flush=True)
    for L in (48, "w"):
        r = jf.one_lag(R, E, pos, te, L, SEED + L) if L != "w" else jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  {L}: regions {r['regions']} storms {r['storms']} | " + " | ".join(f"{a}: cov {r['arms'][a]['coverage90_region']:.3f} gap {100 * r['arms'][a]['gap90_vs_pseudo'][0]:.1f}"
              for a in jf.ARMS) + " | gains " + json.dumps({c: [round(100 * x, 2) for x in g] for c, g in r["gains"].items()}), flush=True)
