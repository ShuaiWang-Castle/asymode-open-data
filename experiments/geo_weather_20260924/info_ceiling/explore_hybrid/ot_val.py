"""Exploratory, training period only (J4 split: storms 2018-22, peak origin; fold 4 plays the test, everything fitted on folds 0-3,
as recal_val.py). Question: NSC's lag-by-lag reordering replaces the host's within-county trajectory law (IND draws whole residual
vectors within strata, so it carries the stratum's cross-lag correlation, which rises steeply with the forecast tercile: TX1) by
NSC's flatter within-county block. Does assigning IND's whole trajectories to NSC's latents (J10's assignment, used there with the
template) keep NSC's cross-county gain at 48 h and add the within-county law to the workload? Arms:
  IND, NSC          as in recal_val.py
  NSCOT             IND's whole trajectories assigned to NSC's latents (joint_traj.assign)
  INDM, NSCM        recal_val.py's recalibrated draws, and NSC's latents reordering them lag by lag
  NSCMOT            INDM's whole trajectories assigned to NSC's latents
Reports regional coverage, gap to pseudo-regions and regional CRPS at 24 h, 48 h and on the workload (both scenario seeds), and the
matching fidelity."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.special import ndtr, ndtri
import joint_flex as jf
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
import joint_recal as jr
import joint_traj as jt
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL, SEED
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
te = np.flatnonzero(fl == jh.TEST); _, _, mu_te, sg_te = jr.location_scale(Xn, zl, fl, rw, te, False)
MU, SG = np.zeros((len(fl), 4)), np.ones((len(fl), 4)); MU[te], SG[te] = mu_te, sg_te
jev = [R["lags"].index(L) for L in EVAL]; res = (R["Y"] - R["pred"])[:, jev]; srt_pool = {s: np.sort(res[p], axis=0) for s, p in pools.items()}
jf.ARMS = ("IND", "NSC", "NSCOT", "INDM", "NSCM", "NSCMOT")
jf.COMP = (("NSCOT", "NSC"), ("NSCOT", "IND"), ("NSC", "IND"), ("NSCMOT", "NSCM"), ("NSCMOT", "NSCOT"), ("NSCM", "NSC"), ("NSCMOT", "IND"))
for sd in (0, 1):
    E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); base = SEED + sd
    for a in ("NSC", "NSCOT", "INDM", "NSCM", "NSCMOT"):
        E[a] = np.empty_like(E["IND"])
    for i in te:
        q = srt_pool[st[i]]; n = len(q); p_ = pos[i]; D = E["IND"][p_]
        for k in range(4):
            z = ndtri((np.minimum(np.searchsorted(q[:, k].astype(np.float32), D[:, k]), n - 1) + 0.5) / n)
            E["INDM"][p_, :, k] = q[np.minimum((ndtr(MU[i, k] + SG[i, k] * z) * n).astype(np.int64), n - 1), k]
    fid, rng = [], np.random.default_rng([SEED, sd, 13])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; key = int(s) % (2 ** 31)
        lat = jn.latents(nsc, X, R, m, [base, key, 7]); rk = np.argsort(np.argsort(lat, axis=1), axis=1)
        E["NSC"][p_] = np.take_along_axis(np.sort(E["IND"][p_], axis=1), rk, axis=1); E["NSCM"][p_] = np.take_along_axis(np.sort(E["INDM"][p_], axis=1), rk, axis=1)
        for c, i in enumerate(m):
            idx, f = jt.assign(E["IND"][pos[i]], lat[c], rng); E["NSCOT"][pos[i]] = E["IND"][pos[i]][idx]; fid.append(f)
            E["NSCMOT"][pos[i]] = E["INDM"][pos[i]][idx]                 # INDM keeps IND's per-lag order, so the same assignment
    print(f"seed {sd}: matching fidelity by lag {np.round(np.nanmean(np.array(fid), 0), 3)}", flush=True)
    for L in (24, 48, "w"):
        r = jf.one_lag(R, E, pos, te, L, SEED + L) if L != "w" else jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  {L}: regions {r['regions']} storms {r['storms']} | " + " | ".join(f"{a}: cov {r['arms'][a]['coverage90_region']:.3f} gap {100 * r['arms'][a]['gap90_vs_pseudo'][0]:.1f}"
              for a in jf.ARMS) + " | gains " + json.dumps({c: [round(100 * x, 2) for x in g] for c, g in r["gains"].items()}), flush=True)
