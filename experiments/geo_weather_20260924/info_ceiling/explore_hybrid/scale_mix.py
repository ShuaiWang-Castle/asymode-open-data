"""Descriptive, training period only (J4 split: storms 2018-22; peak and +12 h origins). Is the regional dependence Gaussian given the
county states, or does its strength vary from storm to storm (a scale mixture that a Gaussian copula cannot represent)? NSC is refitted
on all training storms exactly as in J13. For every training region (storm x 2-degree cell, >= 5 counties) the regional sum of the
normal scores u_r (at 48 h, and workload-weighted over the four leads) is standardized by its model-implied standard deviation:
zhat_r = u_r / sd_model(u_r), with sd from NSC's correlation (NSC) or from independence (IND). Under a correct Gaussian copula zhat ~
N(0, 1): reports its variance, kurtosis and tail frequencies, its variance by region size, and for pairs of regions of one storm the
mean of zhat_r zhat_r' against the model-implied correlation of the two sums (a storm-wide shared shock beyond the distance kernel)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.stats import kurtosis
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from joint_decision import WTS
from joint_endog_nfc import rows_b
from joint_field import pairs, regions
from joint_gap import EVAL, SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
LWT = np.array(WTS[1:], float)


def corr_block(model, X, R, m):
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
    n, K = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(4 * n, K), w.reshape(4 * n, K); one = np.ones((4, 4))
    C = (Ab @ Ab.T) * np.kron(kap, one) + (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1)); d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


for o in (0, 12):
    R, b = rows_b("J4", o, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, _ = jn.stored("J4", o); cf = json.loads((jn.PARTS / f"J13_J4_o{o}.json").read_text())["selection"]["NSC"]["configs"]
    i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
    nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd.astype(np.float32), cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
    members, r_storm, _, _ = regions(R, rw, np.random.default_rng(0))
    Z = {"L48": [], "work": []}; size = []; storm = []; cross = {"L48": [], "work": []}; reg_cache = []
    for mm, s in zip(members, r_storm):
        m = rw[mm]; n = len(m); Rm = corr_block(nsc, X, R, m); z = zl[m]
        e48 = np.zeros(4 * n); e48[3::4] = 1.0; ew = np.tile(LWT, n)
        for key, e in (("L48", e48), ("work", ew)):
            u = float(e @ z.reshape(-1)); Z[key].append((u / np.sqrt(e @ Rm @ e), u / np.sqrt(e @ e) if key == "L48" else u / np.sqrt((e ** 2).sum())))
        size.append(n); storm.append(s); reg_cache.append(m)
    size, storm = np.array(size), np.array(storm)
    for key in ("L48", "work"):
        A = np.array(Z[key]); zn, zi = A[:, 0], A[:, 1]; sb = np.digitize(size, [7, 10, 15])
        print(f"origin {o} {key}: regions {len(zn)} | NSC-standardized var {zn.var():.2f} kurtosis(excess) {kurtosis(zn):.2f} | P(|z|>2) {np.mean(np.abs(zn) > 2):.3f} "
              f"(N(0,1) 0.046) | P(|z|>3) {np.mean(np.abs(zn) > 3):.4f} (0.0027) | IND-standardized var {zi.var():.2f} kurtosis {kurtosis(zi):.2f} | "
              f"NSC var by size (5-6, 7-9, 10-14, 15+) {[round(float(zn[sb == k].var()), 2) for k in range(4)]} (n {[int((sb == k).sum()) for k in range(4)]})", flush=True)
    # storm-wide shared shock: pairs of regions in one storm, observed product of standardized sums vs the model-implied correlation of the sums
    obs, imp = {"L48": [], "work": []}, {"L48": [], "work": []}
    for s in np.unique(storm):
        ks = np.flatnonzero(storm == s)
        if len(ks) < 2:
            continue
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                m1, m2 = reg_cache[ks[x]], reg_cache[ks[y]]; m = np.r_[m1, m2]; n1 = len(m1); Rm = corr_block(nsc, X, R, m); z = zl[m]
                for key in ("L48", "work"):
                    e = np.zeros(4 * len(m))
                    if key == "L48":
                        e[3::4] = 1.0
                    else:
                        e[:] = np.tile(LWT, len(m))
                    e1, e2 = e.copy(), e.copy(); e1[4 * n1:] = 0; e2[:4 * n1] = 0
                    v1, v2, c12 = e1 @ Rm @ e1, e2 @ Rm @ e2, e1 @ Rm @ e2
                    obs[key].append(float((e1 @ z.reshape(-1)) * (e2 @ z.reshape(-1)) / np.sqrt(v1 * v2))); imp[key].append(float(c12 / np.sqrt(v1 * v2)))
    for key in ("L48", "work"):
        a_, b_ = np.array(obs[key]), np.array(imp[key]); se = a_.std() / np.sqrt(len(a_))
        print(f"origin {o} {key}: same-storm region pairs {len(a_)} | mean observed product {a_.mean():.3f} (se {se:.3f}) | mean NSC-implied corr {b_.mean():.3f}", flush=True)
