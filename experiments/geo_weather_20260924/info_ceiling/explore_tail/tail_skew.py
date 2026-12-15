"""Exploratory, training data only (J4: 2018-22, peak). Replace NSC's Gaussian congestion slope by the congestion-convexity delay
D_i = log(g_i e^{sig eta_i} + 1 - g_i), g_i = b_i / (b_i + b_h) (b_h from J6's STRB fit), eta a spatial Gaussian field with NSC's
kernel, standardized per county by Gauss-Hermite moments; everything else as NSC. Simulated co-exceedance of training pairs
(threshold = each county's own simulated quantile) vs empirical, for sig in a grid."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
from scipy.stats import norm
import joint_holdout as jh
import joint_nfc as jn
import joint_oot as jo
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL
from restoration_curves import RES
import torch
torch.set_num_threads(2)

R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
X = torch.as_tensor(jn.features(R, tr)); m = jo.full_model_o("NSC", "J4", 0, X, R, zl, tr, False)
bh = json.load(open(RES / "joint_endog.json"))["origin_0"]["fits"]["STRB"]["bh"]; print("b_h", bh)
pi, pj, dd = pairs(R, tr); rows_ = np.flatnonzero(tr); loc = np.full(len(R["g"]), -1); loc[rows_] = np.arange(len(rows_))
with torch.no_grad():
    A, W, P = (t.double().numpy() for t in m(X[torch.as_tensor(rows_)]))
g_all = b[rows_] / (b[rows_] + bh); gh_x, gh_w = np.polynomial.hermite_e.hermegauss(40); gh_w = gh_w / gh_w.sum()
SIGS, QS, M = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0), (0.90, 0.95), 1000
pst = R["g"][pi]; storms = np.unique(pst); rng = np.random.default_rng(7)
emp = {}; mod = {}
for L in (24, 48):
    k = EVAL.index(L); hv = L / 48.0
    for s in storms:
        mm = np.flatnonzero(R["g"][rows_] == s); n = len(mm)
        sel = (pst == s); a_, c_ = loc[pi[sel]], loc[pj[sel]]
        li = {r: q for q, r in enumerate(mm)}; ia = np.array([li[x] for x in a_]); ja = np.array([li[x] for x in c_])
        xyz = R["xyz"][rows_[mm]]; d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1); kap = m.kap(torch.as_tensor(d)).detach().double().numpy()
        Ag = np.delete(A[mm, k], 4, axis=1); e = A[mm, k, 4] / hv  # NSC's e_i (slope column is e_i * L / 48)
        Cg = (Ag @ Ag.T) * kap + np.diag((W[mm, k] ** 2).sum(-1) + P[mm, k]); Lg = np.linalg.cholesky(Cg + 1e-9 * np.eye(n))
        Lk = np.linalg.cholesky(kap + 1e-9 * np.eye(n)); Zg = Lg @ rng.standard_normal((n, M)); eta = Lk @ rng.standard_normal((n, M))
        z = zl[rows_[mm], k]
        for q in QS:
            t = norm.ppf(q); emp.setdefault((L, q), [0, 0, 0])
            emp[(L, q)][0] += np.sum((z[ia] > t) & (z[ja] > t)); emp[(L, q)][1] += np.sum((z[ia] < -t) & (z[ja] < -t)); emp[(L, q)][2] += len(ia)
        for sg in SIGS:
            if sg == 0.0:
                D = eta
            else:
                gg = g_all[mm][:, None]; Dr = np.log(gg * np.exp(sg * eta) + 1 - gg)
                mu = (gh_w[None, :] * np.log(gg * np.exp(sg * gh_x[None, :]) + 1 - gg)).sum(1)[:, None]
                sd = np.sqrt((gh_w[None, :] * (np.log(gg * np.exp(sg * gh_x[None, :]) + 1 - gg) - mu) ** 2).sum(1))[:, None]
                D = (Dr - mu) / np.maximum(sd, 1e-12)
            Z = Zg + (e * hv)[:, None] * D
            hi_q = {q: np.quantile(Z, q, axis=1) for q in QS}; lo_q = {q: np.quantile(Z, 1 - q, axis=1) for q in QS}
            for q in QS:
                up = np.mean((Z[ia] > hi_q[q][ia][:, None]) & (Z[ja] > hi_q[q][ja][:, None]), axis=1).sum()
                lo = np.mean((Z[ia] < lo_q[q][ia][:, None]) & (Z[ja] < lo_q[q][ja][:, None]), axis=1).sum()
                mod.setdefault((L, q, sg), [0.0, 0.0]); mod[(L, q, sg)][0] += up; mod[(L, q, sg)][1] += lo
    for q in QS:
        eu, el, npair = emp[(L, q)]
        print(f"L{L} q{q}: pairs {npair} | empirical up {eu} lo {el} | ratio emp/model (up, lo) by sigma: "
              + " ".join(f"{sg}:({eu / mod[(L, q, sg)][0]:.2f},{el / mod[(L, q, sg)][1]:.2f})" for sg in SIGS), flush=True)
print("mean e_i", float(np.mean(A[:, EVAL.index(48), 4])), "share of slope variance at 48 h", float(np.mean(A[:, 3, 4] ** 2 / ((A[:, 3] ** 2).sum(-1) + (W[:, 3] ** 2).sum(-1) + P[:, 3]))))
