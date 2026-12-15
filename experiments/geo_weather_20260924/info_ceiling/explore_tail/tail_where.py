"""Exploratory, training data only (J4 2018-22, peak): where do the excess joint co-exceedances sit? Same-location pairs, storm
concentration, and the dispersion of storms' realized pair correlation beyond what the fitted NSC implies."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
from scipy.stats import multivariate_normal, norm
import joint_holdout as jh
import joint_nfc as jn
import joint_oot as jo
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL
import torch
torch.set_num_threads(2)
R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
pi, pj, dd = pairs(R, tr)
print("pairs", len(pi), "| distance < 1 km:", int((dd < 1).sum()), "| < 10 km:", int((dd < 10).sum()))
cid = R.get("fips", R.get("county", None)); print("row keys", sorted(k for k in R if isinstance(R[k], np.ndarray))[:30])
X = torch.as_tensor(jn.features(R, tr)); m = jo.full_model_o("NSC", "J4", 0, X, R, zl, tr, False)
need = np.unique(np.r_[pi, pj]); loc = np.full(len(R["g"]), -1); loc[need] = np.arange(len(need))
with torch.no_grad():
    A, W, P = (t.double().numpy() for t in m(X[torch.as_tensor(need)]))
kap = m.kap(torch.as_tensor(dd)).detach().double().numpy(); V = (A ** 2).sum(-1) + (W ** 2).sum(-1) + P
grid = np.linspace(-0.995, 0.995, 800); t = norm.ppf(0.9); tab = np.array([multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-t, -t]) for r in grid])
g = R["g"][pi]; ust, gi = np.unique(g, return_inverse=True); npair = np.bincount(gi)
for L in (24, 48):
    k = EVAL.index(L); ia, ja = loc[pi], loc[pj]; rho = (A[ia, k] * A[ja, k]).sum(-1) * kap / np.sqrt(V[ia, k] * V[ja, k])
    zi, zj = zl[pi, k], zl[pj, k]; up = ((zi > t) & (zj > t)).astype(float); e = np.interp(rho, grid, tab)
    Ou, Eu = np.bincount(gi, up), np.bincount(gi, e)
    order = np.argsort(-(Ou - Eu)); cum = np.cumsum((Ou - Eu)[order]) / (Ou - Eu).sum()
    print(f"L{L}: excess upper co-exceedances {Ou.sum() - Eu.sum():.0f} of {Ou.sum():.0f}; share of the excess from the top 10 / 50 / 200 storms "
          f"{cum[9]:.2f} / {cum[49]:.2f} / {cum[199]:.2f} (of {len(ust)} storms with pairs); pairs in top 10 storms {npair[order[:10]].sum()} of {len(pi)}")
    # realized storm-level pair correlation vs model mean rho, storms with >= 45 pairs
    big = np.flatnonzero(npair >= 45); rz = np.bincount(gi, zi * zj) / npair; rm = np.bincount(gi, rho) / npair
    print(f"   storms with >= 45 pairs: {len(big)} | realized mean z_i z_j: mean {rz[big].mean():+.3f} sd {rz[big].std():.3f} | model mean rho: mean {rm[big].mean():+.3f} sd {rm[big].std():.3f}"
          f" | corr(realized, model) {np.corrcoef(rz[big], rm[big])[0, 1]:+.2f} | quantiles of realized (10/50/90%) {np.quantile(rz[big], [.1, .5, .9]).round(3).tolist()}")
