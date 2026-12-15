"""Exploratory, training data only (J4: 2018-22, peak): storm-level shared shocks. For storms with >= 5 eligible counties, the
storm mean of the normal scores, standardized by its NSC-implied sd, should be N(0, 1) if the Gaussian copula is right.
Reports tail frequencies, skewness and how they vary with the storm's burden; also within-storm residual dispersion."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
from scipy.stats import norm, skew, kurtosis
import joint_holdout as jh
import joint_nfc as jn
import joint_oot as jo
from joint_endog_nfc import rows_b
from joint_gap import EVAL
import torch
torch.set_num_threads(2)

R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
X = torch.as_tensor(jn.features(R, tr)); m = jo.full_model_o("NSC", "J4", 0, X, R, zl, tr, False)
rows_ = np.flatnonzero(tr); g = R["g"][rows_]; ust, inv = np.unique(g, return_inverse=True); cnt = np.bincount(inv)
big = np.flatnonzero(cnt >= 5); print("storms with >= 5 counties:", len(big), "of", len(ust))
with torch.no_grad():
    A, W, P = (t.double().numpy() for t in m(X[torch.as_tensor(rows_)]))
V = (A ** 2).sum(-1) + (W ** 2).sum(-1) + P
for L in (12, 24, 48):
    k = EVAL.index(L); S, bur, ns = [], [], []
    for s in big:
        mm = np.flatnonzero(inv == s); n = len(mm); xyz = R["xyz"][rows_[mm]]
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1); kap = m.kap(torch.as_tensor(d)).detach().double().numpy()
        a = A[mm, k]; C = (a @ a.T) * kap / np.sqrt(np.outer(V[mm, k], V[mm, k])); np.fill_diagonal(C, 1.0)
        sd = np.sqrt(C.sum()) / n; S.append(zl[rows_[mm], k].mean() / sd); bur.append(np.median(b[rows_[mm]])); ns.append(n)
    S, bur, ns = np.array(S), np.array(bur), np.array(ns)
    t = norm.ppf(0.95); hi = bur >= np.median(bur)
    print(f"L{L}: standardized storm mean | sd {S.std():.2f} skew {skew(S):+.2f} exkurt {kurtosis(S):+.2f} | P(>1.645) {np.mean(S > t):.3f} P(<-1.645) {np.mean(S < -t):.3f} (Gaussian 0.050)"
          f" | P(>2.326) {np.mean(S > 2.326):.3f} P(<-2.326) {np.mean(S < -2.326):.3f} (0.010)"
          f" | high-burden half: sd {S[hi].std():.2f} skew {skew(S[hi]):+.2f} P(>1.645) {np.mean(S[hi] > t):.3f} | low half: sd {S[~hi].std():.2f} skew {skew(S[~hi]):+.2f} P(>1.645) {np.mean(S[~hi] > t):.3f}", flush=True)
