"""Exploratory, training data only (J4: 2018-22, peak): does a Gaussian copula with pair-specific correlations (the fitted NSC / NFC)
reproduce the empirical joint-tail co-exceedances of the training normal scores? Ratio = empirical count / model-expected count."""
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
X = torch.as_tensor(jn.features(R, tr)); pi, pj, dd = pairs(R, tr)
qs = (0.90, 0.95, 0.98); ts = norm.ppf(qs); grid = np.linspace(-0.995, 0.995, 800)
tab = {q: np.array([multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-t, -t]) for r in grid]) for q, t in zip(qs, ts)}
orth = lambda rho, q: np.interp(rho, grid, tab[q])  # noqa: E731  P(Z1 > t, Z2 > t) = P(Z1 < -t, Z2 < -t)
models = {a: jo.full_model_o(a, "J4", 0, X, R, zl, tr, False) for a in ("NSC", "NFC")}
fits, _ = jn.stored("J4", 0); models["STR"] = jo.str_model(X, fits["STR"])
g = R["g"][pi]; ust, gi = np.unique(g, return_inverse=True); rng = np.random.default_rng(0)
need = np.unique(np.r_[pi, pj]); loc = np.full(len(R["g"]), -1); loc[need] = np.arange(len(need))
for a, m in models.items():
    with torch.no_grad():
        A, W, P = (t.double().numpy() for t in m(X[torch.as_tensor(need)])); kap = m.kap(torch.as_tensor(dd)).double().numpy()
    V = (A ** 2).sum(-1) + (W ** 2).sum(-1) + P
    for L in (24, 48):
        k = EVAL.index(L); ia, ja = loc[pi], loc[pj]
        rho = (A[ia, k] * A[ja, k]).sum(-1) * kap / np.sqrt(V[ia, k] * V[ja, k]); zi, zj = zl[pi, k], zl[pj, k]
        line = []
        for q, t in zip(qs, ts):
            e = orth(rho, q); up = ((zi > t) & (zj > t)).astype(float); lo = ((zi < -t) & (zj < -t)).astype(float)
            Eu, Ou, Ol = np.bincount(gi, e), np.bincount(gi, up), np.bincount(gi, lo)
            bu = [Ou[i].sum() / Eu[i].sum() for i in (rng.integers(0, len(ust), len(ust)) for _ in range(300))]
            bl = [Ol[i].sum() / Eu[i].sum() for i in (rng.integers(0, len(ust), len(ust)) for _ in range(300))]
            line.append(f"q{q}: up {Ou.sum() / Eu.sum():.2f} [{np.quantile(bu, .025):.2f},{np.quantile(bu, .975):.2f}] lo {Ol.sum() / Eu.sum():.2f} [{np.quantile(bl, .025):.2f},{np.quantile(bl, .975):.2f}]")
        near = dd < 75
        e95 = orth(rho[near], 0.95); t95 = norm.ppf(0.95)
        print(f"{a} L{L} | mean model rho {rho.mean():+.3f} (emp {np.corrcoef(np.r_[zi, zj], np.r_[zj, zi])[0, 1]:+.3f}) | " + " | ".join(line)
              + f" | <75km q0.95 up {((zi[near] > t95) & (zj[near] > t95)).sum() / e95.sum():.2f}", flush=True)
