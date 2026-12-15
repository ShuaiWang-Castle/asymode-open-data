"""Exploratory, training data only (J4 split: 2018-22 storms, peak origin): is the within-storm dependence of the restoration
normal scores tail-asymmetric (joint stalls) beyond what a Gaussian copula with the same correlation implies?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
from scipy.stats import multivariate_normal, norm
import joint_holdout as jh
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL

R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
pi, pj, dd = pairs(R, tr); print("training pairs", len(pi), "rows", int(tr.sum()))
bc = np.maximum(np.clip(R["bcls"], 0, 2)[pi], np.clip(R["bcls"], 0, 2)[pj])
rng = np.random.default_rng(0); g = R["g"][pi]; ust = np.unique(g)

def stats(a, c, qs):
    a2, c2 = np.r_[a, c], np.r_[c, a]; rho = np.corrcoef(a2, c2)[0, 1]; out = [round(rho, 3)]
    for q in qs:
        t = norm.ppf(q); up = np.mean((a > t) & (c > t)); lo = np.mean((a < -t) & (c < -t))
        gs = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([-t, -t])  # = P(Z1>t, Z2>t) by symmetry
        out += [round(up / gs, 2), round(lo / gs, 2)]
    return out

qs = (0.90, 0.95, 0.98)
print("columns: rho | then for q in", qs, ": upper ratio (joint slow), lower ratio (joint fast); ratio = empirical / Gaussian with same rho")
for L in (12, 24, 48):
    k = EVAL.index(L); a, c = zl[pi, k], zl[pj, k]
    for name, m in (("all", np.ones(len(pi), bool)), ("<75km", dd < 75), ("75-150", (dd >= 75) & (dd < 150)), ("150-300", dd >= 150),
                    ("burden max cls 0", bc == 0), ("burden max cls 1", bc == 1), ("burden max cls 2", bc == 2)):
        s = stats(a[m], c[m], qs)
        # storm bootstrap of the q=0.95 upper and lower ratios
        idx = {u: np.flatnonzero((g == u) & m) for u in ust}
        bu, bl = [], []
        for _ in range(200):
            pick = rng.choice(ust, len(ust)); sel = np.concatenate([idx[u] for u in pick])
            if len(sel) < 100:
                continue
            ss = stats(a[sel], c[sel], (0.95,)); bu.append(ss[1]); bl.append(ss[2])
        print(f"L{L} {name:17s} n {int(m.sum()):7d} | rho {s[0]:+.3f} | " + " | ".join(f"q{q}: up {s[1 + 2 * i]:.2f} lo {s[2 + 2 * i]:.2f}" for i, q in enumerate(qs))
              + f" | q0.95 boot up [{np.quantile(bu, .025):.2f}, {np.quantile(bu, .975):.2f}] lo [{np.quantile(bl, .025):.2f}, {np.quantile(bl, .975):.2f}]", flush=True)
