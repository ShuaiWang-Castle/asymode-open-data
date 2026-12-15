"""Descriptive, training storms only (2018-22 split, peak origin). TX11/J21: NSC over-states the regional dependence in the largest
'storms', whose county peaks are spread over weeks (median peak-time span 401 h for storms with >= 300 counties, 33 h for 5-19).
Proposition A with calendar-time shocks predicts that two counties share the restoration clock only over the overlap of their windows
[t_i, t_i + L] and [t_j, t_j + L'] (t = the county's peak, i.e. its forecast origin): no shared clock when the peaks are more than 48 h
apart. NSC's kernel uses distance only. Here, for same-storm county pairs within 300 km (the composite-likelihood pairs), the empirical
correlation of the normal scores at 24 h and 48 h (same lead) by peak-time offset |dt| and distance, against NSC's implied correlation
(refitted on all training storms as in J13) in the same bins."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import torch
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from cohort_kernel import data
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL, SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
D = data(0, False)[0]; assert len(D) == len(R["g"])
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
if len(pi) > PAIR_CAP:
    kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd.astype(np.float32), cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
ok = np.isfinite(zl[pi]).all(1) & np.isfinite(zl[pj]).all(1); pi, pj, dd = pi[ok], pj[ok], dd[ok]; dt = np.abs(tabs[pi] - tabs[pj])
with torch.no_grad():
    a, w, psi = (t.double().numpy() for t in nsc(X))
with torch.no_grad():
    kap = nsc.kap(torch.as_tensor(dd)).double().numpy()
def implied(k):                                                                     # NSC's same-lead correlation of the pair at lead k
    sh = np.einsum("pk,pk->p", a[pi, k], a[pj, k]) * kap
    vi = (a[pi, k] ** 2).sum(1) + (w[pi, k] ** 2).sum(1) + psi[pi, k]; vj = (a[pj, k] ** 2).sum(1) + (w[pj, k] ** 2).sum(1) + psi[pj, k]
    return sh / np.sqrt(vi * vj)
print(f"pairs {len(pi)} | |dt| quantiles (h) 50/75/90/99 {np.quantile(dt, [.5, .75, .9, .99]).round(1).tolist()} | NSC ell {nsc.globals_()['ell']:.0f} km", flush=True)
TE = [0, 6, 12, 24, 48, 96, 1e9]; DE = [0, 50, 150, 300.1]
for k, L in ((2, 24), (3, 48)):
    obs = zl[pi, k] * zl[pj, k]; imp = implied(k); rows = []
    for d0, d1 in zip(DE[:-1], DE[1:]):
        cells = []
        for t0, t1 in zip(TE[:-1], TE[1:]):
            s = (dd >= d0) & (dd < d1) & (dt >= t0) & (dt < t1)
            if s.sum() < 200:
                cells.append(f"[{t0:g},{t1:g}) n<200"); continue
            se = obs[s].std() / np.sqrt(s.sum())
            cells.append(f"[{t0:g},{t1:g}) n {int(s.sum())}: obs {obs[s].mean():.3f}±{se:.3f} NSC {imp[s].mean():.3f}")
        rows.append(f"  dist [{d0:g},{d1:g}) km: " + " | ".join(cells))
    print(f"lead {L} h (same-lead pair correlation of normal scores):\n" + "\n".join(rows), flush=True)
