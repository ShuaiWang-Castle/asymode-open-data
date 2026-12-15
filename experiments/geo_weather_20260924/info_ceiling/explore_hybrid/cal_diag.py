"""Descriptive, training storms only (2018-22 split, peak origin). TX14 found no composite-likelihood gain of the calendar-time clock
(NSCT) over NSC although the same-lead pair correlations follow the window-overlap law closely at all four leads. Here NSC (J13's
step) and NSCT (TX14's inner-split step) are refitted on all training folds and their implied pair correlations are set against
the observed ones (pairs within 150 km) by |dt| and lead, with the cross-lead asymmetry and the size of each covariance term."""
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
from cal_lib import cross, make, train_t
from cohort_kernel import data
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import EVAL, SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
D = data(0, False)[0]
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
if len(pi) > PAIR_CAP:
    kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
dd = dd.astype(np.float32); dt = (tabs[pj] - tabs[pi]).astype(np.float32)
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
M = {}
for kind, steps in (("NSC", cf[i_n]["best_step"]), ("NSCT", 200)):
    m = make(kind, X.shape[1], cfg, fits["STR"]); train_t(m, X, zt, rw, pi, pj, dd, dt, cfg, steps, val=None, seed=100 + i_n); m.eval(); M[kind] = m
ok = np.isfinite(zl[pi]).all(1) & np.isfinite(zl[pj]).all(1) & (dd < 150); qi, qj, qd, qt = pi[ok], pj[ok], dd[ok], dt[ok]
flip = qt < 0; qi, qj = np.where(flip, qj, qi), np.where(flip, qi, qj); qt = np.abs(qt)          # i peaks first
imp = {}
with torch.no_grad():
    for kind, m in M.items():
        need = np.unique(np.concatenate([qi, qj])); loc = np.full(X.shape[0], -1); loc[need] = np.arange(len(need)); xn = X[torch.as_tensor(need)]
        a, w, psi = m(xn); s = m.amps(xn)[0]; V = (a ** 2).sum(-1) + (w ** 2).sum(-1) + psi; ia, ja = torch.as_tensor(loc[qi]), torch.as_tensor(loc[qj])
        C = cross(m, a, s, None, ia, ja, torch.as_tensor(qt)) * m.kap(torch.as_tensor(qd))[:, None, None] / torch.sqrt(V[ia][:, :, None] * V[ja][:, None, :])
        imp[kind] = C.double().numpy()
        sh = (s ** 2)[:, None] * torch.diagonal(torch.einsum("nlk,nmk->nlm", a[:, :, :4], a[:, :, :4]) / (s ** 2)[:, None, None], dim1=1, dim2=2)
        e2 = (a[:, :, 4] ** 2); u2 = (a[:, :, 5] ** 2); own = (w ** 2).sum(-1)
        print(f"{kind} globals " + json.dumps({k: round(v, 2) for k, v in m.globals_().items()}) + " | mean variance shares at 6/12/24/48 h: shared clock "
              + str((sh / V).mean(0).numpy().round(3).tolist()) + " slope " + str((e2 / V).mean(0).numpy().round(3).tolist()) + " damage "
              + str((u2 / V).mean(0).numpy().round(3).tolist()) + " own " + str((own / V).mean(0).numpy().round(3).tolist()) + " nugget "
              + str((psi / V).mean(0).numpy().round(3).tolist()), flush=True)
BINS = ((0, 3), (3, 6), (6, 12), (12, 24), (24, 36), (36, 48), (48, 96), (96, 1e9))
for k, L in enumerate(EVAL):
    o = zl[qi, k] * zl[qj, k]
    print(f"lead {L} h same-lead corr obs / NSC / NSCT: " + " | ".join(
        f"[{t0},{t1:g}) {o[s_].mean():.3f}/{imp['NSC'][s_, k, k].mean():.3f}/{imp['NSCT'][s_, k, k].mean():.3f}" for t0, t1 in BINS for s_ in [(qt >= t0) & (qt < t1)]), flush=True)
for (li, lj) in ((3, 2), (2, 3), (3, 1), (1, 3), (2, 0), (0, 2)):
    o = zl[qi, li] * zl[qj, lj]
    print(f"i first at {EVAL[li]} h, j at {EVAL[lj]} h obs / NSC / NSCT: " + " | ".join(
        f"[{t0},{t1:g}) {o[s_].mean():.3f}/{imp['NSC'][s_, li, lj].mean():.3f}/{imp['NSCT'][s_, li, lj].mean():.3f}" for t0, t1 in BINS[:7] for s_ in [(qt >= t0) & (qt < t1)]), flush=True)
