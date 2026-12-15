"""Descriptive (TX26; training rows of the 2023-25 split only, i.e. 2018-2022 storms; no test row). Does the range over which counties
share restoration grow with the storm? Same-storm county pairs of the training rows, grouped by storm size (counties with a joint row
in the storm) and distance: the observed mean product of the stratum normal scores (= pair correlation; 48 h and the workload-weighted
score) against STR's implied correlation (J4's fit, stationary kernel) and NSC's (J21's model), plus per size class a least-squares fit
rho(d) = a exp(-d / ell) + phi of the observed correlations over distance bins (pairs weighted).
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.optimize import curve_fit
import joint_atc_decision as jx
import joint_holdout as jh
from joint_decision import WTS
from joint_field import pairs
from joint_gap import EVAL
from joint_struct import gmat_np
torch.set_num_threads(2)

R, st, pools, fits, Xn, X, models = jx.load_models("J4", False); nsc = models["NSC"]
fl = R["fold"]; elig, st_, pools_, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig & np.isfinite(zl).all(1)
pi, pj, dd = pairs(R, tr); ok = np.isfinite(zl[pi]).all(1) & np.isfinite(zl[pj]).all(1); pi, pj, dd = pi[ok], pj[ok], dd[ok]
w = np.array(WTS[1:]); zw = (zl * w).sum(1) / np.sqrt(w @ w)                 # workload-weighted score (unit variance if lags independent)
ns = dict(zip(*np.unique(R["g"][tr], return_counts=True))); size = np.array([ns[s] for s in R["g"][pi]])
k48 = EVAL.index(48); p = fits["STR"]; G = gmat_np(p["theta"]); V = (p["ss"] + p["sc"]) * np.diag(G) + 1.0
rho_str48 = p["ss"] * G[k48, k48] / V[k48] * np.exp(-dd / p["ell"])
# NSC implied pair correlation at 48 h, storm by storm (model covariance of the pair's 48 h latents)
rho_nsc48 = np.full(len(pi), np.nan); rho_nscw = np.full(len(pi), np.nan); order = np.argsort(R["g"][pi], kind="stable")
gp = R["g"][pi][order]; cuts = np.flatnonzero(np.diff(gp)) + 1
with torch.no_grad():
    for blk in np.split(order, cuts):
        m = np.unique(np.r_[pi[blk], pj[blk]]); ix = {r: i for i, r in enumerate(m)}
        a, wv, psi = (t_.double().numpy() for t_ in nsc(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = nsc.kap(torch.as_tensor(dist)).double().numpy()
        n_, K_ = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(4 * n_, K_), wv.reshape(4 * n_, K_)
        C = (Ab @ Ab.T) * np.kron(kap, np.ones((4, 4))) + (Wb @ Wb.T) * np.kron(np.eye(n_), np.ones((4, 4))) + np.diag(psi.reshape(-1))
        sdv = np.sqrt(np.diag(C)); Cr = C / np.outer(sdv, sdv); ii = np.array([ix[r] for r in pi[blk]]); jj = np.array([ix[r] for r in pj[blk]])
        rho_nsc48[blk] = Cr[4 * ii + k48, 4 * jj + k48]
        Wm = np.kron(np.eye(n_), w[None, :])                                   # workload-weighted sums of the latents
        Cw = Wm @ C @ Wm.T; sw = np.sqrt(np.diag(Cw)); rho_nscw[blk] = (Cw / np.outer(sw, sw))[ii, jj]
obs48 = zl[pi, k48] * zl[pj, k48]; obsw = (zw[pi] * zw[pj]) / np.sqrt(np.mean(zw[tr] ** 2) ** 2)
SIZES = ((2, 20), (20, 50), (50, 200), (200, 10 ** 9)); DB = (0, 25, 50, 100, 150, 200, 300, 10 ** 6); out = {}
for lo, hi in SIZES:
    ks = (size >= lo) & (size < hi); cls = f"{lo}-{hi - 1}" if hi < 10 ** 8 else f"{lo}+"; rows_ = []
    for a_, b_ in zip(DB[:-1], DB[1:]):
        k = ks & (dd >= a_) & (dd < b_)
        if k.sum() < 200:
            continue
        rows_.append(dict(dist=f"{a_}-{b_}", pairs=int(k.sum()), storms=int(len(np.unique(R["g"][pi[k]]))), obs48=float(obs48[k].mean()), str48=float(rho_str48[k].mean()),
                          nsc48=float(np.nanmean(rho_nsc48[k])), obsw=float(obsw[k].mean()), nscw=float(np.nanmean(rho_nscw[k]))))
    fitd = {}
    for key in ("obs48", "nsc48", "obsw", "nscw"):
        dm = np.array([(int(r["dist"].split("-")[0]) + min(int(r["dist"].split("-")[1]), 400)) / 2 for r in rows_]); yv = np.array([r[key] for r in rows_]); wt = np.array([r["pairs"] for r in rows_])
        try:
            (A_, ell, phi), _ = curve_fit(lambda d, A_, ell, phi: A_ * np.exp(-d / ell) + phi, dm, yv, p0=(0.1, 100.0, 0.0), sigma=1 / np.sqrt(wt), bounds=((0, 5, -0.2), (1, 2000, 0.5)))
            fitd[key] = dict(a=float(A_), ell=float(ell), phi=float(phi))
        except Exception as e:  # noqa: BLE001
            fitd[key] = str(e)
    out[cls] = dict(pairs=int(ks.sum()), storms=int(len(np.unique(R["g"][pi[ks]]))), bins=rows_, fit=fitd)
    print(f"storm size {cls}: {ks.sum()} pairs in {out[cls]['storms']} storms | fit obs48 {fitd['obs48']} | nsc48 {fitd['nsc48']} | obsw {fitd['obsw']} | nscw {fitd['nscw']}", flush=True)
    for r in rows_:
        print(f"    {r['dist']:>9} km: {r['pairs']:7d} pairs, {r['storms']:4d} storms | 48 h obs {r['obs48']:.3f} STR {r['str48']:.3f} NSC {r['nsc48']:.3f} | workload obs {r['obsw']:.3f} NSC {r['nscw']:.3f}", flush=True)
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / "tx26_range_size.json").write_text(json.dumps(out, indent=1))
