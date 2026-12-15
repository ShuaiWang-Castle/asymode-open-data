"""Descriptive (TX28; J28's training rows only, 2014-17 and 2023-25, in sample; no 2018-22 row is read). TX26 found NSC's implied
cross-county correlation of the workload score at one half to four fifths of the observed one at every distance, while the 48 h
correlation in the largest storms matched. Is the gap lag-specific? NSC multiplies every shared component (clock, linear, damage hump)
by one kernel kappa(d); if damage (weather-driven) is shared over longer ranges than restoration (crew-driven), the early lags are
under-stated. Same-storm county pairs of J28's training rows: observed mean product of the normal scores by distance and lag pair
(6, 12, 24, 48 h, the cross lags 6x48 and 24x48, and the workload score) against J28's NSC (fitk stage), by storm size, with NSC's
implied correlation split by component, and per lag pair a weighted fit a exp(-d / ell) + phi of the observed and implied curves."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.optimize import curve_fit
import joint_nfc as jn
import joint_nsc as js
import joint_p2 as jp
from joint_decision import WTS
from joint_field import pairs
from joint_gap import EVAL
torch.set_num_threads(2)

R, fl, elig, st, pools, zs, zl, tr, Xn, X, zt = jp.setup(False); YR = np.load(jp.OUTG(False))["year"].astype(int); assert len(YR) == len(R["g"])
Kf = json.loads((jn.PARTS / "J28_fitk.json").read_text()); s_ = Kf["selection"]; cn = s_["NSC"]["configs"][s_["NSC"]["chosen"]]["cfg"]
nsc = js.make_nsc(X.shape[1], cn, Kf["fits"]["STR"]); nsc.load_state_dict(torch.load(jn.PARTS / "J28_modelsk.pt")["NSC"]); nsc.eval()
print("J28 NSC globals", {k: round(v, 2) for k, v in nsc.globals_().items()}, "| years in rows", sorted(set(YR[tr].tolist())), flush=True)
assert not np.isin(YR[tr], np.arange(2018, 2023)).any()
okr = tr & np.isfinite(zl).all(1); pi, pj, dd = pairs(R, okr)
with torch.no_grad():
    A, W, PSI = (t_.double().numpy() for t_ in nsc(X))                       # [N, 4, 6], [N, 4, 6], [N, 4]
    kap = nsc.kap(torch.as_tensor(dd)).double().numpy()
V = (A ** 2).sum(-1) + (W ** 2).sum(-1) + PSI                                  # latent variance per row and lag
wv_ = np.array(WTS[1:], float); Aw = np.einsum("l,nlk->nk", wv_, A); Ww = np.einsum("l,nlk->nk", wv_, W)
Vw = (Aw ** 2).sum(-1) + (Ww ** 2).sum(-1) + (PSI * wv_ ** 2).sum(-1)          # variance of the workload-weighted latent sum
CMP = {"clock": slice(0, 4), "linear": slice(4, 5), "hump": slice(5, 6)}
LP = {"6x6": (0, 0), "12x12": (1, 1), "24x24": (2, 2), "48x48": (3, 3), "6x48": (0, 3), "24x48": (2, 3)}
obs, imp = {}, {}
for nm, (l, m) in LP.items():
    obs[nm] = 0.5 * (zl[pi, l] * zl[pj, m] + zl[pi, m] * zl[pj, l])
    den = np.sqrt(V[pi, l] * V[pj, m]); den2 = np.sqrt(V[pi, m] * V[pj, l])
    imp[nm] = {c: 0.5 * kap * ((A[pi, l, sl] * A[pj, m, sl]).sum(-1) / den + (A[pi, m, sl] * A[pj, l, sl]).sum(-1) / den2) for c, sl in CMP.items()}
zw = (zl[:, :] * wv_).sum(1); obs["work"] = zw[pi] * zw[pj] / np.mean(zw[okr] ** 2)
imp["work"] = {c: kap * (Aw[pi, sl] * Aw[pj, sl]).sum(-1) / np.sqrt(Vw[pi] * Vw[pj]) for c, sl in CMP.items()}
ns = dict(zip(*np.unique(R["g"][okr], return_counts=True))); size = np.array([ns[g_] for g_ in R["g"][pi]])
DB = (0, 25, 50, 100, 150, 200, 300); SZ = (("all", 2, 10 ** 9), ("2-49", 2, 50), ("50-199", 50, 200), ("200+", 200, 10 ** 9)); out = {}


def efit(dm, y, wt):
    try:
        (a_, ell, phi), _ = curve_fit(lambda d, a_, ell, phi: a_ * np.exp(-d / ell) + phi, dm, y, p0=(0.2, 80.0, 0.0), sigma=1 / np.sqrt(wt),
                                      bounds=((0, 5, -0.2), (1, 3000, 0.5)))
        return dict(a=round(float(a_), 3), ell=round(float(ell), 1), phi=round(float(phi), 3))
    except Exception as e:  # noqa: BLE001
        return str(e)


for snm, lo, hi in SZ:
    ks = (size >= lo) & (size < hi); out[snm] = dict(pairs=int(ks.sum()), storms=int(len(np.unique(R["g"][pi[ks]]))), lags={})
    print(f"storm size {snm}: {ks.sum()} pairs in {out[snm]['storms']} storms", flush=True)
    for nm in (*LP, "work"):
        rows_ = []
        for a_, b_ in zip(DB[:-1], DB[1:]):
            k = ks & (dd >= a_) & (dd < b_)
            if k.sum() < 200:
                continue
            rows_.append(dict(dist=f"{a_}-{b_}", mid=(a_ + b_) / 2, pairs=int(k.sum()), obs=float(obs[nm][k].mean()), nsc=float(sum(imp[nm][c][k].mean() for c in CMP)),
                              **{f"nsc_{c}": float(imp[nm][c][k].mean()) for c in CMP}))
        dm = np.array([r["mid"] for r in rows_]); wt = np.array([r["pairs"] for r in rows_])
        out[snm]["lags"][nm] = dict(bins=rows_, fit_obs=efit(dm, np.array([r["obs"] for r in rows_]), wt), fit_nsc=efit(dm, np.array([r["nsc"] for r in rows_]), wt))
        print(f"  {nm:>5}: fit obs {out[snm]['lags'][nm]['fit_obs']} | fit NSC {out[snm]['lags'][nm]['fit_nsc']}", flush=True)
        print("         " + " | ".join(f"{r['dist']}: {r['obs']:.3f} vs {r['nsc']:.3f} (clock {r['nsc_clock']:.3f} lin {r['nsc_linear']:.3f} hump {r['nsc_hump']:.3f})" for r in rows_), flush=True)
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / "tx28_lag_range.json").write_text(json.dumps(out, indent=1))
