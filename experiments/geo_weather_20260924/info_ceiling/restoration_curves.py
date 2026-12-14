"""R2X (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, R2X section): restoration curves of sample I at scale. Does a granular
two-part out-stock whose fine share is read from the arrival shape explain the 72-h restoration curves better than a
single stock given the same information, and how does it compare with free-form models?

Target: remaining fraction u at 12 lags (1..72 h after the peak, R2M table), L1 over observed lags. Inputs at the peak
(past only): P (own size, customers, clock, month, year), G (burden rings), K (context, R2K), S (arrival shape, R2G).
Restoration-only AsymODE forms (continuous time, evaluated at L - 0.5 h):
  ODE1   single stock          u = exp(-lam t),                                          lam = softplus(MLP[P,G,K,S])
  ODE2c  two parts, phi const  u = (1-phi) exp(-rho_c lam t) + phi exp(-rho_f lam t),    lam = softplus(MLP[P,G,K,S])
  ODE2   two parts, phi(S)     phi = sigmoid(a + w.S),                                   lam = softplus(MLP[P,G,K])
  ODE2p  as ODE2 with S rows permuted in phi (null)
  ODE2+  two parts, phi(S)                                                               lam = softplus(MLP[P,G,K,S])
rho_c = exp(3 theta_c) >= 1, rho_f = exp(-3 theta_f) <= 1. Free-form: LightGBM-L1 per lag, MLP with 12 sigmoid outputs (L1).
Storm-grouped 5-fold CV (as R2R), storm-cluster bootstrap of the gains.
  python restoration_curves.py smoke   shapes, a few steps per model, no readings
  python restoration_curves.py         -> results/v1/info_ceiling/restoration_curves.json
Torch and LightGBM never share a process (two OpenMP runtimes crash on this machine): the stages gbm / torch write OOF
predictions to the evidence cache and analyse reads them; the default runs the three stages as subprocesses.
"""
from __future__ import annotations

import json
import os
import sys

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from probe import RES, ROOT  # noqa: E402

# regional_context / regional_restoration_r2 import LightGBM at module level, so their constants are restated here and
# checked against the modules in the LightGBM stage (check_constants)
CACHE_DIR = (ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"   # AO_EVIDENCE_CACHE: J11 build
             if not os.environ.get("AO_EVIDENCE_CACHE") else Path(os.environ["AO_EVIDENCE_CACHE"]))
SEED = 20261211
GEOM = CACHE_DIR / "regional_geometry_rows.parquet"
ONSET = CACHE_DIR / "regional_onset_rows.parquet"
LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72]
U = [f"u{L}" for L in LAGS]
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
G = ["g0_d0", "g1_d0", "g2_d0"]
K = ["k_n_d0", "k_w_d0", "k_rem_d0", "k_speed_d0", "k_el_d0", "k_near_rem_d0", "k_near_el_d0", "k_near_d_d0"]
S = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac", "J1_cty"]
STEPS, LR, HID = 1500, 3e-3, 32
B = 2000
TORCH_KINDS = ("ODE1", "ODE2c", "ODE2", "ODE2p", "ODE2+", "MLP")
OUT_GBM = lambda smoke: CACHE_DIR / f"r2x_gbm{'_smoke' if smoke else ''}.npy"  # noqa: E731
OUT_TORCH = lambda smoke: CACHE_DIR / f"r2x_torch{'_smoke' if smoke else ''}.npz"  # noqa: E731


def load():
    D = pd.read_parquet(GEOM).drop(columns="J1").join(pd.read_parquet(ONSET))   # J1 from the R2G onset cache (same definition)
    D = D[D[U].notna().any(axis=1)].reset_index(drop=True)
    for c in P + G + K + S:
        D[c] = D[c].astype(float)
    D["Ninc5"] = np.log1p(D.Ninc5); D["rise_h"] = np.log1p(D.rise_h)
    return D


def folds(g):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=5).split(np.zeros(len(g)), groups=g))


def prep(X, tr):
    X = np.nan_to_num(X.astype(float), nan=np.nan)
    mu = np.nanmean(X[tr], 0); sd = np.nanstd(X[tr], 0); sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    return np.nan_to_num(Z, nan=0.0)


def fit_torch(kind, Xr, Xs, Y, M, tr, te, seed, steps=STEPS):
    """Fit one restoration form on rows tr, return predictions [len(te), 12] and the fine share on te (or None)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    t = torch.tensor([L - 0.5 for L in LAGS], dtype=torch.float32)
    xr, xs = torch.tensor(Xr, dtype=torch.float32), torch.tensor(Xs, dtype=torch.float32)
    y, m = torch.tensor(np.nan_to_num(Y), dtype=torch.float32), torch.tensor(M, dtype=torch.float32)
    if kind == "MLP":
        net = nn.Sequential(nn.Linear(xr.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(LAGS)))
        params = list(net.parameters())
        def fwd(ii):
            return torch.sigmoid(net(xr[ii])), None
    else:
        net = nn.Sequential(nn.Linear(xr.shape[1], HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))
        w = nn.Parameter(torch.zeros(xs.shape[1])); a = nn.Parameter(torch.zeros(())); tc = nn.Parameter(torch.zeros(())); tf = nn.Parameter(torch.zeros(()))
        params = list(net.parameters()) + ([tc, tf, a] if kind != "ODE1" else []) + ([w] if kind in ("ODE2", "ODE2p", "ODE2+") else [])
        def fwd(ii):
            lam = nn.functional.softplus(net(xr[ii])).squeeze(-1)[:, None] + 1e-4
            if kind == "ODE1":
                return torch.exp(-lam * t[None, :]), None
            phi = torch.sigmoid(a + (xs[ii] @ w if kind in ("ODE2", "ODE2p", "ODE2+") else 0.0))
            phi = phi.expand(len(ii)) if phi.dim() == 0 else phi
            rc, rf = torch.exp(3 * tc), torch.exp(-3 * tf)
            return (1 - phi)[:, None] * torch.exp(-rc * lam * t[None, :]) + phi[:, None] * torch.exp(-rf * lam * t[None, :]), phi
    opt = torch.optim.Adam(params, lr=LR); trt = torch.tensor(tr)
    for _ in range(steps):
        opt.zero_grad(); pr, _ = fwd(trt)
        loss = ((pr - y[trt]).abs() * m[trt]).sum() / m[trt].sum(); loss.backward(); opt.step()
        if kind not in ("MLP", "ODE1"):
            with torch.no_grad():
                tc.clamp_(min=0.0); tf.clamp_(min=0.0)
    with torch.no_grad():
        pr, phi = fwd(torch.tensor(te))
    extra = {} if kind in ("MLP", "ODE1") else {"rho_c": float(torch.exp(3 * tc)), "rho_f": float(torch.exp(-3 * tf)), "a": float(a)}
    return pr.numpy(), (None if phi is None else phi.numpy()), extra


def gbm_lags(X, Y, M, tr, te, rounds=400):
    import lightgbm as lgb
    p = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=1.0,
             seed=SEED, deterministic=True, num_threads=2, verbose=-1)
    out = np.full((len(te), len(LAGS)), np.nan)
    for j in range(len(LAGS)):
        ok = tr[M[tr, j] > 0]
        bst = lgb.train(p, lgb.Dataset(X[ok], Y[ok, j]), rounds); out[:, j] = np.clip(bst.predict(X[te]), 0, 1.5)
    return out


def curve_times(pred, lags=LAGS):
    """Crossing times (h) of 0.5 and 0.1 from a 12-lag curve, linear interpolation on the lag grid, 72 = not reached."""
    tt = np.array(lags, float); out = np.full((len(pred), 2), 72.0)
    for k, thr in enumerate((.5, .1)):
        below = pred <= thr; first = np.where(below.any(1), below.argmax(1), -1)
        for i in np.flatnonzero(first >= 0):
            j = first[i]
            if j == 0:
                out[i, k] = tt[0]
            else:
                y0, y1 = pred[i, j - 1], pred[i, j]; out[i, k] = tt[j - 1] + (tt[j] - tt[j - 1]) * (y0 - thr) / max(y0 - y1, 1e-9)
    return out


def boot_gain(ea, eb, g, seed):
    """1 - sum ea / sum eb over rows, storm-cluster bootstrap (per-row errors already summed over lags)."""
    _, gi = np.unique(g, return_inverse=True); A = np.bincount(gi, ea); Bb = np.bincount(gi, eb); rng = np.random.default_rng(seed)
    pt = 1 - A.sum() / Bb.sum(); d = []
    for _ in range(B):
        k = rng.integers(0, len(A), len(A)); d.append(1 - A[k].sum() / Bb[k].sum())
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def setup(smoke):
    D = load(); g = D.storm.to_numpy(); Y = D[U].to_numpy(float); M = np.isfinite(Y).astype(float)
    if smoke:
        keep = np.isin(g, np.unique(g)[:300]); D, g, Y, M = D[keep].reset_index(drop=True), g[keep], Y[keep], M[keep]
    print("rows", len(D), "| storms", len(np.unique(g)), "| observed lag cells", int(M.sum()), flush=True)
    return D, g, Y, M


def check_constants():
    from regional_context import CACHE
    from regional_restoration_r2 import SEED as SEED_R2
    assert CACHE.parent == CACHE_DIR and SEED_R2 == SEED, (CACHE.parent, SEED_R2)


def run_gbm(smoke=False):
    check_constants()
    D, g, Y, M = setup(smoke); Xall = D[P + G + K + S].to_numpy()
    pred = np.full(Y.shape, np.nan)
    for f, (tr, te) in enumerate(folds(g)):
        pred[te] = gbm_lags(np.nan_to_num(Xall.astype(float), nan=-9.0), Y, M, tr, te, rounds=20 if smoke else 400)
        print(f"GBM fold {f + 1} done", flush=True)
    np.save(OUT_GBM(smoke), pred)


def run_torch(smoke=False):
    D, g, Y, M = setup(smoke)
    perm = np.random.default_rng(SEED + 90).permutation(len(D))
    Xall, Xpgk, Xs_raw = D[P + G + K + S].to_numpy(), D[P + G + K].to_numpy(), D[S].to_numpy()
    pred = {k: np.full(Y.shape, np.nan) for k in TORCH_KINDS}
    phi = np.full(len(D), np.nan); extras = {k: [] for k in ("ODE2c", "ODE2", "ODE2p", "ODE2+")}
    steps = 20 if smoke else STEPS
    for f, (tr, te) in enumerate(folds(g)):
        Za, Zp, Zs = prep(Xall, tr), prep(Xpgk, tr), prep(Xs_raw, tr)
        Zsp = Zs[perm]
        for kind, xr, xs in (("ODE1", Za, Zs), ("ODE2c", Za, Zs), ("ODE2", Zp, Zs), ("ODE2p", Zp, Zsp), ("ODE2+", Za, Zs), ("MLP", Za, Zs)):
            pr, ph, ex = fit_torch(kind, xr, xs, Y, M, tr, te, SEED + f, steps)
            pred[kind][te] = pr
            if kind in extras:
                extras[kind].append(ex)
            if kind == "ODE2+" and ph is not None:
                phi[te] = ph
        print(f"torch fold {f + 1} done", flush=True)
    np.savez(OUT_TORCH(smoke), phi=phi, extras=json.dumps(extras), **{k.replace("+", "plus"): v for k, v in pred.items()})


def analyse(smoke=False):
    D, g, Y, M = setup(smoke)
    z = np.load(OUT_TORCH(smoke)); pred = {k: z[k.replace("+", "plus")] for k in TORCH_KINDS}; pred["GBM"] = np.load(OUT_GBM(smoke))
    phi = z["phi"]; extras = json.loads(str(z["extras"]))
    if smoke:
        print("smoke: shapes", {k: v.shape for k, v in pred.items()}, "| finite", {k: bool(np.isfinite(v).all()) for k, v in pred.items()},
              "| phi finite", bool(np.isfinite(phi).all()), "| rho (ODE2+)", [(round(e["rho_c"], 3), round(e["rho_f"], 3)) for e in extras["ODE2+"]])
        return
    E = {k: (np.abs(np.nan_to_num(v) - np.nan_to_num(Y)) * M).sum(1) for k, v in pred.items()}
    nobs = M.sum(1)
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (R2X)", "rows": int(len(D)), "storms": int(len(np.unique(g))),
           "curve_mae": {k: float(v.sum() / nobs.sum()) for k, v in E.items()}}
    out["X1"] = {"ODE2_vs_ODE2p": boot_gain(E["ODE2"], E["ODE2p"], g, SEED + 91), "ODE2_vs_ODE2c": boot_gain(E["ODE2"], E["ODE2c"], g, SEED + 92)}
    out["X2"] = {"ODE2+_vs_ODE1": boot_gain(E["ODE2+"], E["ODE1"], g, SEED + 93), "ODE2c_vs_ODE1": boot_gain(E["ODE2c"], E["ODE1"], g, SEED + 94),
                 "ODE2+_vs_ODE2c": boot_gain(E["ODE2+"], E["ODE2c"], g, SEED + 95)}
    out["X3_curve"] = {"ODE2+_vs_GBM": boot_gain(E["ODE2+"], E["GBM"], g, SEED + 96), "ODE2+_vs_MLP": boot_gain(E["ODE2+"], E["MLP"], g, SEED + 97)}
    # crossing times against the observed T50 / T90 (72 = not reached within 72 h)
    obsT = np.c_[D.T50.fillna(72.0).clip(upper=72).to_numpy(), D.T90.fillna(72.0).clip(upper=72).to_numpy()]
    T = {k: curve_times(np.nan_to_num(v, nan=1.0)) for k, v in pred.items()}
    out["time_mae_h"] = {k: {"T50": float(np.abs(v[:, 0] - obsT[:, 0]).mean()), "T90": float(np.abs(v[:, 1] - obsT[:, 1]).mean())} for k, v in T.items()}
    out["X3_T90"] = {b: boot_gain(np.abs(T["ODE2+"][:, 1] - obsT[:, 1]), np.abs(T[b][:, 1] - obsT[:, 1]), g, SEED + 98) for b in ("GBM", "MLP", "ODE1")}
    out["X1_reading"] = bool(out["X1"]["ODE2_vs_ODE2p"][1] > 0 and out["X1"]["ODE2_vs_ODE2c"][1] > 0)
    out["X2_reading"] = bool(out["X2"]["ODE2+_vs_ODE1"][1] > 0)
    lab = lambda v: "granular model more accurate" if v[1] > 0 else ("free-form more accurate" if v[2] < 0 else "tie")  # noqa: E731
    out["X3_reading"] = {"curve": {k: lab(v) for k, v in out["X3_curve"].items()}, "T90": {k: lab(v) for k, v in out["X3_T90"].items()}}
    ok = np.isfinite(phi)
    sp = lambda col: float(pd.Series(phi[ok]).corr(pd.Series(D[col].to_numpy(float)[ok]), method="spearman"))  # noqa: E731
    out["X4"] = {"rho_c": [e["rho_c"] for e in extras["ODE2+"]], "rho_f": [e["rho_f"] for e in extras["ODE2+"]],
                 "phi_mean": float(phi[ok].mean()), "spearman_phi_J1": sp("J1"), "spearman_phi_burden": sp("b150"), "spearman_phi_logpeak": sp("logpeak")}
    print(json.dumps(out, indent=1))
    (RES / "restoration_curves.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    smoke = "smoke" in _ARGS
    stage = next((a for a in _ARGS if a in ("gbm", "torch", "analyse")), None)
    if stage is None:
        for st in ("gbm", "torch", "analyse"):
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), st] + (["smoke"] if smoke else []), check=True)
    else:
        {"gbm": run_gbm, "torch": run_torch, "analyse": analyse}[stage](smoke)
