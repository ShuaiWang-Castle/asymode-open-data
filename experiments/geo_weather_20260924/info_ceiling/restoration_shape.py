"""SHP (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, SHP section): a scale-shape restoration hazard on the 66k curves of
R2X. R2M found that own size sets the scale of the restoration curve and the region sets its shape (fatter tail); the
R2X restoration forms have one rate per curve and cannot express shape. Same rows, inputs, folds, seeds, steps and loss
as R2X; ODE1, MLP and LightGBM predictions are read from the R2X cache.
  WEI    u = exp(-(lam t)^k)            lam, k from MLP[P,G,K,S]       (Weibull: k < 1 decelerating, k > 1 delayed)
  LOM    u = (1 + lam t / a)^(-a)       lam, a from MLP[P,G,K,S]       (gamma frailty; small a = fat tail)
  WEI_G  as WEI, lam from MLP[P,G,K,S], k from MLP[G] only (region)
  WEI_P  as WEI, lam from MLP[P,G,K,S], k from MLP[P] only (own size and calendar)
  python restoration_shape.py smoke   shapes, 20 steps, 300 storms, no readings
  python restoration_shape.py         -> results/v1/info_ceiling/restoration_shape.json
No LightGBM in this process (its predictions come from the R2X cache).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_SMOKE = sys.argv[1:2] == ["smoke"]
from restoration_curves import (CACHE_DIR, G, HID, K, LAGS, LR, OUT_GBM, OUT_TORCH, P, RES, S, SEED, STEPS, boot_gain,  # noqa: E402
                                curve_times, folds, prep, setup)

KINDS = ("WEI", "LOM", "WEI_G", "WEI_P")
OUT = CACHE_DIR / f"r2s_torch{'_smoke' if _SMOKE else ''}.npz"


def fit(kind, Xa, Xk, Y, M, tr, te, seed, steps):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    t = torch.tensor([L - 0.5 for L in LAGS], dtype=torch.float32)
    xa, xk = torch.tensor(Xa, dtype=torch.float32), torch.tensor(Xk, dtype=torch.float32)
    y, m = torch.tensor(np.nan_to_num(Y), dtype=torch.float32), torch.tensor(M, dtype=torch.float32)
    split = kind in ("WEI_G", "WEI_P")
    net = nn.Sequential(nn.Linear(xa.shape[1], HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1 if split else 2))
    params = list(net.parameters())
    if split:
        knet = nn.Sequential(nn.Linear(xk.shape[1], 16), nn.ReLU(), nn.Linear(16, 1)); params += list(knet.parameters())

    def fwd(ii):
        o = net(xa[ii]); lam = nn.functional.softplus(o[:, 0])[:, None] + 1e-4
        if kind == "LOM":
            al = nn.functional.softplus(o[:, 1] + 3.0)[:, None] + 0.05
            return torch.exp(-al * torch.log1p(lam * t[None, :] / al)), al.squeeze(-1)
        ok = knet(xk[ii])[:, 0] if split else o[:, 1]
        k = torch.exp(torch.clamp(ok, -2.5, 2.5))[:, None]
        return torch.exp(-torch.pow(lam * t[None, :], k)), k.squeeze(-1)

    opt = torch.optim.Adam(params, lr=LR); trt = torch.tensor(tr)
    for _ in range(steps):
        opt.zero_grad(); pr, _ = fwd(trt)
        loss = ((pr - y[trt]).abs() * m[trt]).sum() / m[trt].sum(); loss.backward(); opt.step()
    with torch.no_grad():
        pr, sh = fwd(torch.tensor(te))
    return pr.numpy(), sh.numpy()


def run(smoke):
    D, g, Y, M = setup(smoke)
    Xall, Xg, Xp = D[P + G + K + S].to_numpy(), D[G].to_numpy(), D[P].to_numpy()
    pred = {k: np.full(Y.shape, np.nan) for k in KINDS}; shape = {k: np.full(len(D), np.nan) for k in KINDS}
    for f, (tr, te) in enumerate(folds(g)):
        Za, Zg, Zp = prep(Xall, tr), prep(Xg, tr), prep(Xp, tr)
        for kind, xk in (("WEI", Za), ("LOM", Za), ("WEI_G", Zg), ("WEI_P", Zp)):
            pr, sh = fit(kind, Za, xk, Y, M, tr, te, SEED + f, 20 if smoke else STEPS)
            pred[kind][te] = pr; shape[kind][te] = sh
        print(f"SHP fold {f + 1} done", flush=True)
    np.savez(OUT, **pred, **{f"shape_{k}": v for k, v in shape.items()})
    return D, g, Y, M


def analyse(D, g, Y, M):
    z = np.load(OUT); r2x = np.load(OUT_TORCH(False))
    pred = {k: z[k] for k in KINDS}; pred["ODE1"] = r2x["ODE1"]; pred["MLP"] = r2x["MLP"]; pred["GBM"] = np.load(OUT_GBM(False))
    E = {k: (np.abs(np.nan_to_num(v) - np.nan_to_num(Y)) * M).sum(1) for k, v in pred.items()}
    nobs = M.sum(1)
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (SHP)", "rows": int(len(D)), "storms": int(len(np.unique(g))),
           "curve_mae": {k: float(v.sum() / nobs.sum()) for k, v in E.items()}}
    out["Y1"] = {"WEI_vs_ODE1": boot_gain(E["WEI"], E["ODE1"], g, SEED + 181), "LOM_vs_ODE1": boot_gain(E["LOM"], E["ODE1"], g, SEED + 182)}
    _, gi = np.unique(g, return_inverse=True)
    a1, aw, ag = np.bincount(gi, E["ODE1"]), np.bincount(gi, E["WEI"]), np.bincount(gi, E["GBM"])
    rng = np.random.default_rng(SEED + 183); cs = []
    for _ in range(2000):
        kk = rng.integers(0, len(a1), len(a1)); cs.append((a1[kk].sum() - aw[kk].sum()) / (a1[kk].sum() - ag[kk].sum()))
    c0 = (a1.sum() - aw.sum()) / (a1.sum() - ag.sum())
    out["Y2_gap_closed_by_WEI"] = [float(c0), float(np.quantile(cs, .025)), float(np.quantile(cs, .975))]
    out["Y3_WEI_G_vs_WEI_P"] = boot_gain(E["WEI_G"], E["WEI_P"], g, SEED + 184)
    out["WEI_vs_GBM"] = boot_gain(E["WEI"], E["GBM"], g, SEED + 185); out["WEI_vs_MLP"] = boot_gain(E["WEI"], E["MLP"], g, SEED + 186)
    obsT = np.c_[D.T50.fillna(72.0).clip(upper=72).to_numpy(), D.T90.fillna(72.0).clip(upper=72).to_numpy()]
    T = {k: curve_times(np.nan_to_num(v, nan=1.0)) for k, v in pred.items()}
    out["time_mae_h"] = {k: {"T50": float(np.abs(v[:, 0] - obsT[:, 0]).mean()), "T90": float(np.abs(v[:, 1] - obsT[:, 1]).mean())} for k, v in T.items()}
    k_w = z["shape_WEI"]; ok = np.isfinite(k_w)
    rk = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))  # noqa: E731
    burden, lp = D.g1_d0.to_numpy(float), D.logpeak.to_numpy(float)
    # partial rank correlation of k with burden given own peak (and vice versa)
    def prc(x, y, zc):
        rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, zc))
        ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
        return float(np.corrcoef(ex, ey)[0, 1])
    out["Y4"] = {"k_median": float(np.median(k_w[ok])), "k_share_below_1": float((k_w[ok] < 1).mean()),
                 "k_q10_q90": [float(np.quantile(k_w[ok], .1)), float(np.quantile(k_w[ok], .9))],
                 "spearman_k_burden": rk(k_w[ok], burden[ok]), "spearman_k_logpeak": rk(k_w[ok], lp[ok]),
                 "partial_k_burden_given_peak": prc(k_w[ok], burden[ok], lp[ok]), "partial_k_peak_given_burden": prc(k_w[ok], lp[ok], burden[ok]),
                 "k_median_by_burden_class": {nm: float(np.median(k_w[ok & m_])) for nm, m_ in
                                              (("<0.5%", D.b150.to_numpy() < .005), ("0.5-5%", (D.b150.to_numpy() >= .005) & (D.b150.to_numpy() < .05)),
                                               (">=5%", D.b150.to_numpy() >= .05))}}
    a_l = z["shape_LOM"]; okl = np.isfinite(a_l)
    out["Y4"]["LOM_alpha_median"] = float(np.median(a_l[okl])); out["Y4"]["spearman_alpha_burden"] = rk(a_l[okl], burden[okl])
    out["Y1_reading"] = bool(out["Y1"]["WEI_vs_ODE1"][1] > 0)
    out["Y2_reading"] = "two-parameter hazard captures most of the free-form advantage" if c0 >= .5 else "free-form shape remains"
    out["Y3_reading"] = bool(out["Y3_WEI_G_vs_WEI_P"][1] > 0)
    print(json.dumps(out, indent=1))
    (RES / "restoration_shape.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    D, g, Y, M = run(_SMOKE)
    if _SMOKE:
        z = np.load(OUT); print("smoke:", {k: (z[k].shape, bool(np.isfinite(z[k]).all())) for k in KINDS},
                                 "| k WEI range", float(np.nanmin(z["shape_WEI"])), float(np.nanmax(z["shape_WEI"])))
    else:
        analyse(D, g, Y, M)
