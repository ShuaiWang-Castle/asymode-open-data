"""Diagnosis (post hoc, not registered): why do ODE restoration times lose to the median tables?
Run from info_ceiling/: ../../../.venv/bin/python med_diag_bias.py -> results/v1/info_ceiling/med_diag_bias.json"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
import evidence as E  # noqa: E402
from post_onset import SIZE_BINS, empirical  # noqa: E402
from probe import REGIMES, folds  # noqa: E402

import screen  # noqa: E402

ctx = E.setup(); w, n = ctx["w"], ctx["n"]; To, SEL = E.pooled_obs(ctx); W = ctx["W4"]; R4 = ctx["R4"]
zb = np.load(E.ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])

T = {"EMP0": [], "EMPb": [], "CURVEm": [], "CURVEb": []}
mean_vs_median = []
for j, o in enumerate(ctx["org"]):
    d, y0, sel, Toj = o["d"], o["y0"], o["sel"], o["To"]
    R = np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float)); bc = np.digitize(R[:, 1], E.BCUTS)
    T["EMP0"].append(E.tables(Toj, y0, sel, None, w)); T["EMPb"].append(E.tables(Toj, y0, sel, bc, w))
    Fs = screen.shift_origin(ctx["F0"], d); y, m = Fs["y"].astype(float), Fs["m"].astype(float)
    # mean relative curve per size x regime (post_onset.empirical, the RMSE table) -> its crossing time
    P = empirical(y, m, w, y0, ctx["reg"])
    T["CURVEm"].append(E.t90_of(P, y0))
    # mean relative curve per size x burden class (same cells as EMPb) -> crossing time
    Pb = np.zeros_like(y); ar = np.arange(n)
    for k, dev, outer in folds():
        trs, tes = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
        for lo, hi in SIZE_BINS:
            cell = (y0 >= lo) & (y0 < hi)
            for c in range(3):
                tr, te = trs & cell & (bc == c), tes & cell & (bc == c)
                if not te.any():
                    continue
                if tr.sum() < 5:
                    tr = trs & cell
                ratio = (w[tr, None] * m[tr] * y[tr] / y0[tr, None]).sum(0) / np.maximum((w[tr, None] * m[tr]).sum(0), 1e-12)
                Pb[te] = np.clip(y0[te, None] * ratio[None, :], 0, 1)
    T["CURVEb"].append(E.t90_of(Pb, y0))
    # model-free: within each size x burden cell (all units, no folds), T90 of the weighted mean curve vs weighted median T90
    for lo, hi in SIZE_BINS:
        cell = sel & (y0 >= lo) & (y0 < hi)
        for c in range(3):
            cc = cell & (bc == c)
            if cc.sum() < 10:
                continue
            ratio = (w[cc, None] * m[cc] * y[cc] / y0[cc, None]).sum(0) / np.maximum((w[cc, None] * m[cc]).sum(0), 1e-12)
            below = ratio[:48] <= .1; tmean = float(np.argmax(below) + 1) if below.any() else 49.0
            o_ = np.argsort(Toj[cc]); cw = np.cumsum(w[cc][o_]) / w[cc].sum(); tmed = float(Toj[cc][o_][min(np.searchsorted(cw, .5), cc.sum() - 1)])
            mean_vs_median.append(dict(origin=d, size=f"{lo}-{hi}", bclass=c, n=int(cc.sum()), t90_of_mean_curve=tmean, median_t90=tmed,
                                       share_not_reached=float(np.average(Toj[cc] >= 49, weights=w[cc]))))
T = {k: np.concatenate(v) for k, v in T.items()}
for nm, seeds in (("hostF", "0123"), ("RKF", "0123"), ("RKpF", "123")):
    for sd in seeds:
        T[f"{nm}_s{sd}"] = E.ode(ctx, nm, sd)
T["BinF_s0"] = E.binf(ctx, "0"); T["BinF_s2"] = E.binf(ctx, "2")
ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0)
U = np.ones_like(W)
res = {"rows": int(ok.sum()), "obs_not_reached_w": float(np.average(To[ok] >= 49, weights=W[ok])),
       "obs_not_reached_u": float(np.mean(To[ok] >= 49)), "arms": {}}


def recal(pred, nb=10):
    """Cross-fitted monotone recalibration: per event fold, quantile bins of the prediction on the other folds' rows
    (themselves out-of-sample predictions), weighted median observed time per bin."""
    out = np.full_like(pred, np.nan); fold_of = np.full(n, -1)
    for k, dev, outer in folds():
        fold_of[outer] = k
    F4 = np.tile(fold_of, 4)
    for k in np.unique(fold_of[fold_of >= 0]):
        tr, te = ok & (F4 != k), ok & (F4 == k)
        qs = np.unique(np.quantile(pred[tr], np.linspace(0, 1, nb + 1)[1:-1]))
        btr, bte = np.digitize(pred[tr], qs), np.digitize(pred[te], qs)
        Tt, Wt = To[tr], W[tr]
        for b in np.unique(bte):
            s = btr == b
            if s.sum() < 5:
                s = np.ones_like(btr, bool)
            o_ = np.argsort(Tt[s]); cw = np.cumsum(Wt[s][o_]) / Wt[s].sum()
            out[np.where(te)[0][bte == b]] = Tt[s][o_][min(np.searchsorted(cw, .5), s.sum() - 1)]
    return out


for k, v in T.items():
    ae = np.abs(v - To)
    r = dict(mae_w=E.mae(ae, ok, W), mae_u=E.mae(ae, ok, U),
             bias_w=float(np.average((v - To)[ok], weights=W[ok])), bias_u=float(np.mean((v - To)[ok])),
             pred_not_reached_w=float(np.average(v[ok] >= 49, weights=W[ok])), pred_not_reached_u=float(np.mean(v[ok] >= 49)))
    rc = recal(v); aer = np.abs(rc - To)
    r.update(recal_mae_w=E.mae(aer, ok, W), recal_mae_u=E.mae(aer, ok, U))
    by = {}
    for g in REGIMES:
        s = ok & (R4 == g)
        by[g] = dict(bias_u=float(np.mean((v - To)[s])), mae_u=float(np.mean(ae[s])))
    r["by_regime"] = by
    res["arms"][k] = r
res["mean_curve_vs_median_cells"] = mean_vs_median
json.dump(res, open(str(E.RES / "med_diag_bias.json"), "w"), indent=1)
print("rows", res["rows"], "obs not reached w/u", round(res["obs_not_reached_w"], 3), round(res["obs_not_reached_u"], 3))
for k, r in res["arms"].items():
    print(f"{k:10s} MAE w {r['mae_w']:5.2f} u {r['mae_u']:5.2f} | bias w {r['bias_w']:+5.2f} u {r['bias_u']:+5.2f} | "
          f"pred49 w {r['pred_not_reached_w']:.2f} u {r['pred_not_reached_u']:.2f} | recal MAE w {r['recal_mae_w']:5.2f} u {r['recal_mae_u']:5.2f}")
print("cells: t90 of mean curve vs median t90")
for c in mean_vs_median:
    print(c)
