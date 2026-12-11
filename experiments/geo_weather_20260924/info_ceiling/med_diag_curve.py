"""MED diagnosis 2 -> results/v1/info_ceiling/med_diag_curve.json. Diagnosis 2 (post hoc): (a) pointwise-median curve tables -> crossing time (is the median trajectory ETR-consistent?);
(b) does the ODE's predicted time carry information beyond the size x burden cells (EMPb x ODE-rank split)?"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
import evidence as E  # noqa: E402
from post_onset import SIZE_BINS  # noqa: E402
from probe import REGIMES, folds  # noqa: E402

import screen  # noqa: E402


def wmed(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum()
    return v[o][min(np.searchsorted(c, .5), len(v) - 1)]


def wmed_cols(V, M, w):
    """Pointwise weighted median over rows of V [k, H] where M > 0; NaN where no row is observed."""
    out = np.full(V.shape[1], np.nan)
    for t in range(V.shape[1]):
        s = M[:, t] > 0
        if s.any():
            out[t] = wmed(V[s, t], w[s])
    return out


ctx = E.setup(); w, n = ctx["w"], ctx["n"]; To, SEL = E.pooled_obs(ctx); W = ctx["W4"]; U = np.ones_like(W)
zb = np.load(E.ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
ar = np.arange(n)
T = {"EMPb": [], "MEDCURVEb": [], "MEDCURVEm": []}; BC = []
for j, o in enumerate(ctx["org"]):
    d, y0, sel, Toj = o["d"], o["y0"], o["sel"], o["To"]
    R = np.nan_to_num(zb["rings"][:, c0 + d - 1, :].astype(float)); bc = np.digitize(R[:, 1], E.BCUTS); BC.append(bc)
    T["EMPb"].append(E.tables(Toj, y0, sel, bc, w))
    Fs = screen.shift_origin(ctx["F0"], d); y, m = Fs["y"].astype(float)[:, :48], Fs["m"].astype(float)[:, :48]
    rel = np.where(y0[:, None] > 0, y / np.maximum(y0[:, None], 1e-12), 0.0)
    pb, pm = np.full(n, np.nan), np.full(n, np.nan)
    for k, dev, outer in folds():
        trs, tes = np.isin(ar, dev) & sel, np.isin(ar, outer) & sel
        for lo, hi in SIZE_BINS:
            cell = (y0 >= lo) & (y0 < hi)
            for key, groups, dest in (("b", [(bc == c) for c in range(3)], pb), ("m", [(ctx["reg"] == r) for r in REGIMES], pm)):
                for g in groups:
                    tr, te = trs & cell & g, tes & cell & g
                    if not te.any():
                        continue
                    if tr.sum() < 5:
                        tr = trs & cell
                    curve = wmed_cols(rel[tr], m[tr], w[tr])
                    below = np.nan_to_num(curve, nan=1.0) <= .1
                    dest[te] = float(np.argmax(below) + 1) if below.any() else 49.0
    T["MEDCURVEb"].append(pb); T["MEDCURVEm"].append(pm)
T = {k: np.concatenate(v) for k, v in T.items()}; BC4 = np.concatenate(BC)
ode = {f"RKF_s{s}": E.ode(ctx, "RKF", s) for s in "0123"}
ode.update({f"hostF_s{s}": E.ode(ctx, "hostF", s) for s in "0123"})
ok = SEL & np.all([~np.isnan(v) for v in list(T.values()) + list(ode.values())], 0)
fold_of = np.full(n, -1)
for k, dev, outer in folds():
    fold_of[outer] = k
F4 = np.tile(fold_of, 4); Y04 = np.concatenate([o["y0"] for o in ctx["org"]])
SB4 = np.digitize(Y04, [b[0] for b in SIZE_BINS[1:]])


def split_table(pred, nsplit=2):
    """EMPb cells further split by the ODE's predicted time (quantiles of the training rows in the cell)."""
    out = np.full(len(pred), np.nan)
    for k in np.unique(fold_of[fold_of >= 0]):
        for sb in range(4):
            for c in range(3):
                tr = ok & (F4 != k) & (SB4 == sb) & (BC4 == c); te = ok & (F4 == k) & (SB4 == sb) & (BC4 == c)
                if not te.any():
                    continue
                if tr.sum() < 5:
                    tr = ok & (F4 != k) & (SB4 == sb)
                qs = np.quantile(pred[tr], np.linspace(0, 1, nsplit + 1)[1:-1]); btr, bte = np.digitize(pred[tr], qs), np.digitize(pred[te], qs)
                idx = np.where(te)[0]
                for b in np.unique(bte):
                    s = btr == b
                    if s.sum() < 5:
                        s = np.ones_like(btr, bool)
                    out[idx[bte == b]] = wmed(To[tr][s], W[tr][s])
    return out


res = {"rows": int(ok.sum()), "mae": {}, "split": {}}
for k, v in T.items():
    ae = np.abs(v - To); res["mae"][k] = dict(w=E.mae(ae, ok, W), u=E.mae(ae, ok, U), bias_w=float(np.average((v - To)[ok], weights=W[ok])))
base = np.abs(T["EMPb"] - To)
for k, v in ode.items():
    sp = split_table(v); ae = np.abs(sp - To)
    res["split"][k] = dict(w=E.mae(ae, ok, W), u=E.mae(ae, ok, U), gain_vs_EMPb_w=E.ci(ae, base, ok, ctx),
                           gain_vs_EMPb_u=E.point(ae, base, ok, U))
json.dump(res, open(str(E.RES / "med_diag_curve.json"), "w"), indent=1)
print("rows", res["rows"])
for k, r in res["mae"].items():
    print(f"{k:10s} MAE w {r['w']:5.2f} u {r['u']:5.2f} bias w {r['bias_w']:+5.2f}")
for k, r in res["split"].items():
    print(f"EMPb x {k:9s} MAE w {r['w']:5.2f} u {r['u']:5.2f} vs EMPb w {E.fmt(r['gain_vs_EMPb_w'])} u {100 * r['gain_vs_EMPb_u']:+.1f}%")
