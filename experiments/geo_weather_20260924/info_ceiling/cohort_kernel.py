"""HZK66 (notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md): restoration as cohort survival. Every hour's new outage is a
cohort with its own clock; the out-stock at an origin is the sum of the surviving cohorts, and after the origin
  u(L) = sum_a A_a S(a + L - 0.5) / sum_a A_a S(a),   a = age at the origin (h) + 0.5, A_a = new outage of that hour
  (the lag clock L - 0.5 is R2X's, so the exponential kernel reproduces R2X's one-rate curve ODE1 exactly),
with S the cohort survival kernel. A_a: positive hourly increments of the outage fraction (net arrivals; restorations during
the rise are ignored) from 96 h before the peak to the origin, the largest 8 (origin 0) or 16 (origin 12) kept and renormalised.
Two origins on the R2X rows of sample I:
  origin 0  (the peak)        targets, inputs MLP[P,G,K,S], folds as R2X / SHP (remaining share at 12 lags after the peak)
  origin 12 (12 h after it)   rows with at least 10% of the peak left at +12 h; targets = the remaining share at
            L = 1..60 h after the origin relative to the stock at the origin; inputs P, G and K at +12 h, S, and the own
            depletion so far (share left at +12 h, mean share over the first 12 h)
Kernels (parameters from one trunk of the inputs; x = lam a, lam = softplus(.) + 1e-4; B = {x, log(1 + x^m), m = 0.5,1,2,4}):
  EXPc   S = exp(-x)                               no memory: equals one rate per curve
  DSKs   S = exp(-sum_j w_j B_j(x)), w_j global      stationary deep kernel (accelerated time, flexible baseline)
  DSKn   S = exp(-sum_j w_j(inputs) B_j(x))          non-stationary deep kernel: the shape depends on the inputs
  DSKn_o as DSKn with one cohort of age 0.5 h at the origin (the clock restarts at the origin, as WS from the peak)
  MLP    free-form, 12 sigmoid outputs (origin 12 only; origin 0 reads R2X's)
Full-batch Adam, 1500 steps, lr 3e-3, L1 over observed lags; deep kernels start at the exponential (w = (1, 0, ...)).
  python cohort_kernel.py smoke              shapes, 20 steps, 300 storms, both origins (no readings)
  python cohort_kernel.py run <origin> K..   fit kernels -> evidence_cache/hzk66_o<origin>_<kind>.npz
  python cohort_kernel.py gbm12              LightGBM per lag at origin 12 (separate process: never with torch)
  python cohort_kernel.py analyse [origin]   -> results/v1/info_ceiling/cohort_kernel.json (one origin: cohort_kernel_o<origin>.json)
Folds are cached in evidence_cache/hzk66_folds, so a stopped run resumes with the same fits.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from restoration_curves import (CACHE_DIR, G, GEOM, HID, K, LAGS, LR, OUT_GBM, OUT_TORCH, P, RES, S, SEED, STEPS, U, boot_gain,  # noqa: E402
                                folds, gbm_lags, prep, setup)

KINDS = {0: ("EXPc", "DSKs", "DSKn", "DSKn_o"), 12: ("EXPc", "DSKs", "DSKn", "DSKn_o", "MLP")}
ORIGINS_ANALYSE = (0, 12)
TOPK, PRE, O12, REM_MIN = {0: 8, 12: 16}, 96, 12, 0.10                  # cohorts kept per row, by origin
LAGS12 = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 60]
G12 = ["g0_d12", "g1_d12", "g2_d12"]
K12 = ["k_n_d12", "k_w_d12", "k_rem_d12", "k_speed_d12", "k_el_d12", "k_near_rem_d12", "k_near_el_d12", "k_near_d_d12"]
OWN12 = ["own_rem_d12", "own_mean_d12"]
MS = (0.5, 1.0, 2.0, 4.0)
SERIES = CACHE_DIR / "restoration_series.npz"
OUT = lambda o, kind, smoke=False: CACHE_DIR / f"hzk66_o{o}_{kind}{'_smoke' if smoke else ''}.npz"  # noqa: E731
FOLD = lambda o, kind, f, smoke=False: CACHE_DIR / "hzk66_folds" / f"o{o}_{kind}_f{f}{'_smoke' if smoke else ''}.npz"  # noqa: E731


def cohorts(series, origin):
    """[rows, TOPK[origin]] ages at the origin and weights (sum 1) of the largest net arrivals from 96 h before the peak to the origin."""
    s = pd.DataFrame(series[:, :PRE + origin + 1].astype(np.float64).T).ffill().fillna(0.0).to_numpy().T
    inc = np.clip(np.diff(s, axis=1), 0.0, None)[:, ::-1]                    # inc[:, a] = new outage a hours before the origin
    order = np.argsort(-inc, axis=1)[:, :TOPK[origin]]; w = np.take_along_axis(inc, order, 1)
    tot = inc.sum(1); kept = np.where(tot > 0, w.sum(1) / np.where(tot > 0, tot, 1), 1.0)
    w[:, 0] += 1e-6
    return order.astype(np.float32), (w / w.sum(1, keepdims=True)).astype(np.float32), kept


def data(origin, smoke):
    """Rows, storms, targets, mask, inputs, lags, cohort ages / weights at the origin."""
    D, g, Y, M = setup(False)                                                # the R2X rows (restoration_curves.load)
    keep = pd.read_parquet(GEOM, columns=U)[U].notna().any(axis=1).to_numpy()
    ser = np.load(SERIES)["series"][keep]
    if origin == 0:
        X = D[P + G + K + S].to_numpy(); lags = LAGS; sel = np.ones(len(D), bool)
    else:
        s0 = ser[:, PRE + origin].astype(np.float64)
        rem = s0 / ser[:, PRE].astype(np.float64)
        ahead = ser[:, PRE + origin + np.array(LAGS12)].astype(np.float64) / np.where(s0 > 0, s0, np.nan)[:, None]
        Y = np.clip(ahead, 0, 1.5); M = np.isfinite(Y).astype(float); lags = LAGS12
        sel = np.isfinite(rem) & (rem >= REM_MIN) & (M.sum(1) >= 6)
        X = D[P + G12 + K12 + S + OWN12].to_numpy()
    age, wa, kept = cohorts(ser, origin)
    if smoke:
        sel &= np.isin(g, np.unique(g)[:300])
    ix = np.where(sel)[0]
    return D.iloc[ix].reset_index(drop=True), g[ix], Y[ix], M[ix], X[ix], lags, age[ix], wa[ix], kept[ix], ix


def fit(kind, X, age, wa, Y, M, lags, tr, te, seed, steps=STEPS):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    Lg = torch.tensor([L - 0.5 for L in lags], dtype=torch.float32)               # lag clock as R2X's ODE1 (EXPc == ODE1 at origin 0)
    x = torch.tensor(X, dtype=torch.float32); y, m = torch.tensor(np.nan_to_num(Y), dtype=torch.float32), torch.tensor(M, dtype=torch.float32)
    A = torch.tensor(age, dtype=torch.float32) + 0.5; Wa = torch.tensor(wa, dtype=torch.float32)
    if kind == "DSKn_o":
        A = torch.full_like(A[:, :1], 0.5); Wa = torch.ones_like(Wa[:, :1])
    nb = 1 + len(MS)
    if kind == "MLP":
        net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(lags)))
        params = list(net.parameters())
    else:
        nout = {"EXPc": 1, "DSKs": 1, "DSKn": 1 + nb, "DSKn_o": 1 + nb}[kind]
        net = nn.Sequential(nn.Linear(x.shape[1], HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, nout))
        wg = nn.Parameter(torch.zeros(nb)); params = list(net.parameters()) + ([wg] if kind == "DSKs" else [])
        with torch.no_grad():                                  # deep kernels start at the exponential: w = (1, ~0, ..., ~0)
            if kind == "DSKs":
                wg.copy_(torch.tensor([0.5413] + [-6.0] * len(MS)))
            if kind in ("DSKn", "DSKn_o"):
                net[4].bias[1:].copy_(torch.tensor([0.5413] + [-6.0] * len(MS)))
    msv = torch.tensor(MS, dtype=torch.float32)

    def weights(h):
        return nn.functional.softplus(wg)[None, :].expand(len(h), nb) if kind == "DSKs" else nn.functional.softplus(h[:, 1:])

    def cumhaz(h, logt):                                       # log(1 + x^m) = softplus(m log x): stable, no clamping
        logx = torch.log(nn.functional.softplus(h[:, :1]) + 1e-4) + logt
        if kind == "EXPc":
            return torch.exp(logx)
        Bx = torch.cat([torch.exp(logx)[..., None], nn.functional.softplus(logx[..., None] * msv)], -1)
        return (Bx * weights(h)[:, None, :]).sum(-1)

    def fwd(ii):
        h = net(x[ii])
        if kind == "MLP":
            return torch.sigmoid(h), h
        a = A[ii]; wa_ = Wa[ii]; n0 = a.shape[1]
        logt = torch.log(torch.cat([a, (a[:, :, None] + Lg[None, None, :]).reshape(len(ii), -1)], 1))
        Sv = torch.exp(-cumhaz(h, logt))
        s0 = (wa_ * Sv[:, :n0]).sum(1).clamp_min(1e-12)
        sl = (wa_[:, :, None] * Sv[:, n0:].reshape(len(ii), n0, len(lags))).sum(1)
        return sl / s0[:, None], h

    opt = torch.optim.Adam(params, lr=LR); trt = torch.tensor(tr); loss = torch.tensor(float("nan"))
    for _ in range(steps):
        opt.zero_grad(); pr, _ = fwd(trt)
        loss = ((pr - y[trt]).abs() * m[trt]).sum() / m[trt].sum(); loss.backward(); opt.step()
    with torch.no_grad():
        pr, h = fwd(torch.tensor(te))
        shape = weights(h).numpy() if kind in ("DSKs", "DSKn", "DSKn_o") else None
    return pr.numpy(), shape, float(loss.detach())


def run(origin, kinds, smoke=False):
    D, g, Y, M, X, lags, age, wa, kept, _ = data(origin, smoke)
    print(f"origin +{origin} h: rows", len(D), "| storms", len(np.unique(g)), "| median share of net arrivals kept", round(float(np.median(kept)), 4),
          "| median weighted age at the origin (h)", round(float(np.median((age * wa).sum(1))), 2), flush=True)
    for kind in kinds:
        pred = np.full(Y.shape, np.nan); shp = None; losses = []
        for f, (tr, te) in enumerate(folds(g)):
            ff = FOLD(origin, kind, f, smoke)                    # per-fold cache: a restarted run resumes (same seed, same fit)
            if ff.exists():
                z = np.load(ff); pr, loss = z["pred"], float(z["loss"]); sh = z["shape"] if z["shape"].size else None
            else:
                pr, sh, loss = fit(kind, prep(X, tr), age, wa, Y, M, lags, tr, te, SEED + f, 20 if smoke else STEPS)
                np.savez(ff, pred=pr, shape=(sh if sh is not None else np.zeros(0)), loss=np.array(loss))
            pred[te] = pr; losses.append(loss)
            if sh is not None:
                shp = np.full((len(D), sh.shape[1]), np.nan) if shp is None else shp; shp[te] = sh
            print(f"o{origin} {kind} fold {f + 1} done, train loss {loss:.4f}", flush=True)
        np.savez(OUT(origin, kind, smoke), pred=pred, shape=(shp if shp is not None else np.zeros(0)), losses=np.array(losses))
        if smoke:
            print(f"o{origin} {kind}: pred finite", bool(np.isfinite(pred).all()), "| range", round(float(np.nanmin(pred)), 4), round(float(np.nanmax(pred)), 4))


def gbm12(smoke=False):
    D, g, Y, M, X, lags, age, wa, kept, _ = data(O12, smoke)
    pred = np.full(Y.shape, np.nan)
    for f, (tr, te) in enumerate(folds(g)):
        ff = FOLD(O12, "GBM", f, smoke)
        if ff.exists():
            pred[te] = np.load(ff)["pred"]
        else:
            pred[te] = gbm_lags(np.nan_to_num(X.astype(float), nan=-9.0), Y, M, tr, te, rounds=20 if smoke else 400)
            np.savez(ff, pred=pred[te])
        print(f"GBM o12 fold {f + 1} done", flush=True)
    np.savez(OUT(O12, "GBM", smoke), pred=pred)


def times(pred, lags, thr):
    """First crossing (h) of thr on the lag grid, linear interpolation, max lag + 1 if not reached (as curve_times)."""
    tt = np.array(lags, float); out = np.full(len(pred), tt[-1] + 1)
    below = pred <= thr; first = np.where(below.any(1), below.argmax(1), -1)
    for i in np.flatnonzero(first >= 0):
        j = first[i]
        out[i] = tt[0] if j == 0 else tt[j - 1] + (tt[j] - tt[j - 1]) * (pred[i, j - 1] - thr) / max(pred[i, j - 1] - pred[i, j], 1e-9)
    return out


def analyse():
    res = {"design": "notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md (HZK66)"}
    fmt = lambda v: f"{100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]"  # noqa: E731
    for origin in ORIGINS_ANALYSE:
        D, g, Y, M, X, lags, age, wa, kept, _ = data(origin, False)
        pred = {k: np.load(OUT(origin, k))["pred"] for k in KINDS[origin]}
        if origin == 0:
            r2x = np.load(OUT_TORCH(False)); pred["ODE1"] = r2x["ODE1"]; pred["MLP"] = r2x["MLP"]; pred["GBM"] = np.load(OUT_GBM(False))
            pred["WEI_SHP"] = np.load(CACHE_DIR / "r2s_torch.npz")["WEI"]
        else:
            pred["GBM"] = np.load(OUT(O12, "GBM"))["pred"]
        E = {k: (np.abs(np.nan_to_num(v) - np.nan_to_num(Y)) * M).sum(1) for k, v in pred.items()}
        r = {"rows": int(len(D)), "storms": int(len(np.unique(g))), "median_share_kept": float(np.median(kept)),
             "median_weighted_age_h": float(np.median((age * wa).sum(1))), "curve_mae": {k: float(v.sum() / M.sum()) for k, v in E.items()}}
        pairs = [("DSKn", "DSKs"), ("DSKn", "DSKn_o"), ("DSKn", "GBM"), ("DSKn", "MLP"), ("DSKn", "EXPc"), ("DSKs", "GBM"), ("DSKs", "EXPc")]
        if origin == 0:
            pairs += [("EXPc", "ODE1"), ("DSKn", "WEI_SHP")]
        r["gains"] = {f"{a}_vs_{b}": boot_gain(E[a], E[b], g, SEED + i) for i, (a, b) in enumerate(pairs)}
        r["Q1_pass"] = bool(r["gains"]["DSKn_vs_DSKs"][1] > 0); r["Q2_pass"] = bool(r["gains"]["DSKn_vs_DSKn_o"][1] > 0)
        q3 = r["gains"]["DSKn_vs_GBM"]; r["Q3_reading"] = "deep kernel more accurate" if q3[1] > 0 else ("free-form more accurate" if q3[2] < 0 else "tie")
        bcol = "b150"; bc = np.digitize(np.nan_to_num(D[bcol].to_numpy(float)), [.005, .05])
        r["by_burden_class"] = {nm: {"rows": int((bc == c).sum()), **{k: float(E[k][bc == c].sum() / max(M[bc == c].sum(), 1)) for k in E}}
                                for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}
        shn = np.load(OUT(origin, "DSKn"))["shape"]
        r["DSKn_weights_median_by_burden_class"] = {nm: np.nanmedian(shn[bc == c], 0).round(4).tolist() for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}
        r["DSKs_weights"] = np.nanmedian(np.load(OUT(origin, "DSKs"))["shape"], 0).round(4).tolist()
        Yo = np.where(M > 0, Y, np.nan)
        for thr, nm in ((.5, "T50"), (.1, "T90")):
            obs = times(np.nan_to_num(Yo, nan=1.0), lags, thr); okr = np.isfinite(Yo).all(1)
            r[f"{nm}_abs_err_h_complete_rows"] = {k: float(np.mean(np.abs(times(np.nan_to_num(v), lags, thr)[okr] - obs[okr]))) for k, v in pred.items()}
        res[f"origin_{origin}"] = r
        print(f"== origin +{origin} h: rows {r['rows']} | storms {r['storms']} | kept {r['median_share_kept']:.3f} | median age {r['median_weighted_age_h']:.1f} h")
        print("  curve MAE", {k: round(v, 5) for k, v in r["curve_mae"].items()})
        for nm, v in r["gains"].items():
            print(f"  {nm}: {fmt(v)}")
        print("  Q1", r["Q1_pass"], "| Q2", r["Q2_pass"], "| Q3", r["Q3_reading"])
        print("  DSKn weights by burden class", r["DSKn_weights_median_by_burden_class"], "| DSKs", r["DSKs_weights"])
        print("  T90 errors (h, complete rows)", {k: round(v, 2) for k, v in r["T90_abs_err_h_complete_rows"].items()})
    if f"origin_{O12}" in res:                              # the registered decision: Q2 at +12 h; kernel form by Q1 at +12 h
        r12 = res[f"origin_{O12}"]
        res["decision_N1"] = {"register_CKN1": bool(r12["Q2_pass"]), "kernel_context": "realz" if r12["Q1_pass"] else "real"}
        print("decision:", res["decision_N1"])
    name = "cohort_kernel.json" if len(ORIGINS_ANALYSE) == 2 else f"cohort_kernel_o{ORIGINS_ANALYSE[0]}.json"
    (RES / name).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    cmd = _ARGS[0]
    if cmd == "smoke":
        for o in (0, O12):
            run(o, KINDS[o], smoke=True)
    elif cmd == "run":
        o = int(_ARGS[1]); run(o, tuple(_ARGS[2:]) or KINDS[o])
    elif cmd == "gbm12":
        gbm12(smoke=len(_ARGS) > 1 and _ARGS[1] == "smoke")
    else:
        ORIGINS_ANALYSE = tuple(int(o) for o in _ARGS[1:]) or (0, O12)
        analyse()
