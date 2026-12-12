"""Post-hoc diagnostic of the failed WS screen (descriptive only; notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md):
where do WSM / WSpM lose to RKM, and is the operational-time state the cause?

- T90 error by depletion at the origin (y0 / m0: >= 0.9 at the peak, 0.5-0.9, < 0.5), seed 0, four origins pooled.
- WSM rolled out with the operational clock reset at the origin (m0 := y0, so e0 = 0).
- WSM rolled out with k = 1 (a = w = 0), i.e. the RK path inside the WS-trained model.

    python ws_diag.py   -> results/v1/info_ceiling/ws_diag.json
"""
from __future__ import annotations

import json

import numpy as np

from evidence import ORIGINS, RES, ROOT, ci, fmt, mae, ode, pooled_obs, setup, t90
from probe import folds
from weibull_shape import ARM, WS, ws_t90


def rollout_variant(F0, label, d, n, mode, variant):
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Fe = screen.attach_wshape(screen.attach_burden(screen.shift_origin(F0, d), "v1D", d, "real"), d, mode)
    if variant == "e0":
        Fe = dict(Fe); Fe["m0"] = np.asarray(Fe["y0"], np.float32).copy()
    P = np.full((n, 144), np.nan)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        if variant == "k1":
            with torch.no_grad():
                e.model.wshape.w.zero_(); e.model.wshape.a.zero_()
        P[held] = G.export(e, Fe, held)["P"].astype(float)
    return P


def main() -> None:
    ctx = setup(); To, SEL = pooled_obs(ctx); W = ctx["W4"]; F0, n = ctx["F0"], ctx["n"]
    T = {"RKM": ode(ctx, "RKM", "0"), "hostM": ode(ctx, "hostM", "0"), "WSM": ws_t90(ctx, "WSM", 0), "WSpM": ws_t90(ctx, "WSpM", 0)}
    lab, mode = WS["WSM"]; lab = lab.format(0)
    for v in ("e0", "k1"):
        T[f"WSM_{v}"] = np.concatenate([t90(ctx, f"{lab}_{v}", j, lambda d, v=v: rollout_variant(F0, lab, d, n, mode, v)) for j in range(4)])
    ok = SEL & np.all([~np.isnan(x) for x in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}
    # depletion at the origin: y0 / m0 with m0 the 72-h observed maximum before the origin (as attach_wshape)
    dep = []
    for o in ctx["org"]:
        d = o["d"]; y, ob = F0["y_full"][:, d:d + 72].astype(float), F0["obs_full"][:, d:d + 72].astype(bool)
        with np.errstate(all="ignore"):
            m0 = np.nan_to_num(np.nanmax(np.where(ob, y, np.nan), 1), nan=0.0)
        dep.append(np.where(m0 > 0, o["y0"] / np.maximum(m0, o["y0"]), 1.0))
    dep = np.concatenate(dep); dc = np.digitize(dep, [.5, .9])            # 0: < 0.5, 1: 0.5-0.9, 2: >= 0.9
    res = {"design": "post-hoc diagnostic of the WS screen (descriptive)", "rows": int(ok.sum()),
           "mae_h": {k: mae(v, ok, W) for k, v in AE.items()},
           "vs_RKM": {k: ci(AE[k], AE["RKM"], ok, ctx) for k in AE if k != "RKM"},
           "by_depletion": {}}
    for c, nm in enumerate(("y0/m0 < 0.5", "0.5-0.9", ">= 0.9 (at the peak)")):
        m = ok & (dc == c)
        res["by_depletion"][nm] = {"rows": int(m.sum()), "weight_share": float(W[m].sum() / W[ok].sum()),
                                   **{k: {"mae_w": mae(AE[k], m, W), "bias_w": float(np.average((T[k] - To)[m], weights=W[m]))} for k in T}}
    print("rows", res["rows"])
    for k, v in res["mae_h"].items():
        print(f"  {k:9s} MAE w {v:5.2f}" + (f"  vs RKM {fmt(res['vs_RKM'][k])}" if k in res["vs_RKM"] else ""))
    for nm, v in res["by_depletion"].items():
        print(f"  {nm} ({v['rows']} rows, weight {v['weight_share']:.2f}): " + "; ".join(f"{k} {v[k]['mae_w']:.2f} ({v[k]['bias_w']:+.1f})" for k in T))
    (RES / "ws_diag.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
