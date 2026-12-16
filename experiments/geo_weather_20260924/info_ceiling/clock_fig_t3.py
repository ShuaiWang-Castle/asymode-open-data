"""T3 (notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md): how each model's held-out prediction moves with the regional burden at the origin
(descriptive, no decision). XB rows and weights exactly as G1 (ml_family.py score): cached per-row predictions only, no fitting.
Bins of the 50-150 km ring burden: five quintile bins of the XB rows inside the training support, plus the rows beyond it.
Per bin and model: weighted share not reaching 90% restoration within 48 h (T90 >= 49), weighted mean T90, weighted mean bias.
  python clock_fig_t3.py   -> results/v1/info_ceiling/clock_fig_t3.json
"""
from __future__ import annotations

import json

import numpy as np

import extrapolation as X
from evidence import CACHE, ORIGINS, RES, pooled_obs, setup, t90_of
from ml_family import DHS, TRAJ, traj_pooled


def main() -> None:
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]
    dev, held = X.xb_split(); U4 = np.tile(np.arange(n), 4); HO = np.isin(U4, held) & SEL
    b4 = np.concatenate([X.rings(d)[:, 1] for d in ORIGINS]); trmax = float(b4[np.isin(U4, dev) & SEL].max())
    T = {}
    for a in ("RKM", "hostM", "RKuM"):
        if not all((CACHE / f"xb_{a}_d{d}.npz").exists() for d in ORIGINS):
            continue
        t = []
        for j, d in enumerate(ORIGINS):
            z = np.load(CACHE / f"xb_{a}_d{d}.npz"); h = z["held"]; y0 = ctx["org"][j]["y0"]
            P = np.full((n, 48), np.nan); P[h] = z["P"]; tt = np.full(n, np.nan); tt[h] = t90_of(P[h], y0[h]); t.append(tt)
        T[a] = np.concatenate(t)
    for m_ in ("AFT_burden", "GBM_burden"):
        T[m_] = np.load(CACHE / f"xb_{m_}.npy")
    for a in TRAJ:
        T[a] = traj_pooled(a, ["xb"], n)
    for a in DHS:
        T[a] = np.load(CACHE / f"ml_{a}_xb.npy")
    ok = HO & np.all([np.isfinite(v) for v in T.values()], 0)
    inside = ok & (b4 <= trmax); edges = np.quantile(b4[inside], [0.2, 0.4, 0.6, 0.8])
    cl = np.where(b4 > trmax, 5, np.digitize(b4, edges))
    out = {"design": "registered (notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md, T3; descriptive)", "rows": int(ok.sum()),
           "training_max": trmax, "quintile_edges_inside": edges.tolist(), "bins": []}
    for k in range(6):
        s = ok & (cl == k)
        if not s.any():
            continue
        w = W[s]
        e = {"bin": k, "rows": int(s.sum()), "b_lo": float(b4[s].min()), "b_hi": float(b4[s].max()),
             "b_mean_w": float(np.average(b4[s], weights=w)), "beyond_training": bool(k == 5),
             "not_reached_w": {"observed": float(np.average(To[s] >= 49, weights=w))}, "t90_mean_w": {"observed": float(np.average(To[s], weights=w))},
             "bias_w": {}}
        for a, v in T.items():
            e["not_reached_w"][a] = float(np.average(v[s] >= 49, weights=w))
            e["t90_mean_w"][a] = float(np.average(v[s], weights=w))
            e["bias_w"][a] = float(np.average(v[s] - To[s], weights=w))
        out["bins"].append(e)
    (RES / "clock_fig_t3.json").write_text(json.dumps(out, indent=1) + "\n")
    print("T3 ->", RES / "clock_fig_t3.json", "| rows", out["rows"], "| models", sorted(T), flush=True)


if __name__ == "__main__":
    main()
