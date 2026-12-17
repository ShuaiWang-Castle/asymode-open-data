"""CA (post hoc, plan in notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md before any computation; does not change XB, G1 or T6):
how much of the XB comparison is decided by the 48 h window (T90 = 49 when a county is not restored within 48 h).
Existing predictions only; XB held-out rows pooled over the four origins, G1 weights and burden bins.
    python censor_audit.py   -> results/v1/info_ceiling/censor_audit.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from evidence import CACHE, ORIGINS, RES, pooled_obs, setup, t90_of
from ml_family import traj_pooled

ARMS = ("RKM", "AFT", "GRU", "GRUb", "GRUt", "GRUtp", "GNN", "GNNb", "GNNt", "GNNtp", "CAP")
PAIRS = (("RKM", "AFT"), ("GRUt", "GRUb"), ("GNNt", "GNNb"), ("RKM", "CAP"))


def main() -> None:
    import extrapolation as X
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]
    dev, held = X.xb_split(); U4 = np.tile(np.arange(n), 4); HO = np.isin(U4, held) & SEL
    b4 = np.concatenate([X.rings(d)[:, 1] for d in ORIGINS]); trmax = float(b4[np.isin(U4, dev) & SEL].max())
    P = {}
    t = []
    for j, d in enumerate(ORIGINS):
        z = np.load(CACHE / f"xb_RKM_d{d}.npz"); h = z["held"]; y0 = ctx["org"][j]["y0"]
        Q = np.full((n, 48), np.nan); Q[h] = z["P"]; tt = np.full(n, np.nan); tt[h] = t90_of(Q[h], y0[h]); t.append(tt)
    P["RKM"] = np.concatenate(t)
    P["AFT"] = np.load(CACHE / "xb_AFT_burden.npy")
    for a in ("GRU", "GRUb", "GNN", "GNNb", "GRUt", "GRUtp", "GNNt", "GNNtp"):
        P[a] = traj_pooled(a, ["xb"], n)
    P["CAP"] = np.full(4 * n, 49.0)
    ok = HO & np.all([np.isfinite(v) for v in P.values()], 0)
    bcl = np.digitize(b4, [0.05, trmax])
    subs = {"b<0.05": ok & (bcl == 0), "mid": ok & (bcl == 1), "beyond": ok & (bcl == 2), "all": ok}
    cens = To >= 49
    wavg = lambda v, s: float(np.average(v[s], weights=W[s])) if s.any() else float("nan")  # noqa: E731
    out = {"design": "post hoc CA (notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md); does not change XB, G1 or T6", "rows": int(ok.sum()),
           "training_max": trmax, "bins": {}}
    for nm, s in subs.items():
        d = {"rows": int(s.sum()), "observed_not_restored_w": wavg(cens.astype(float), s), "observed_t90_mean_w": wavg(To, s),
             "restored_rows": int((s & ~cens).sum()), "arms": {}}
        for a in ARMS:
            pc = P[a] >= 49
            sens = wavg(pc.astype(float), s & cens); spec = wavg((~pc).astype(float), s & ~cens)
            d["arms"][a] = {"mae_w": wavg(np.abs(P[a] - To), s), "pred_not_restored_w": wavg(pc.astype(float), s),
                            "sensitivity": sens, "specificity": spec, "balanced_accuracy": float(np.nanmean([sens, spec])),
                            "mae_restored_w": wavg(np.abs(P[a] - To), s & ~cens), "mae_not_restored_w": wavg(np.abs(P[a] - To), s & cens)}
        out["bins"][nm] = d
    keys, g, counts = X.boot(ctx["R4"], ctx["F4"], ok)
    AE = {a: np.abs(P[a] - To) for a in ARMS}
    out["gains_all_rows"] = {f"{a}_vs_{b}": X.gain(AE[a], AE[b], ok, W, g, counts) for a, b in PAIRS}
    out["gains_restored_rows"] = {f"{a}_vs_{b}": X.gain(AE[a], AE[b], ok & ~cens, W, g, counts) for a, b in PAIRS}
    rb = out["bins"]["beyond"]["arms"]
    out["reading_cap"] = ("beyond-range MAE of RKM equals the trivial cap rule" if abs(rb["RKM"]["mae_w"] - rb["CAP"]["mae_w"]) < 0.05
                          else "beyond-range MAE of RKM differs from the cap rule")
    out["reading_wrap"] = {H: ("wrapping better on all extreme storms" if out["gains_all_rows"][f"{H}t_vs_{H}b"][1] > 0 else
                               "wrapping gain visible only beyond the range" if out["gains_all_rows"][f"{H}t_vs_{H}b"][2] > 0 >= out["gains_all_rows"][f"{H}t_vs_{H}b"][1]
                               else "wrapping worse on all extreme storms") for H in ("GRU", "GNN")}
    (RES / "censor_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    f_ = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    for nm, d in out["bins"].items():
        print(f"== {nm}: {d['rows']} rows ({d['restored_rows']} restored), observed not restored {d['observed_not_restored_w']:.2f}", flush=True)
        for a, m in d["arms"].items():
            print(f"   {a:6s} MAE {m['mae_w']:5.2f} | pred not restored {m['pred_not_restored_w']:.2f} | sens {m['sensitivity']:.2f} spec {m['specificity']:.2f}"
                  f" bal.acc {m['balanced_accuracy']:.2f} | MAE restored {m['mae_restored_w']:5.2f} | MAE not restored {m['mae_not_restored_w']:5.2f}", flush=True)
    print("all-row gains:", {k: f_(v) for k, v in out["gains_all_rows"].items()}, flush=True)
    print("restored-row gains:", {k: f_(v) for k, v in out["gains_restored_rows"].items()}, flush=True)
    print("readings:", out["reading_cap"], "|", out["reading_wrap"], flush=True)


if __name__ == "__main__":
    main()
