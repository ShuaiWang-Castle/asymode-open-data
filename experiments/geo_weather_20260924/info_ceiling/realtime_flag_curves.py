"""DEC-T2 (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, DEC-T2 section; descriptive only): recall curves and recall by
county size at the real-time trigger, from the DEC-T rows and the same deterministic out-of-fold predictions.
  python realtime_flag_curves.py   -> results/v1/info_ceiling/realtime_flag_curves.json (+ oof cache for the figure)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from early_flag import oof_prob  # noqa: E402
from probe import RES, ROOT  # noqa: E402

CACHE_DIR = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
ROWS = CACHE_DIR / "realtime_flag_rows.parquet"
OOF = CACHE_DIR / "realtime_flag_oof.npz"                               # not in git
S6 = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac"]
KS = np.arange(1, 31)


def main() -> None:
    D = pd.read_parquet(ROWS)
    D = D[D.a24_t.notna()].reset_index(drop=True)                       # as in realtime_flag.main
    j = D.J1_t.to_numpy(); c = D.county.to_numpy()
    sj = pd.Series(np.nan_to_num(j)).groupby(c).transform("sum").to_numpy(); kj = pd.Series(np.isfinite(j).astype(float)).groupby(c).transform("sum").to_numpy()
    D["J1cty_t"] = np.where(kj - np.isfinite(j) > 0, (sj - np.nan_to_num(j)) / np.maximum(kj - np.isfinite(j), 1), np.nan)
    D["msin_t"] = np.sin(2 * np.pi * D.month_t / 12); D["mcos_t"] = np.cos(2 * np.pi * D.month_t / 12)
    P = ["logm", "logcust", "hour_t", "msin_t", "mcos_t", "year"]; Gt = ["g0_t", "g1_t", "g2_t"]; St = [f"{s}_t" for s in S6] + ["J1cty_t"]
    sets = {"P": P, "P+G": P + Gt, "P+S": P + St, "P+G+S": P + Gt + St}
    y = (D.a24_t.to_numpy() >= .5).astype(int); g = D.storm.to_numpy()
    sc = {k: oof_prob(D[v].to_numpy(float), y, g) for k, v in sets.items()}
    np.savez(OOF, y=y, logcust=D.logcust.to_numpy(), **{k.replace("+", "plus"): v for k, v in sc.items()})
    n = len(y); order = {k: np.argsort(-v, kind="stable") for k, v in sc.items()}
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DEC-T2, descriptive)", "rows": int(n), "long": int(y.sum()),
           "recall_curve": {k: [float(y[o[:int(round(kk / 100 * n))]].sum() / y.sum()) for kk in KS] for k, o in order.items()}, "k_percent": KS.tolist()}
    cust = np.exp(D.logcust.to_numpy()); terc = np.quantile(cust, [1 / 3, 2 / 3]); sz = np.digitize(cust, terc)
    small = cust < np.median(cust)
    out["size_tercile_bounds_customers"] = [float(t) for t in terc]
    out["long_by_tercile"] = [int(y[sz == t].sum()) for t in range(3)]
    out["recall_top10_by_tercile"] = {}; out["small_share_of_flagged_long"] = {}
    for k, o in order.items():
        top = np.zeros(n, bool); top[o[:int(round(.1 * n))]] = True
        out["recall_top10_by_tercile"][k] = [float((top & (y == 1) & (sz == t)).sum() / max((y[sz == t] == 1).sum(), 1)) for t in range(3)]
        out["small_share_of_flagged_long"][k] = float((top & (y == 1) & small).sum() / max((top & (y == 1)).sum(), 1))
    out["small_share_of_all_long"] = float((y[small] == 1).sum() / y.sum())
    print(json.dumps({k: v for k, v in out.items() if k != "recall_curve"}, indent=1))
    print("recall at 5/10/20%:", {k: [round(v[i], 3) for i in (4, 9, 19)] for k, v in out["recall_curve"].items()})
    (RES / "realtime_flag_curves.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
