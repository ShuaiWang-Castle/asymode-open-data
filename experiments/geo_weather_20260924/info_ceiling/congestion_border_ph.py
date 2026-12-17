"""PH (post hoc, notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md): the size and distance checks of BD-b / BD-c applied to the
pseudo-border placebo. Reads the BD step table; the pseudo-jurisdictions are recomputed with the same seeds.
  python congestion_border_ph.py   -> results/v1/info_ceiling/congestion_border_ph.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from congestion_border import BSTEPS, PSEUDO_SEEDS, part_mats
from congestion_replication import county_table, haversine
from congestion_structure import fe_fit
from probe import RES


def main() -> None:
    fips, la, lo, cust = county_table()
    D = haversine(la, lo, la, lo)
    P, pc, _ = part_mats(fips, la, lo, cust, D)
    A = pd.read_parquet(BSTEPS)
    A["so1"] = A["s1"] + A["o1"]
    c = A["cty"].to_numpy().astype(np.int64)
    bd = json.loads((RES / "congestion_border.json").read_text())["fits"]
    ref_b, ref_c = bd["b"]["s0"][0], bd["c"]["s0"][0]
    f_ = lambda v: "absorbed" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"  # noqa: E731
    out = {"design": "notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md (PH, post hoc)", "ref_BD_b_Delta0": ref_b, "ref_BD_c_Delta0": ref_c}
    small = 0
    for sd in PSEUDO_SEEDS:
        sp, op = f"sp0_{sd}", f"op0_{sd}"
        A[f"spop_{sd}"] = A[sp] + A[op]
        csp, cop = pc[sp][c], pc[op][c]
        dsp = np.where(csp > 0, np.asarray(P[sp].multiply(D) @ cust).ravel()[c] / np.maximum(csp, 1e-300), np.nan)
        dop = np.where(cop > 0, np.asarray(P[op].multiply(D) @ cust).ravel()[c] / np.maximum(cop, 1e-300), np.nan)
        both = (csp > 0) & (cop > 0)
        S1 = A[both & (cop / np.where(both, csp + cop, 1) >= .5)].reset_index(drop=True)
        S2 = A[both & (dop <= dsp)].reset_index(drop=True)
        cols = [sp, f"spop_{sd}", "o0", "s1", "so1", "r2", "r3"]
        r1, r2 = fe_fit(S1, "dy", cols, "B", "clA"), fe_fit(S2, "dy", cols, "B", "clA")
        out[f"seed{sd}"] = {"PH1_size": r1, "PH2_distance": r2,
                            "both_share": float(both.mean()), "mean_customers_sp_op_both": [float(csp[both].mean()), float(cop[both].mean())],
                            "mean_distance_sp_op_both": [float(np.nanmean(dsp[both])), float(np.nanmean(dop[both]))]}
        v = r1[sp]
        if v is not None and v[1] <= 0 <= v[2] and v[0] < ref_b / 2:
            small += 1
        print(f"PH seed {sd}: PH-1 size Delta_p {f_(r1[sp])} (steps {r1['n_steps']}, storms {r1['n_storms']}) | "
              f"PH-2 distance Delta_p {f_(r2[sp])} (steps {r2['n_steps']}) | BD-b Delta0 {ref_b:+.4f}, BD-c {ref_c:+.4f}", flush=True)
    big = sum(1 for sd in PSEUDO_SEEDS if out[f"seed{sd}"]["PH1_size"][f"sp0_{sd}"] is not None
              and out[f"seed{sd}"]["PH1_size"][f"sp0_{sd}"][0] >= ref_b / 2)
    out["reading"] = ("placebo gap consistent with a size artifact; at matched sizes the gap is specific to state lines" if small >= 2 else
                      "gap not specific to state lines (finer organizational units or utility-level reporting)" if big >= 2 else "unclear")
    print("PH reading:", out["reading"], flush=True)
    (RES / "congestion_border_ph.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
