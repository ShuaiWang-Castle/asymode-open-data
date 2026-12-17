"""Post hoc descriptive check for ID96 (notes/INDIST96_SCOPE_20261217_ZH.md; changes no verdict): the bin above the XB
training maximum, with and without the one development row whose burden equals that maximum exactly.
Reads the ID96 caches only; trains nothing.

    python indist96_bin_check.py
"""
from __future__ import annotations

import numpy as np

import extrapolation as X
import indist96 as I

XB_MAX = 0.2178347110748291


def main() -> None:
    ctx = I.setup(); n = ctx["n"]; W = ctx["W4"]; To, SEL = I.obs96(ctx)
    T = {f"{a}_s{sd}": np.load(I.CACHE / f"id96_{a}_s{sd}.npy") for a in I.ODE_ARMS for sd in I.SEEDS}
    for m in I.DIRECT:
        T[m] = np.load(I.CACHE / f"id96_{m}.npy")
    T["CAP97"] = np.full(4 * n, float(I.H + 1))
    ok = SEL & np.isfinite(To) & np.all([np.isfinite(v) for v in T.values()], 0)
    T["RKM"] = np.mean([T[f"RKM_s{sd}"] for sd in I.SEEDS], 0)          # shown at the boundary row only
    AE = {k: np.abs(v - To) for k, v in T.items()}
    AE["RKM"] = np.mean([AE[f"RKM_s{sd}"] for sd in I.SEEDS], 0)       # seed-mean absolute error, as in score()
    b4 = np.concatenate([X.rings(d)[:, 1] for d in I.ORIGINS])
    show = ("RKM", "AFT_burden", "GBM_burden", "GBMlt_burden", "DHb", "CAP97")
    eq = np.flatnonzero(ok & (b4 == XB_MAX))
    for i in eq:
        print(f"row at the maximum: weight {W[i]:.1f}, observed {To[i]:.0f} h,", {k: round(float(T[k][i]), 1) for k in show if k != "CAP97"})
    for nm, q in (("burden >= max (score bins)", ok & (b4 >= XB_MAX)), ("burden > max", ok & (b4 > XB_MAX))):
        print(f"{nm}: {int(q.sum())} rows, weight sum {W[q].sum():.1f}")
        print("  weighted  ", {k: round(float(np.average(AE[k][q], weights=W[q])), 2) for k in show})
        print("  unweighted", {k: round(float(AE[k][q].mean()), 2) for k in show})


if __name__ == "__main__":
    main()
