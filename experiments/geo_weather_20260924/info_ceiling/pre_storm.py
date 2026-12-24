"""What the population asymmetry is worth when a storm begins (report only; notes/THREE_ASYMMETRIES_SCOPE_20261223_ZH.md, "起报点在风暴之前").

  python pre_storm.py        -> results/v1/info_ceiling/pre_storm.json

Forecasts from the origin before the storm, 144 hours, held-out storms: the two-flow model without a load (v1_host_s0) against the same model with
epidemic flows and a learned seed (v1_sir_s0). Root mean squared error with design weights, all counties and the counties with nobody out at the origin."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence as E  # noqa: E402
from probe import RES  # noqa: E402


def paths(label: str, n: int) -> np.ndarray:
    P = np.full((n, 144), np.nan)
    for k in range(1, 6): z = np.load(E.RUNS / label / f"fold{k:02d}" / "outer.npz"); P[z["idx"]] = z["P"]
    assert np.isfinite(P).all(); return P


def main() -> None:
    ctx = E.setup(); F, n, w = ctx["F0"], ctx["n"], ctx["w"]; y, m, y0 = F["y"].astype(float), F["m"].astype(float), F["y0"].astype(float); A, B = paths("v1_host_s0", n), paths("v1_sir_s0", n); K = len(ctx["keys"]); res = {}
    first = np.where((np.where(m > 0, y, 0) >= .01).any(1), 1, 0)
    for name, s, h in (("all counties", y0 >= 0, 144), ("nobody out at the origin", y0 == 0, 144), ("nobody out at the origin, later at least 1% out", (y0 == 0) & (first == 1), 144), ("nobody out at the origin, first 48 hours", y0 == 0, 48), ("customers out at the origin", y0 > 0, 144)):
        a, b = (w * (((P - np.where(m > 0, y, P)) ** 2 * m)[:, :h].sum(1)) for P in (A, B)); c = w * m[:, :h].sum(1); g = [np.bincount(ctx["g"][s], v[s], K) for v in (a, b, c)]; q = [ctx["counts"] @ v for v in g]; r = lambda x, z: np.sqrt(x / z); d = 1 - r(q[0], q[1])
        bias = [float((w[s, None] * ((P - np.where(m > 0, y, P)) * m)[s][:, :h]).sum() / c[s].sum()) for P in (A, B)]
        res[name] = dict(rows=int(s.sum()), storms=int(len(set(ctx["g"][s]))), rmse=dict(two_populations=float(r(g[0].sum(), g[2].sum())), epidemic=float(r(g[1].sum(), g[2].sum()))), lower_by=[float(1 - r(g[0].sum(), g[1].sum())), float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))], mean_error=dict(two_populations=bias[0], epidemic=bias[1]))
        v = res[name]; print("%-50s rows %5d storms %3d  rmse %.4f against %.4f  lower by %.1f%% [%.1f, %.1f]" % (name, v["rows"], v["storms"], v["rmse"]["two_populations"], v["rmse"]["epidemic"], *(100 * x for x in v["lower_by"])))
    (RES / "pre_storm.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
