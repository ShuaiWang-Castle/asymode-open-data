"""Descriptive summary for the scale-shape figure (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md; visualises R2M and
SHP, no new test): sample I restoration curves (remaining fraction at 12 lags after the peak) by quintile of the own peak
share, of the county's customers and of the 50-150 km regional burden, in hours and in units of each curve's own T50.

    python scale_shape.py     -> results/v1/info_ceiling/scale_shape.json
"""
from __future__ import annotations

import sys

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]       # restoration_curves parses sys.argv at import

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from restoration_curves import LAGS, RES, U, curve_times, load  # noqa: E402

TAU = np.geomspace(.25, 8, 26)                   # time in units of the curve's own T50
HOURS = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72], float)
B = 1000


def interp(Y, t):
    """Remaining fraction at times t (rows: episodes; t may differ by row), linear on [0, LAGS] with u(0) = 1."""
    tt = np.r_[0.0, LAGS]; out = np.full(t.shape, np.nan)
    for i in range(len(Y)):
        yy = np.r_[1.0, Y[i]]; ok = t[i] <= tt[-1]
        out[i, ok] = np.interp(t[i, ok], tt, yy)
    return out


def main() -> None:
    D = load(); Y = D[U].to_numpy(float); g = D.storm.to_numpy()
    T = curve_times(np.nan_to_num(Y, nan=1.0)); t50, t90 = T[:, 0], T[:, 1]
    ok = np.isfinite(Y).all(1) & (t50 < 72) & (t90 < 72)
    Y, t50, t90, g, D = Y[ok], t50[ok], t90[ok], g[ok], D[ok].reset_index(drop=True)
    norm = interp(Y, TAU[None, :] * t50[:, None]); hours = interp(Y, np.repeat(HOURS[None, :], len(Y), 0))
    res = {"rows": int(len(Y)), "storms": int(len(np.unique(g))), "tau": TAU.tolist(), "hours": HOURS.tolist(), "drivers": {}}
    _, gi = np.unique(g, return_inverse=True); rng = np.random.default_rng(20261212)
    for key, col in (("own_peak", "logpeak"), ("customers", "logcust"), ("burden_50_150", "g1_d0")):
        x = D[col].to_numpy(float); q = pd.qcut(pd.Series(x).rank(method="first"), 5, labels=False).to_numpy()
        cls = []
        for c in range(5):
            s = q == c
            # storm-cluster bootstrap of the class medians of T50 and T90/T50
            st = np.unique(gi[s]); m50, msh = [], []
            for _ in range(B):
                k = rng.choice(st, len(st)); w = np.bincount(k, minlength=gi.max() + 1)[gi[s]]
                o = np.argsort(t50[s]); cw = np.cumsum(w[o]); m50.append(t50[s][o][np.searchsorted(cw, cw[-1] / 2)])
                r = (t90 / t50)[s]; o = np.argsort(r); cw = np.cumsum(w[o]); msh.append(r[o][np.searchsorted(cw, cw[-1] / 2)])
            cls.append({"x_median": float(np.median(x[s])), "x_range": [float(x[s].min()), float(x[s].max())], "rows": int(s.sum()),
                        "T50_median_h": float(np.median(t50[s])), "T50_ci": [float(np.quantile(m50, .025)), float(np.quantile(m50, .975))],
                        "T90_over_T50_median": float(np.median((t90 / t50)[s])), "T90_over_T50_ci": [float(np.quantile(msh, .025)), float(np.quantile(msh, .975))],
                        "curve_hours_median": np.nanmedian(hours[s], 0).tolist(), "curve_tau_median": np.nanmedian(norm[s], 0).tolist(),
                        "curve_tau_q25": np.nanquantile(norm[s], .25, 0).tolist(), "curve_tau_q75": np.nanquantile(norm[s], .75, 0).tolist()})
        res["drivers"][key] = cls
        print(key, [(round(c_["x_median"], 3), round(c_["T50_median_h"], 2), round(c_["T90_over_T50_median"], 2), [round(v, 2) for v in c_["T90_over_T50_ci"]]) for c_ in cls])
    # spread of the five quintile curves in normalised time (max - min of the class medians), per driver
    for key, cls in res["drivers"].items():
        M = np.array([c_["curve_tau_median"] for c_ in cls]); res["drivers_spread_tau"] = res.get("drivers_spread_tau", {})
        res["drivers_spread_tau"][key] = float(np.nanmax(np.nanmax(M, 0) - np.nanmin(M, 0)))
    print("max spread of the quintile curves in t/T50:", res["drivers_spread_tau"])
    (RES / "scale_shape.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
