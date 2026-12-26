"""How many counties had nobody out shortly before a storm put 1% of their customers out (descriptive; development storms of the designed panel).

  python start_zero.py    -> results/v1/info_ceiling/start_zero.json

A county counts if it goes from under 1% at the start of its window to at least 1% within the window. k hours before the first hour at 1% or more we
look up the recorded count; hours that lie before the window or have no record are left out. "nobody at some hour of the last" k hours is the share of counties with a
recorded zero within these k hours. Every county-event counts once; "weighted" uses the design weights."""
from __future__ import annotations

import json

import numpy as np

from probe import RES

HOURS = (1, 2, 3, 4, 6, 9, 12, 18, 24)


def main():
    import new_storms as N
    z = np.load(N.OUT / "features_v1D.npz"); y, m, w = z["y"].astype(float), z["m"], z["w"].astype(float); Y = np.c_[z["y0"].astype(float), np.where(m > 0, y, np.nan)]; fam = z["family"].astype(str)
    hit = np.nan_to_num(Y) >= .01; first = np.where(hit.any(1), hit.argmax(1), -1); ix = np.where(first > 0)[0]; near = {}
    for k in HOURS:
        s = ix[first[ix] >= k]; v = Y[s, first[s] - k]; ok = np.isfinite(v); near[str(k)] = dict(counties=int(ok.sum()), share=float((v[ok] <= 0).mean()), weighted=float(np.average(v[ok] <= 0, weights=w[s][ok])))
    day = np.array([np.nanmin(Y[i, max(0, first[i] - 24):first[i]]) <= 0 for i in ix]); D = {"counties": len(ix), "storms": len(set(fam[ix])), "at 1% from the first hour": int((first == 0).sum()), "nobody out, hours before": near, "nobody at some hour of the day before": float(day.mean()), "nobody at some hour of the last": {str(k): float(np.mean([(Y[i, max(0, first[i] - k):first[i]] <= 0).any() for i in ix])) for k in HOURS}, "nobody at some hour of the day before, weighted": float(np.average(day, weights=w[ix]))}
    (RES / "start_zero.json").write_text(json.dumps(D, indent=1) + "\n"); print(json.dumps(D))


if __name__ == "__main__": main()
