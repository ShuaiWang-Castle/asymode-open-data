"""Does the condition u + r <= 1 of Theorem 1 hold in the US forecasts of equation (2)? (descriptive; checks an assumption, reads no error)

The bounds of the two networks allow u + r up to 1.015. Here: the largest sum of the two hourly rates in the held-out forecasts of the next 48 hours,
on the development storms (each storm by the model that did not see it, four origins) and on the storms under a high load (all five models).

usage: python rate_sum.py    -> results/v1/info_ceiling/rate_sum.json"""
from __future__ import annotations

import json

import numpy as np

import evidence as E
import one_equation as O
from probe import RES, folds


def add(R, u, r):
    s = u[:, :48].astype(float) + r[:, :48].astype(float); R["largest"] = max(R["largest"], float(s.max())); R["county_hours"] += int(s.size); R["over_1"] += int((s > 1).sum()); R["over_0.5"] += int((s > .5).sum()); R["largest u"] = max(R["largest u"], float(u[:, :48].max())); R["largest r"] = max(R["largest r"], float(r[:, :48].max()))


def main():
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2); out = {}; new = lambda: {"largest": 0.0, "county_hours": 0, "over_1": 0, "over_0.5": 0, "largest u": 0.0, "largest r": 0.0}  # noqa: E731
    F0 = screen.load("v1D"); R = new()
    for d in E.ORIGINS:
        Fe = screen.attach_open(screen.shift_origin(F0, d), "v1D", d)
        for k, _, held in folds(): e = G.export(O.engine(Fe, k), Fe, held); add(R, e["u"], e["r"])
    out["development storms"] = R; print(R, flush=True)
    z = np.load(O.PANEL / "features_v1H.npz"); F0 = {k: z[k] for k in z.files}; n = len(F0["y0"]); R = new()
    for d in E.ORIGINS:
        Fe = screen.attach_open(screen.shift_origin(F0, d), "v1H", d)
        for k in range(1, 6): e = G.export(O.engine(Fe, k), Fe, np.arange(n)); add(R, e["u"], e["r"])
    out["storms under a high load"] = R; print(R, flush=True); (RES / "rate_sum.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": main()
