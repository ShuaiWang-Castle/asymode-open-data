"""Descriptive: do the forecasts add up to the customer-hours on record? (development storms, held-out counties)

A check of 15 December, registered inside a scenario of notes/DECISION_LAYER_SCOPE_20261210_ZH.md, failed for the simpler version trained on the absolute error:
its customer-hours over 48 hours were 0.26 of the recorded ones (mark: 0.75 to 1.25). Here the same sum for the equation of the paper and for the version without
the asymmetries: all counties with a record at hour 48 (the definition of the check), and the cases that the paper scores (at least 1% of the customers out at the
start, all four starts). Intervals resample the storms.

usage: python level_check.py -> results/v1/info_ceiling/level_check.json"""
from __future__ import annotations

import json

import numpy as np

import evidence as E
from post_onset import ratio_ci
from probe import RES


def main():
    import screen
    ctx = E.setup(); n, w = ctx["n"], ctx["w"]; cust = ctx["F0"]["cust"].astype(float); P = {k: np.load(E.CACHE / f"path_{q}.npy").astype(float) for k, q in {"AsymODE": "QO_s1", "none": "none_s1"}.items()}; R = {}
    obs, fit, sel, rec = [], {k: [] for k in P}, [], []
    for j, o in enumerate(ctx["org"]):
        Fs = screen.shift_origin(ctx["F0"], o["d"]); m, y = Fs["m"][:, :48].astype(float), np.nan_to_num(Fs["y"][:, :48].astype(float))
        obs.append(cust * (m * y).sum(1)); sel.append(o["sel"]); rec.append(m.sum(1) > 0)
        for k, p in P.items(): fit[k].append(np.where(np.isnan(p[j]).any(1), np.nan, cust * (m * np.nan_to_num(p[j])).sum(1)))
    at = [o["d"] for o in ctx["org"]].index(48)
    for name, pick in (("all counties, start at hour 48", lambda v: v[at]), ("scored cases, four starts", np.concatenate)):
        ob, ok = pick(obs), (pick(rec) if "all" in name else pick(sel)); four = len(ob) == 4 * n; W, G = (ctx["W4"], ctx["G4"]) if four else (w, ctx["g"]); ok = ok & np.all([~np.isnan(pick(fit[k])) for k in P], 0)
        R[name] = dict(rows=int(ok.sum()), **{k: [1 - v for v in (lambda q: (q[0], q[2], q[1]))(ratio_ci(np.nan_to_num(pick(fit[k])), ob, ok, W, ctx["keys"], G, ctx["counts"]))] for k in P})
        print(name, R[name], flush=True)
    (RES / "level_check.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": main()
