"""Reproducibility fix PH40 (notes/SCC_20261220_ZH.md; not a new analysis, no readings, changes no verdict).
Recomputes and stores the noise floors printed in Table 1 (PH37 inference correction), which were reported in the notes
but not written to any result file:
  expected |coverage - 0.90| of exactly calibrated aggregates (binomial), averaged over the kinds other than 2-degree
  regions (TE) or over the four size classes (Size), once with aggregates as the unit and once with storms (hindcast)
  or event chains (daily) as the unit.
  python rt_ph40_floor.py   -> results/v1/info_ceiling/rt_ph40_floor.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402
import rt_ph32 as Q2  # noqa: E402

E = P3.E
NC = 4


def cell(origin, sp):
    fn = "PHX" if origin == "hindcast" else "RTX"
    Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt = E.P(Z, "test", (0,))
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]
    ids = {k: (Pt.k[k]["storm"] if origin == "hindcast" else Z[f"test|{k}|chain"]) for k in kinds}
    n_kind = {k: int(len(Pt.k[k]["y"])) for k in tk}; c_kind = {k: int(len(np.unique(ids[k]))) for k in tk}
    cls = {k: Q2.cls_of(Pt.k[k]["n"]) for k in kinds}
    n_cls, c_cls = [], []
    for j in range(NC):
        n_cls.append(int(sum(int((cls[k] == j).sum()) for k in kinds)))
        c_cls.append(int(len(np.unique(np.concatenate([np.asarray(ids[k])[cls[k] == j] for k in kinds])))))
    return dict(TE_aggregates=100 * P3.noise_floor(list(n_kind.values())), TE_clusters=100 * P3.noise_floor(list(c_kind.values())),
                Size_aggregates=100 * P3.noise_floor(n_cls), Size_clusters=100 * P3.noise_floor(c_cls),
                n_per_kind=n_kind, clusters_per_kind=c_kind, n_per_class=n_cls, clusters_per_class=c_cls)


if __name__ == "__main__":
    out = {f"{o}_{sp}": cell(o, sp) for o in ("hindcast", "daily") for sp in ("J4", "J11")}
    p = E.RES / "rt_ph40_floor.json"; p.write_text(json.dumps(out, indent=1))
    for c, v in out.items():
        print(c, "TE %.1f / %.1f  Size %.1f / %.1f" % (v["TE_aggregates"], v["TE_clusters"], v["Size_aggregates"], v["Size_clusters"]))
