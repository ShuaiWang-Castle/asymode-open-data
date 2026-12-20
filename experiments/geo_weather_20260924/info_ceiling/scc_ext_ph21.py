"""PH21 (notes/SCC_20261220_ZH.md, registered before running; descriptive): PH18's design-effect check at the hindcast origin.
  python scc_ext_ph21.py   -> results/v1/info_ceiling/scc_ext_ph21.json
"""
from __future__ import annotations

import json
import sys

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import scc_ext_eval as E  # noqa: E402

OUT = E.RES / "scc_ext_ph21.json"


def main():
    J = json.loads((E.RES / "scc_ext.json").read_text()); out = {"design": "notes/SCC_20261220_ZH.md, PH21 (post hoc, registered before running)"}
    for sp in ("J4", "J11"):
        meta = json.loads((E.PARTS / f"PHX_{sp}_meta.json").read_text()); seeds = tuple(meta["seeds_done"])
        Z = np.load(E.PARTS / f"PHX_{sp}.npz"); Pt, Ptr = E.P(Z, "test", seeds), E.P(Z, "train", seeds); pro = J[sp]["PH4_PH6"]["prospective"]; out[sp] = {}
        for al in (0.10, 0.20):
            zq = ndtri(1 - al / 2); f = float(np.mean([E.prospective(Pt, Ptr, "C3", sd, al)[1] for sd in seeds])); rows = {}
            for k, d in Pt.k.items():
                dem = np.mean([d["DE"][sd] for sd in seeds], axis=0); pi = pro["IND"][str(al)][k]["cov"][0]; pc = pro["C3"][str(al)][k]["cov"][0]
                dei = float((zq / ndtri((1 + pi) / 2)) ** 2)
                rows[k] = dict(DE_mod_mean=float(dem.mean()), DE_mod_median=float(np.median(dem)), DE_imp=dei, r=float(dem.mean() / dei), cov_IND=pi, cov_C3=pc,
                               cov_C3_pred=float(np.mean(2 * ndtr(f * zq * np.sqrt(dem / dei)) - 1)))
            ks = list(rows)
            out[sp][str(al)] = dict(factor=f, kinds=rows, spearman_covC3_r=float(spearmanr([rows[k]["cov_C3"] for k in ks], [rows[k]["r"] for k in ks])[0]),
                                   mean_abs_pred_err=float(np.mean([abs(rows[k]["cov_C3"] - rows[k]["cov_C3_pred"]) for k in ks])))
        print(sp, {al: (round(v["factor"], 3), round(v["spearman_covC3_r"], 2), round(v["mean_abs_pred_err"], 3)) for al, v in out[sp].items()}, flush=True)
    OUT.write_text(json.dumps(out)); print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
