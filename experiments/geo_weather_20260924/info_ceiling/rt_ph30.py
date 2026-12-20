"""Post hoc PH30 (notes/SCC_20261220_ZH.md, registered 2026-12-20 04:10 before running; defined after PH23's point estimates, a
summary of PH23; descriptive). Size-conditional transfer error: Size-TE = mean over aggregate-size classes (5-9, 10-19, 20-49, >= 50
counties, all kinds pooled) of |coverage - 0.90|, prospective calibration, alpha 0.10, ten seeds; storm (hindcast) or event-chain
(daily) bootstrap, B = 2000; intervals for Size-TE and for Size-TE(m) - Size-TE(C3) and TE(m) - TE(C3).
  python rt_ph30.py   -> results/v1/info_ceiling/rt_ph30.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402
E = P3.E

OUT = E.RES / "rt_ph30.json"
EDGES = (10, 20, 50)


def main():
    out = {"design": "notes/SCC_20261220_ZH.md PH30 (registered 2026-12-20 04:10 before running)"}
    for origin, fn in (("hindcast", "PHX"), ("daily", "RTX")):
        for sp in ("J4", "J11"):
            Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt, Ptr = E.P(Z, "test", P3.SEEDS), E.P(Z, "train", P3.SEEDS)
            ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Z[f"test|{k}|chain"] for k in Pt.k}
            CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2)
            meths = (P3.BASE_H if origin == "hindcast" else P3.BASE_D) + P3.NEW
            acc = P3.accumulate(Pt, Ptr, meths, 0.10, f"{origin}{sp}")
            kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]
            cls = {k: np.searchsorted(np.asarray(EDGES), Pt.k[k]["n"], side="right") for k in kinds}
            stats = {}
            for m, a in acc.items():
                bs, ps = [], []
                for j in range(4):
                    S = np.zeros(len(CL.U)); C = np.zeros(len(CL.U))
                    for k in kinds:
                        msk = cls[k] == j
                        if msk.any():
                            S += np.bincount(CL.ix[k][msk], a[k][0][msk], minlength=len(CL.U)); C += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
                    den = CL.W @ C; bs.append((CL.W @ S) / np.where(den > 0, den, np.nan)); ps.append(S.sum() / max(C.sum(), 1))
                size_b = np.nanmean(np.abs(np.stack(bs) - 0.90), 0); size_p = float(np.mean(np.abs(np.array(ps) - 0.90)))
                te_b = np.nanmean(np.stack([np.abs(CL.mean_boot(k, a[k][0])[0] - 0.90) for k in tk]), 0)
                te_p = float(np.mean([abs(a[k][0].mean() - 0.90) for k in tk]))
                stats[m] = dict(size_cov=[float(x) for x in ps], size_TE=(size_b, size_p), TE=(te_b, te_p))
            r = {}
            for m, s in stats.items():
                r[m] = dict(size_cov=s["size_cov"], size_TE=P3.ci(*s["size_TE"]), TE=P3.ci(*s["TE"]),
                            size_TE_minus_C3=P3.ci(s["size_TE"][0] - stats["C3"]["size_TE"][0], s["size_TE"][1] - stats["C3"]["size_TE"][1]),
                            TE_minus_C3=P3.ci(s["TE"][0] - stats["C3"]["TE"][0], s["TE"][1] - stats["C3"]["TE"][1]))
            r["_n_per_class"] = [int(sum(int((cls[k] == j).sum()) for k in kinds)) for j in range(4)]
            out.setdefault(origin, {})[sp] = r
            print(origin, sp, "done", flush=True)
    OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
