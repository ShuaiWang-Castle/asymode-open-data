"""Post hoc PH31 (notes/SCC_20261220_ZH.md, registered 2026-12-20 04:34 before running; descriptive, changes no verdict).
Daily origin: size-conditional coverage of the PH20 correlogram variants under prospective calibration (seeds 0-2): C3 (training
correlogram), C30 (floor fixed at 0), C3S (storm-weighted training fit) and CONF1. Regenerates nfc_parts/RTP_{split}.npz with
rt_ph.build (deterministic, as in PH20).
  python rt_ph31.py [--smoke]   -> results/v1/info_ceiling/rt_ph31.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph as PH  # noqa: E402  (registers the C30/C3S/C3O specs)
import rt_ph3 as P3  # noqa: E402

E = PH.E
SEEDS = (0, 1, 2)
SMOKE = "--smoke" in _ARGS
OUT = E.RES / ("rt_ph31_smoke.json" if SMOKE else "rt_ph31.json")
EDGES = (10, 20, 50)
METH = ("CONF1", "C3", "C30", "C3S")


def size_stats(Pt, acc, CL):
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]
    cls = {k: np.searchsorted(np.asarray(EDGES), Pt.k[k]["n"], side="right") for k in kinds}; st = {}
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
        st[m] = dict(size_cov=[float(x) for x in ps], size=(size_b, size_p), te=(te_b, te_p))
    out = {}
    for m, s in st.items():
        out[m] = dict(size_cov=s["size_cov"], size_TE=P3.ci(*s["size"]), TE=P3.ci(*s["te"]),
                      size_TE_minus_C3=P3.ci(s["size"][0] - st["C3"]["size"][0], s["size"][1] - st["C3"]["size"][1]),
                      TE_minus_C3=P3.ci(s["te"][0] - st["C3"]["te"][0], s["te"][1] - st["C3"]["te"][1]))
    out["_n_per_class"] = [int(sum(int((cls[k] == j).sum()) for k in kinds)) for j in range(4)]
    return out


def main():
    out = {"design": "notes/SCC_20261220_ZH.md PH31 (registered 2026-12-20 04:34 before running)"}
    for sp in ("J4", "J11"):
        if SMOKE:
            Z = np.load(E.PARTS / f"RTX_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS)
            print(sp, "smoke: kinds", len(Pt.k), "methods", METH[:2], flush=True); continue
        cgs = PH.build(sp)
        Z = np.load(E.PARTS / f"RTP_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS)
        CL = P3.Clusters({k: Z[f"test|{k}|chain"] for k in Pt.k}, 2)
        acc = P3.accumulate(Pt, Ptr, METH, 0.10, f"ph31{sp}", seeds=SEEDS)
        r = size_stats(Pt, acc, CL); r["correlograms"] = cgs
        out[sp] = r
        print(sp, "done", flush=True)
    OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
