"""Post hoc PH37 (notes/SCC_20261220_ZH.md, registered before running; readings only, changes no verdict).
For the methods of Table 1 (PH32's evaluation, ten seeds, prospective, alpha 0.10), both origins and periods:
  - cluster-aware noise levels: sqrt(2/pi) x the storm / event-chain bootstrap standard error of C3's coverage in each kind (TE) or
    size class (Size), averaged over kinds or classes, next to the binomial floors that treat aggregates as independent;
  - interval-score ratios to C3 by size class (pooled mean Winkler score within the class), with bootstrap intervals;
  - size-conditional error relative to each method's own coverage of 2-degree regions (mean over classes of |cov_class - cov_2deg|);
  - the prospective factors of C3 and CONF1 (mean over seeds).
  python rt_ph37.py [smoke]   -> results/v1/info_ceiling/rt_ph37.json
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
SMOKE = bool(_ARGS) and _ARGS[0] == "smoke"
SEEDS = (0,) if SMOKE else tuple(range(10))
NC, AL = 4, 0.10
REF = ("CONF1", "CQR", "CC", "WCP", "COCQR", "DEC", "C3", "IND")
NEWM = ("SZA", "SZC", "MVK")


def cell(origin, sp):
    fn = "PHX" if origin == "hindcast" else "RTX"
    Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS)
    ids = {k: d["storm"] for k, d in Pt.k.items()} if origin == "hindcast" else {k: Z[f"test|{k}|chain"] for k in Pt.k}
    CL = P3.Clusters(ids, 1 if origin == "hindcast" else 2); kinds_tr = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
    acc = P3.accumulate(Pt, Ptr, REF, AL, f"ph37{origin}{sp}", seeds=SEEDS); acc.update(Q2.accumulate_new(Pt, Ptr, NEWM, kinds_tr, seeds=SEEDS))
    kinds = [k for k in Pt.k if len(Pt.k[k]["y"])]; tk = [k for k in kinds if k != "cell2"]; cls = {k: Q2.cls_of(Pt.k[k]["n"]) for k in kinds}
    if SMOKE:
        return dict(methods=sorted(m for m in acc), kinds=len(kinds))

    def class_boot(a, which):
        bs, ps = [], []
        for j in range(NC):
            S, Cn = np.zeros(len(CL.U)), np.zeros(len(CL.U))
            for k in kinds:
                msk = cls[k] == j
                if msk.any():
                    S += np.bincount(CL.ix[k][msk], a[k][which][msk], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][msk], minlength=len(CL.U))
            den = CL.W @ Cn; bs.append((CL.W @ S) / np.where(den > 0, den, np.nan)); ps.append(S.sum() / max(Cn.sum(), 1))
        return np.stack(bs), np.array(ps)

    c3 = acc["C3"]; c3b, c3p = class_boot(c3, 0); kb = {k: CL.mean_boot(k, c3[k][0]) for k in kinds}
    ns_kind = [int(len(Pt.k[k]["y"])) for k in tk]; ns_cls = [int(sum(int((cls[k] == j).sum()) for k in kinds)) for j in range(NC)]
    noise = dict(TE_cluster=float(np.mean([np.sqrt(2 / np.pi) * np.nanstd(kb[k][0]) for k in tk])), TE_independent=float(np.mean(P3.noise_floor(ns_kind))),
                 Size_cluster=float(np.mean([np.sqrt(2 / np.pi) * np.nanstd(c3b[j]) for j in range(NC)])), Size_independent=float(np.mean(P3.noise_floor(ns_cls))))
    w3b, w3p = class_boot(c3, 1); out = {}
    for m, a in acc.items():
        if m.startswith("_"):
            continue
        cb, cp = class_boot(a, 0); wb, wp = class_boot(a, 1); g2b, g2p = CL.mean_boot("cell2", a["cell2"][0])
        rel_b = np.nanmean(np.abs(cb - g2b[None, :]), 0); rel_p = float(np.mean(np.abs(cp - g2p)))
        out[m] = dict(dW_by_class_vs_C3=[P3.ci((wb[j] / w3b[j] - 1) * 100, (wp[j] / w3p[j] - 1) * 100) for j in range(NC)],
                      size_rel_to_own_2deg=P3.ci(rel_b, rel_p), cov_2deg=P3.ci(g2b, g2p))
    fac = {m: float(np.mean([P3.factor_of(Ptr, m, sd, AL) for sd in SEEDS])) for m in ("C3", "CONF1")}
    return dict(noise=noise, methods=out, factors=fac, n_per_class=ns_cls, n_per_kind=dict(zip(tk, ns_kind)))


def main():
    out = {"design": "notes/SCC_20261220_ZH.md PH37 (registered before running)"}
    for origin in ("hindcast", "daily"):
        for sp in (("J4",) if SMOKE else ("J4", "J11")):
            out.setdefault(origin, {})[sp] = cell(origin, sp); print(origin, sp, "done", flush=True)
    if SMOKE:
        print("smoke ok:", {o: {s: v["methods"] for s, v in d.items()} for o, d in out.items() if o != "design"}, flush=True)
        return
    path = E.RES / "rt_ph37.json"
    path.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print("->", path, flush=True)


if __name__ == "__main__":
    main()
