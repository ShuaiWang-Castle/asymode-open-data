"""N4 (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): pre-storm severe-outage warning benchmark, registered
origin, severe = observed window peak >= 10%. Descriptive; existing held-out predictions only."""
from __future__ import annotations

import json

import numpy as np

from geo_evidence import fold_of_unit
from probe import OUT, RES, load_static
from score_dose import collect


def wauc(s, y, w):
    """Design-weighted Mann-Whitney AUC (ties count one half)."""
    pos, neg = y > 0, y == 0
    if not pos.any() or not neg.any():
        return np.nan
    o = np.argsort(s, kind="stable"); s_, y_, w_ = s[o], y[o], w[o]
    uniq, inv = np.unique(s_, return_inverse=True)
    wn = np.bincount(inv, weights=w_ * (y_ == 0)); wp = np.bincount(inv, weights=w_ * (y_ > 0))
    below = np.concatenate([[0], np.cumsum(wn)[:-1]])
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def main() -> None:
    s = load_static(); n = len(s["w"])
    w, reg, sysv, peak = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    sev = (peak >= .10).astype(float)
    ev = np.load(OUT / "event_oof.npz")
    scores = {"host": collect("v1_host_s0", n)[0], "hostF": collect("v1_hostf_s0", n)[0], "Zhu": collect("v1_zhu_s0", n)[0]}
    scores = {k: np.nanmax(v, 1) for k, v in scores.items()}
    scores["GBM_M1"], scores["GBM_M5"] = ev["M1_prob"].astype(float), ev["M5_prob"].astype(float)
    regs = sorted(set(reg))
    clim = np.zeros(n); fold = fold_of_unit(n)
    for k in range(1, 6):                                            # regime climatology: share severe in the other folds
        for r in regs:                                               # (constant within storm; informative for pooled AUC only)
            te, tr = (fold == k) & (reg == r), (fold != k) & (reg == r)
            if te.any():
                clim[te] = np.average(sev[tr], weights=w[tr])
    scores["CLIM"] = clim
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[idx[q][0]] for q in systems}
    rng = np.random.default_rng(20261210)
    by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    ok_all = np.all([np.isfinite(v) for v in scores.values()], 0)

    def stats(sc, sel_storms):
        ii = np.concatenate([idx[systems[q]] for q in sel_storms]); ii = ii[ok_all[ii]]
        res = {"auc": wauc(sc[ii], sev[ii], w[ii])}
        num, den, tp, fl, sv = 0.0, 0.0, 0.0, 0.0, 0.0
        for q in sel_storms:
            jj = idx[systems[q]]; jj = jj[ok_all[jj]]
            if sev[jj].any() and (sev[jj] == 0).any():
                a = wauc(sc[jj], sev[jj], w[jj]); num += a * len(jj); den += len(jj)
            k = int(np.ceil(0.1 * len(jj))); top = jj[np.argsort(-sc[jj], kind="stable")[:k]]
            tp += (w[top] * sev[top]).sum(); fl += w[top].sum(); sv += (w[jj] * sev[jj]).sum()
        res.update(within_storm_auc=num / den if den else np.nan, precision_top10=tp / fl if fl else np.nan, recall_top10=tp / sv if sv else np.nan)
        return res
    out = {"severe_units": int(sev.sum()), "units": int(ok_all.sum()), "arms": {}}
    allq = np.arange(len(systems))
    for name, sc in scores.items():
        pt = stats(sc, allq); bs = [stats(sc, d_) for d_ in draws[:1000]]
        row = {k: [float(pt[k]), float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))] for k in pt}
        if name.startswith("GBM") or name == "CLIM":
            row["brier"] = float(np.average((sc[ok_all] - sev[ok_all]) ** 2, weights=w[ok_all]))
        out["arms"][name] = row
        print(f"{name:7s} AUC {row['auc'][0]:.3f} [{row['auc'][1]:.3f},{row['auc'][2]:.3f}] | within-storm AUC {row['within_storm_auc'][0]:.3f} "
              f"[{row['within_storm_auc'][1]:.3f},{row['within_storm_auc'][2]:.3f}] | top-10% precision {row['precision_top10'][0]:.3f} recall {row['recall_top10'][0]:.3f}"
              + (f" | Brier {row['brier']:.4f}" if "brier" in row else ""), flush=True)
    base_rate = float(np.average(sev[ok_all], weights=w[ok_all])); out["severe_rate_weighted"] = base_rate
    print(f"weighted severe rate {base_rate:.4f}")
    (RES / "warning_benchmark.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
