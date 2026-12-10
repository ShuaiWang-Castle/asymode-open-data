"""VH1 scoring (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): history vulnerability arm vs the host.
Warning (predicted-peak ranking of severe county-events), 144-h RMSE, false peaks, learned history weights.
usage: python score_vh.py [arm labels ...]   (default v1_vh_s0; v1_vhp_s0 added when it exists)"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from probe import BOOT_SEED, B, REGIMES, RES, RUNS, load_static
from score_dose import collect
from warning_benchmark import wauc

HCOLS = ["h_days", "h_years", "h_n1", "h_n5", "h_n10", "h_n25", "h_n10_rate", "h_max", "h_top5", "h_q99", "miss_all", "miss_frac"]


def main(labels) -> None:
    s = load_static(); n = len(s["w"])
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, fam, sysv, peak = s["regime"].astype(str), s["family"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    sev = (peak >= .10).astype(float); S = peak >= .10
    arms = {"host": collect("v1_host_s0", n)[0]}
    for lab in labels:
        if (RUNS / lab).exists():
            arms[lab] = collect(lab, n)[0]
    av = np.all([~np.isnan(P).any(1) for P in arms.values()], 0) & (m.sum(1) > 0)
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sreg = {q: reg[idx[q][0]] for q in systems}
    rng = np.random.default_rng(20261210); by_reg = {}
    for si, q in enumerate(systems):
        by_reg.setdefault(sreg[q], []).append(si)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(1000)]
    one = np.ones(n)

    def warn(sc, sel, ww):
        num = den = tp = fl = sv = 0.0
        for q in sel:
            jj = idx[systems[q]]; jj = jj[av[jj]]
            if len(jj) == 0:
                continue
            if sev[jj].any() and (sev[jj] == 0).any():
                num += wauc(sc[jj], sev[jj], ww[jj]) * len(jj); den += len(jj)
            k = int(np.ceil(.1 * len(jj))); top = jj[np.argsort(-sc[jj], kind="stable")[:k]]
            tp += (ww[top] * sev[top]).sum(); fl += ww[top].sum(); sv += (ww[jj] * sev[jj]).sum()
        return dict(within_auc=num / den, precision_top10=tp / fl, recall_top10=tp / sv)
    pk = {k: np.nanmax(P, 1) for k, P in arms.items()}
    allq = np.arange(len(systems)); out = {"units": int(av.sum()), "warning": {}, "rmse": {}, "theta": {}, "customer_hours_top10": {}}
    # secondary decision metric (registered 2026-12-10): share of a storm's observed customer-outage-hours in its top 10%
    import pandas as pd
    from probe import FEAT, ROOT
    cust = pd.read_parquet(ROOT / "data" / "interim" / "eaglei_county_customers_2024.parquet")["customers"]
    cust.index = cust.index.astype(str).str.zfill(5)
    fips = np.load(FEAT, allow_pickle=False)["fips"].astype(str)
    CH = cust.reindex(fips).to_numpy(float) * (m * np.nan_to_num(y)).sum(1); CH = np.nan_to_num(CH)

    def cov_by_storm(sc):
        c, tot = np.full(len(systems), np.nan), np.zeros(len(systems))
        for si, q in enumerate(systems):
            jj = idx[q]; jj = jj[av[jj]]
            if len(jj) == 0 or CH[jj].sum() <= 0:
                continue
            k = int(np.ceil(.1 * len(jj))); top = jj[np.argsort(-sc[jj], kind="stable")[:k]]
            c[si] = CH[top].sum() / CH[jj].sum(); tot[si] = CH[jj].sum()
        return c, tot
    cov = {k: cov_by_storm(sc) for k, sc in pk.items()}

    def cov_stat(c, tot, sel):
        cs, ts = c[sel], tot[sel]; ok = ~np.isnan(cs)
        return float(cs[ok].mean()), float((cs[ok] * ts[ok]).sum() / ts[ok].sum())
    for k, (c, tot) in cov.items():
        sm, wm = cov_stat(c, tot, allq); out["customer_hours_top10"][k] = {"storm_mean": sm, "customer_hour_weighted": wm}
    for k in cov:
        if k == "host":
            continue
        pts = np.subtract(cov_stat(*cov[k], allq), cov_stat(*cov["host"], allq))
        bs = np.array([np.subtract(cov_stat(*cov[k], d_), cov_stat(*cov["host"], d_)) for d_ in draws])
        out["customer_hours_top10"][f"{k}_minus_host"] = {"storm_mean": [float(pts[0]), float(np.quantile(bs[:, 0], .025)), float(np.quantile(bs[:, 0], .975))],
                                                          "customer_hour_weighted": [float(pts[1]), float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975))]}
    for k, sc in pk.items():
        out["warning"][k] = {"weighted": warn(sc, allq, w), "unweighted": warn(sc, allq, one), "pooled_auc_w": wauc(sc[av], sev[av], w[av])}
    for k in pk:
        if k == "host":
            continue
        for lab, ww in (("w", w), ("u", one)):
            pt = warn(pk[k], allq, ww)["within_auc"] - warn(pk["host"], allq, ww)["within_auc"]
            bs = [warn(pk[k], d_, ww)["within_auc"] - warn(pk["host"], d_, ww)["within_auc"] for d_ in draws]
            out["warning"][f"{k}_minus_host_within_auc_{lab}"] = [float(pt), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    # RMSE, family-cluster bootstrap within regime
    keys = sorted(set(zip(reg, fam))); gid = {kk: j for j, kk in enumerate(keys)}; g = np.array([gid[kk] for kk in zip(reg, fam)])
    rb = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in REGIMES:
        js = np.array([gid[kk] for kk in keys if kk[0] == r]); counts[:, js] = rb.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    sse = {k: (m * (np.nan_to_num(P) - y) ** 2).sum(1) for k, P in arms.items()}

    def rel(a, b, sub):
        def gs(v):
            o = np.zeros(len(keys)); np.add.at(o, g[sub], (w * v)[sub]); return o
        qa, qb = counts @ gs(a), counts @ gs(b); ok = qb > 0; d = 1 - np.sqrt(qa[ok] / qb[ok])
        return [float(1 - np.sqrt((w * a)[sub].sum() / (w * b)[sub].sum())), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
    obs_pk = np.where(m > 0, y, 0).max(1)
    for k in arms:
        fp = int(((pk[k] >= .10) & (obs_pk < .10) & av).sum())
        out["rmse"][k] = {"false_peaks": fp}
        if k != "host":
            out["rmse"][k].update({st: rel(sse[k], sse["host"], av & sv) for st, sv in (("S", S), ("all", np.ones(n, bool)), ("nonS", ~S))})
    for lab in labels:
        th = []
        for f in range(1, 6):
            ck = RUNS / lab / f"fold{f:02d}" / "final.pt"
            if ck.exists():
                st = torch.load(ck, weights_only=False)["model_state"]
                th.append(np.r_[st["level.weight"].numpy().ravel(), st["level.bias"].numpy().ravel()])
        if th:
            T = np.array(th); out["theta"][lab] = {c: [float(v) for v in T[:, j]] for j, c in enumerate(HCOLS + ["bias"])}
    (RES / "score_vh.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["warning"].items():
        if isinstance(v, dict):
            print(k, "weighted", {kk: round(vv, 3) for kk, vv in v["weighted"].items()}, "| unweighted", {kk: round(vv, 3) for kk, vv in v["unweighted"].items()}, "| pooled AUC", round(v["pooled_auc_w"], 3))
        else:
            print(k, [round(x, 4) for x in v])
    for k, v in out["rmse"].items():
        print("RMSE", k, {kk: ([round(100 * x, 2) for x in vv] if isinstance(vv, list) else vv) for kk, vv in v.items()})
    for k, v in out["customer_hours_top10"].items():
        print("customer-hours top 10%", k, {kk: (round(vv, 3) if isinstance(vv, float) else [round(x, 3) for x in vv]) for kk, vv in v.items()})
    for lab, th in out["theta"].items():
        print("theta", lab, {c: round(float(np.mean(v)), 3) for c, v in th.items()})


if __name__ == "__main__":
    main(sys.argv[1:] or ["v1_vh_s0", "v1_vhp_s0"])
