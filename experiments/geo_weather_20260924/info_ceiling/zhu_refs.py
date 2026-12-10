"""Zhu baseline scope (notes/ZHU_BASELINE_SCOPE_20261209_ZH.md): position of the host and the Zhu model relative to the all-zero and
persistence forecasts, in the dose-scorer's metric (144 h design-weighted RMSE on S, all, non-S; family-cluster bootstrap within regime).
Positive = the first forecast has the lower RMSE. -> results/v1/info_ceiling/zhu_refs.json"""
from __future__ import annotations

import json

import numpy as np

from probe import BOOT_SEED, B, FEAT, REGIMES, RES, load_static
from score_dose import collect


def main() -> None:
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, fam, peak = s["regime"].astype(str), s["family"].astype(str), s["peak"].astype(float)
    n = len(y); S = peak >= .10; y0 = z["y0"].astype(float)
    F = {"host": collect("v1_host_s0", n)[0], "Zhu": collect("v1_zhu_s0", n)[0], "zero": np.zeros((n, 144)), "persist": np.repeat(y0[:, None], 144, 1)}
    keys = sorted(set(zip(reg, fam))); gid = {kk: j for j, kk in enumerate(keys)}; g = np.array([gid[kk] for kk in zip(reg, fam)])
    rng = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in REGIMES:
        js = np.array([gid[kk] for kk in keys if kk[0] == r]); counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    cnt = m.sum(1)
    sse = {k: (m * np.where(m > 0, np.nan_to_num(P) - y, 0) ** 2).sum(1) for k, P in F.items()}

    def rel(a, b, sub):
        def gs(v):
            o = np.zeros(len(keys)); np.add.at(o, g[sub], (w * v)[sub]); return o
        qa, qb = counts @ gs(sse[a]), counts @ gs(sse[b]); ok = qb > 0
        pt = 1 - np.sqrt((w * sse[a])[sub].sum() / (w * sse[b])[sub].sum())
        d = 1 - np.sqrt(qa[ok] / qb[ok])
        return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]

    out = {}
    for a, b in (("host", "zero"), ("host", "persist"), ("Zhu", "zero"), ("Zhu", "persist"), ("Zhu", "host")):
        for nm, sub in (("S", S), ("all", np.ones(n, bool)), ("nonS", ~S)):
            out[f"{a} vs {b} {nm}"] = rel(a, b, sub)
    (RES / "zhu_refs.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k}: {100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]")


if __name__ == "__main__":
    main()
