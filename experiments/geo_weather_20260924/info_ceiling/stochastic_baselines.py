"""B0b: county CRPS (= absolute error) of deterministic references vs the host (notes/STOCHASTIC_ASYMODE_SCOPE_20261209_ZH.md)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import FEAT, RES, load_static
from score_dose import collect


def main() -> None:
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, sysv, peak = s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(y); y0 = z["y0"].astype(float)
    P, _, _, _, _ = collect("v1_host_s0", n)
    err = {"host": (m * np.abs(P - y)).sum(1), "zero": (m * y).sum(1), "persist": (m * np.abs(y0[:, None] - y)).sum(1)}
    cat = np.where(peak >= .10, "severe", np.where(peak >= .02, "moderate", "quiet"))
    rng = np.random.default_rng(20261213); systems = np.unique(sysv)
    by_reg = {}
    for q in systems:
        by_reg.setdefault(reg[sysv == q][0], []).append(q)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    out = {}
    for c_ in ("all", "quiet", "moderate", "severe"):
        f = np.ones(n, bool) if c_ == "all" else cat == c_
        g = pd.DataFrame({k: np.where(f, w * v, 0.0) for k, v in err.items()} | {"system": sysv}).groupby("system").sum()
        for k in ("zero", "persist"):
            pt = float(g[k].sum() / g["host"].sum() - 1); bs = [float(g[k].reindex(d).sum() / g["host"].reindex(d).sum() - 1) for d in draws]
            out[f"{k}_vs_host_{c_}"] = [pt, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    b = {nm: json.loads((RES / f"stochastic_asymode_{nm}.json").read_text()) for nm in ("b0", "b0r")}
    for nm, d in b.items():
        tot = d["county_crps_vs_host"][0]; out[f"{nm}_vs_zero_all"] = (1 + tot) / (1 + out["zero_vs_host_all"][0]) - 1
        for c_, v in d["county_crps_by_category_vs_host"].items():
            out[f"{nm}_vs_zero_{c_}"] = (1 + v) / (1 + out[f"zero_vs_host_{c_}"][0]) - 1
    (RES / "stochastic_asymode_b0b.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]" if isinstance(v, list) else f"{100 * v:+.1f}%")


if __name__ == "__main__":
    main()
