"""PPC (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md): do the models' predicted trajectories carry the within-episode
coupling of restoration pace to the regional backlog that CF/CF-R found in the data? Same steps and fixed effects as CF,
steps restricted to hours the +48 h models predict; each source's own log stock as outcome and control.
    python congestion_ppc.py [label=name ...]  -> results/v1/info_ceiling/congestion_ppc.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from congestion_fe import EPS, STEP, build, demean, wls_cr1
from probe import RES, load_static
from score_dose import collect

SHIFT = 48
SOURCES = {"hostF": "v1r48_hostf_s0", "RKF": "v1r48_rkf_s0", "Zhu": "v1r48_zhu_s0"}


def main() -> None:
    src = dict(SOURCES)
    for a in sys.argv[1:]:
        k, v = a.split("="); src[k] = v
    d = build(); s = load_static()
    y, ui, tt, ctrl, x3, cl = d["y"], d["ui"], d["tt"], d["ctrl"], d["x3"], d["cl"]
    assert np.array_equal(y, s["y"].astype(float))
    keep = (tt >= SHIFT) & (tt + STEP <= 143)
    n = len(y)
    P = {k: collect(v, n)[0] for k, v in src.items()}
    for k, v in P.items():
        assert not np.isnan(v[ui[keep], tt[keep] - SHIFT]).any() and not np.isnan(v[ui[keep], tt[keep] + STEP - SHIFT]).any(), k
    ui_k, tt_k = ui[keep], tt[keep]
    _, unit_id = np.unique(ui_k, return_inverse=True)
    sysv = d["sysv"]
    _, sb_id = np.unique(np.char.add(np.char.add(sysv[ui_k], "|"), (tt_k // 6).astype(str)), return_inverse=True)
    clk = cl[keep]; wt = np.ones(keep.sum()); x = x3[keep, 1:2]; other = ctrl[keep, 1:]       # since-peak bins + weather
    stock = {"observed": (y[ui_k, tt_k], y[ui_k, tt_k + STEP])}
    for k, v in P.items():
        stock[k] = (v[ui_k, tt_k - SHIFT], v[ui_k, tt_k + STEP - SHIFT])
    out = {"steps": int(keep.sum()), "units": int(len(np.unique(ui_k))), "storms": int(len(np.unique(clk))), "sources": src, "coef": {}}
    for name, (s0, s1) in stock.items():
        dy = np.log(s1 + EPS) - np.log(s0 + EPS); ls = np.log(s0 + EPS)
        out["coef"][name] = {}
        for fe in ("A", "B"):
            groups = [unit_id] if fe == "A" else [unit_id, sb_id]
            Z = demean(np.c_[dy, x, ls, other], groups, wt)
            b, se, q = wls_cr1(Z[:, 0], Z[:, 1:], wt, clk)
            out["coef"][name][fe] = [float(b[0]), float(b[0] - q * se[0]), float(b[0] + q * se[0])]
    ob = out["coef"]["observed"]["B"]
    out["reproduces_B"] = {k: bool(ob[1] <= v["B"][0] <= ob[2] and v["B"][1] > 0) for k, v in out["coef"].items() if k != "observed"}
    print(f"steps {out['steps']}, units {out['units']}, storms {out['storms']}")
    for k, v in out["coef"].items():
        print(f"   {k:9s} A {v['A'][0]:+.4f} [{v['A'][1]:+.4f}, {v['A'][2]:+.4f}] | B {v['B'][0]:+.4f} [{v['B'][1]:+.4f}, {v['B'][2]:+.4f}]")
    print("reproduces (B):", out["reproduces_B"])
    tag = "_".join(sorted(k for k in src if k not in SOURCES))
    (RES / f"congestion_ppc{'_' + tag if tag else ''}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
