"""The seven outside forecasters in the fresh worlds, asked for a storm of 1/m the size (descriptive; notes/FRESH_WORLDS_SCOPE_20261224_ZH.md, addition).

  first, with the code and settings of worlds 1-20:   line_worlds.py rivals <a> <b> | line_worlds.py direct <a> <b> | line_skill.py nets <a> <b>
  python fresh_outside.py        -> results/v1/info_ceiling/fresh_outside.json   (worlds 21-40 as drawn, 1021-1040 with harder work in larger storms)"""
import json

import numpy as np

import line_worlds as L
from open_table import ci, err
from probe import RES

NAMES = dict(contagion="contagion", graph_gru="graph gru", boost="boost", loglinear="loglinear", gru="gru", own="own-w", none="none-w")


def main():
    out = {}
    for kind, f, add in (("as drawn", "fresh_worlds", 0), ("harder work", "fresh_worlds_harder", 1000)):
        P = json.loads((RES / f"{f}.json").read_text())["per_world"]; S = [s for s in P if all((L.OUT / f"{q}_{int(s) + add}.npz").exists() for q in ("line_rivals", "line_direct", "skill_nets"))]; print(kind, "worlds complete:", len(S))
        if len(S) < len(P): continue
        ours = np.array([err(P[s]["asymode"], P[s]["true"]) for s in S]); E = {k: [] for k in NAMES}; G = {k: [] for k in NAMES}      # absolute and signed errors, per world
        for s in S:
            D = {**np.load(L.OUT / f"line_rivals_{int(s) + add}.npz"), **np.load(L.OUT / f"line_direct_{int(s) + add}.npz")}; N = np.load(L.OUT / f"skill_nets_{int(s) + add}.npz")
            for k, q in NAMES.items():
                if q in N.files: t = N[q].sum((1, 2)); v = 100 * (1 - np.array(L.MS) * t[1:] / t[0])
                else: h = D[f"{q}|future"][0]; v = 100 * (1 - h[1:4] / h[0])
                E[k].append(err(v, P[s]["true"])); G[k].append(float((np.array(v)[:3] - np.array(P[s]["true"])[:3]).mean()))
        out[kind] = dict(worlds=len(S), asymode=ci(ours), forecasters={k: dict(error=ci(np.array(v)), asymode_minus=ci(ours - np.array(v)), signed=ci(np.array(G[k])), per_world=[round(float(x), 2) for x in v]) for k, v in E.items()})
        for k, v in out[kind]["forecasters"].items(): print("  %-10s %5.1f [%.1f, %.1f]   AsymODE minus it %+5.1f [%+.1f, %+.1f]" % (k, *v["error"], *v["asymode_minus"]))
    (RES / "fresh_outside.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": main()
