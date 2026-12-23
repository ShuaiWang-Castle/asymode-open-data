"""The 20 random worlds of line_worlds.py, cut in other ways (exploratory, after the registered reading; asked for in review). Reads line_worlds.json only.

rule      by order of service: the line against "every repair m times faster"
depth     by how much twice the crews really save (at least 40% or less)
m         by crew multiplier
budget    two rules without records: crews if they save more than lines when everybody waits (less than 29% of the damage avoided for the same money), else lines;
          and, chosen in hindsight for each budget over all 20 worlds, the best of all lines, half and half, all crews
counts    net counts only

usage: python line_cases.py
"""
import json

import numpy as np

from probe import RES

if __name__ == "__main__":
    W = {k: v for k, v in json.loads((RES / "line_worlds.json").read_text())["worlds"].items() if k.isdigit()}; T, Ln, C, CT = (np.array([r[a][b][:3] for r in W.values()]) for a, b in (("forecast", "true"), ("forecast", "line"), ("counts", "line"), ("counts", "true"))); F = 100 * (1 - 1 / np.array([1.25, 1.5, 2.0])); o = np.array([r["world"]["order"] for r in W.values()]); el, ef = np.abs(Ln - T), np.abs(F - T); I = np.random.default_rng(1).integers(0, 20, (4000, 20))
    ci = lambda v, k=None: (lambda x: [float(x.mean()), *np.quantile(x[np.random.default_rng(1).integers(0, len(x), (4000, len(x)))].mean(1), [.025, .975]).tolist()])(v if k is None else v[k]); cut = lambda k: dict(worlds=int(k.sum()), line=ci(el.mean(1), k), faster=ci(ef.mean(1), k), line_minus_faster=ci(el.mean(1) - ef.mean(1), k))  # noqa: E731
    R = dict(line_better_in_worlds=int((el.mean(1) < ef.mean(1)).sum()), rule={"largest first": cut(o == "largest first"), "other": cut(o != "largest first"), "oldest first or random": cut(np.isin(o, ["oldest first", "random"]))}, depth={"twice the crews save at least 40%": cut(T[:, 2] >= 40), "less than 40%": cut(T[:, 2] < 40)}, m={str(m): dict(line=ci(el[:, i]), faster=ci(ef[:, i])) for i, m in enumerate((1.25, 1.5, 2.0))}, largest_error=dict(line=float(el.mean(1).max()), line_at_twice=float(el[:, 2].max()), faster=float(ef.mean(1).max()), faster_at_twice=float(ef[:, 2].max())), counts=dict(line=ci(np.abs(C - CT).mean(1)), signed=ci((C - CT).mean(1)), faster=ci(np.abs(F - CT).mean(1)), line_minus_faster=ci(np.abs(C - CT).mean(1) - np.abs(F - CT).mean(1))))
    B = {k: np.array([r["budget"][k]["missed"] for r in W.values()]) for k in next(iter(W.values()))["budget"]}; A = np.stack([B["all lines"], B["half and half"], B["all crews"]]); best = A.mean(1).argmin(0); hs, free = A[best, :, np.arange(4)].T, A[[2, 2, 0, 0], :, np.arange(4)].T; R["budget"] = dict(line=ci(B["line"].mean(1)), hindsight=dict(choice=[("lines", "half", "crews")[q] for q in best], missed=ci(hs.mean(1)), line_minus=ci(B["line"].mean(1) - hs.mean(1))), without_records=dict(missed=ci(free.mean(1)), line_minus=ci(B["line"].mean(1) - free.mean(1))), by_H={k: v.mean(0).tolist() for k, v in B.items()}, all_lines_at_30_percent_worst=float(B["all lines"][:, 2].max()))
    (RES / "line_cases.json").write_text(json.dumps(R, indent=1) + "\n"); print(json.dumps(R, indent=None))
