"""The exchange of crews for storm size, seen in the simulated worlds (descriptive; drawn in Figure 1).

  python collapse.py [first] [last]      -> results/v1/info_ceiling/collapse.json

For each world and each crew level m = 1, 1.25, 1.5, 2: hours out per customer hit in the 100 later storms and four crew pools, as means over classes of
the storm's size (share of customers hit). Theorem 2 says that the curves of all m fall on one if they are drawn against size / m. Spread: mean absolute
difference, in % of the hours with today's crews, between the hours with twice the crews and the curve of today's crews, read at size / 2 and at the size
itself; weights: customers hit. The world drawn is the one whose pricing error by AsymODE (fresh_worlds.json) ranks eleventh of twenty."""
from __future__ import annotations

import json
import sys

import numpy as np

import line_worlds as L
from probe import RES

M, Q = [m for m, _ in L.PLANS[:4]], [.2, .4, .6, .75, .87, .95, 1]


def curves(Z):
    A, NP = Z["size_future"], Z["NP"]; w = np.broadcast_to(NP, A.shape); e = np.r_[0, np.quantile(A, Q)]; c = np.clip(np.digitize(A, e[1:-1], right=True), 0, len(Q) - 1); s = lambda v: np.bincount(c.ravel(), v.ravel(), len(Q)); hit = s(w * A)  # noqa: E731
    return dict(size=(s(w * A * A) / hit).tolist(), hit=(hit / hit.sum()).tolist(), hours={str(m): (s(w * Z["plans"][:, i]) / hit).tolist() for i, m in enumerate(M)})


def main(a="21", b="40"):
    D = json.loads((RES / "fresh_worlds.json").read_text())["per_world"]; err = {k: float(np.abs(np.array(v["asymode"]) - v["true"]).mean()) for k, v in D.items()}; R = {}
    for s in range(int(a), int(b) + 1):
        Z = np.load(L.OUT / f"line_{s}.npz"); r = curves(Z); wt = np.broadcast_to(Z["NP"], Z["past"].shape); r["tau"], r["kappa"] = L.line(Z["size"].ravel(), Z["past"].ravel(), wt.ravel()); x, h, y, w = (np.array(v) for v in (r["size"], r["hours"]["1.0"], r["hours"]["2.0"], r["hit"])); at = lambda q: np.interp(q, x, h)  # noqa: E731
        r["twice the crews, off the curve of today's crews in %"] = {k: float(100 * (w * np.abs(y / at(q) - 1))[x / 2 >= x[0]].sum() / w[x / 2 >= x[0]].sum()) for k, q in (("at size / 2", x / 2), ("at equal size", x))}; R[str(s)] = r
    o = sorted(R, key=lambda k: err[k]); out = dict(drawn=o[10], worlds=R, mean_spread={k: float(np.mean([r["twice the crews, off the curve of today's crews in %"][k] for r in R.values()])) for k in ("at size / 2", "at equal size")}); print("drawn", out["drawn"], "error", round(err[out["drawn"]], 1), "spread", out["mean_spread"], {k: [round(v, 1) for v in r["twice the crews, off the curve of today's crews in %"].values()] for k, r in R.items()})
    (RES / "collapse.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
