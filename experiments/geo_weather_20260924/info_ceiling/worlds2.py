"""Fresh worlds for the price of crews, and worlds where repairs get harder in larger storms (notes/FRESH_WORLDS_SCOPE_20261224_ZH.md).

  python worlds2.py world <first> <last> <eta>    worlds of line_worlds.draw with the crew plans only; work per fault x (share of customers hit / 2%)^eta;
                                                  stored as line_<seed> (eta = 0) or line_<1000 + seed> (eta > 0)
  python worlds2.py read <first> <last> <eta> [name]   errors of AsymODE (open_worlds.py, abs open clock), of the waiting law and of the rule that every
                                                  repair gets m times faster -> results/v1/info_ceiling/<name>.json

"corrected" (tried on worlds 111-115 and dropped): if nothing but the work grew with the storm, W(A, m) = m^(1 + eta) W(A / m, 1), and the corrected
saving would be 1 - m^eta (1 - saving). In these worlds outside help grows with the storm as well and works the other way."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import line_worlds as L
from probe import RES

M = np.array([m for m, _ in L.PLANS[1:4]])


def name(seed, eta): return L.OUT / f"line_{seed + (1000 if eta else 0)}.npz"


def world(a, b, eta="0"):
    L.PLANS = L.PLANS[:4]
    for seed in range(int(a), int(b) + 1):
        t = time.time(); w = L.draw(seed)
        if not name(seed, float(eta)).exists(): np.savez_compressed(name(seed, float(eta)), **L.simulate(seed, w, power=float(eta)), **{f"w_{k}": v for k, v in w.items()}); print(seed, eta, w["order"], "%.0f s" % (time.time() - t), flush=True)


def law(Z):
    """saving of the season's customer-hours by 1.25, 1.5 and 2 times the crews: truth and waiting law, as line_worlds.evaluate"""
    NP = Z["NP"]; wt = np.broadcast_to(NP, Z["past"].shape); tau, kap = L.line(Z["size"].ravel(), Z["past"].ravel(), wt.ravel()); tot = lambda v: (v * NP).sum()  # noqa: E731
    W, V = np.array([tot(Z["plans"][:, i]) for i in range(4)]), np.array([tot(L.predict(tau, kap, Z["size_future"], m)) for m in (1.0, *M)]); return 100 * (1 - W[1:] / W[0]), 100 * (1 - V[1:] / V[0])


def read(a, b, eta="0", out=None):
    eta = float(eta); seeds = range(int(a), int(b) + 1); D = json.loads((L.OUT / "open_abs_open_clock.json").read_text()); ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]; S = {}; fix = lambda s: 100 * (1 - M ** eta * (1 - s / 100))  # noqa: E731
    for s in seeds: t, v = law(np.load(name(s, eta))); o = D[str(s + (1000 if eta else 0))]; assert np.abs(t - o["true"]).max() < 1e-3; S[s] = dict(true=t, asymode=np.array(o["inside"]), smaller=np.array(o["smaller"]), law=v, faster=100 * (1 - 1 / M))
    R = dict(worlds=len(S), eta=eta, true={str(m): ci(np.array([v["true"][j] for v in S.values()])) for j, m in enumerate(M)}, per_world={str(k): {q: x.tolist() for q, x in v.items()} for k, v in S.items()})
    for q in ("asymode", "smaller", "law", "faster"):
        for tag, f in (("", lambda x: x), (" corrected", fix)) if eta and q != "faster" else (("", lambda x: x),): e = np.array([np.abs(f(v[q]) - v["true"]).mean() for v in S.values()]); g = np.array([(f(v[q]) - v["true"]).mean() for v in S.values()]); R[q + tag] = dict(error=ci(e), signed=ci(g))
    own = np.array([np.abs(v["asymode"] - v["true"]).mean() for v in S.values()]); R["asymode minus"] = {q: ci(own - np.array([np.abs(v[q] - v["true"]).mean() for v in S.values()])) for q in ("law", "faster")}
    print("worlds", R["worlds"], "eta", eta, "| twice the crews save %.1f [%.1f, %.1f]" % tuple(R["true"]["2.0"])); [print("  %-20s error %.2f [%.2f, %.2f]  signed %+.2f [%+.2f, %+.2f]" % (k, *v["error"], *v["signed"])) for k, v in R.items() if isinstance(v, dict) and "error" in v]; print("  AsymODE minus", {k: [round(x, 2) for x in v] for k, v in R["asymode minus"].items()})
    if out: (RES / f"{out}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"world": world, "read": read}[sys.argv[1]](*sys.argv[2:])
