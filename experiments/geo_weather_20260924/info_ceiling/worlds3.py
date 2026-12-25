"""What the price of crews needs: the two departures of the paper (work that grows with the storm, crews that the storm calls in) one at a time, a
multi-server queue as rival, and a power law (notes/WHAT_THE_PRICE_NEEDS_SCOPE_20261224_ZH.md).

  python worlds3.py world <first> <last> <cell>     cell 0-2: outside help as drawn, work per fault x (share of customers hit / 2%)^(0, 0.25, 0.5)
                                                    cell 3-5: the same without outside help; stored as line_<seed + 1000 cell>
  python worlds3.py read <first> <last> [name]      errors of AsymODE (counts_worlds.py), of the waiting law, of a power law and of the speed-up rule

Everything else is that of worlds2.py: 120 past and 100 later storms per world, 1.25, 1.5 and 2 times the crews."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import line_worlds as L
from probe import RES

M = np.array([m for m, _ in L.PLANS[1:4]]); CELLS = [(aid, eta) for aid in ("as drawn", "none") for eta in (0.0, .25, .5)]; NAMES = [f"help {a}, work {e:g}" for a, e in CELLS]
ci = lambda v: [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]  # noqa: E731


def world(a, b, cell="0"):
    L.PLANS = L.PLANS[:4]; aid, eta = CELLS[int(cell)]
    for seed in range(int(a), int(b) + 1):
        t = time.time(); w = L.draw(seed) | (dict(aid=0.0) if aid == "none" else {}); f = L.OUT / f"line_{seed + 1000 * int(cell)}.npz"
        if not f.exists(): np.savez_compressed(f, **L.simulate(seed, w, power=eta), **{f"w_{k}": v for k, v in w.items()}); print(seed, NAMES[int(cell)], "%.0f s" % (time.time() - t), flush=True)


def truth(Z): W = np.array([(Z["plans"][:, i] * Z["NP"]).sum() for i in range(4)]); return 100 * (1 - W[1:] / W[0])


def two(Z, form):
    """Savings by a curve of two constants fitted to the past storms: hours out per customer hit = tau + kappa A / m (the waiting law) or c (A / m)^beta."""
    from line_form import FORMS, fit
    NP = Z["NP"]; wt = np.broadcast_to(NP, Z["past"].shape).ravel(); A = Z["size_future"]
    if form == "line": tau, kap = L.line(Z["size"].ravel(), Z["past"].ravel(), wt); V = np.array([(L.predict(tau, kap, A, m) * NP).sum() for m in (1.0, *M)])
    else: s = Z["size"].ravel(); ok = s > 1e-5; v = fit(form, s[ok], Z["past"].ravel()[ok], wt[ok])[0]; V = np.array([(A * FORMS[form](np.maximum(A, 1e-9) / m, v) * NP).sum() for m in (1.0, *M)])
    return 100 * (1 - V[1:] / V[0])


def read(a, b, name=None):
    from counts_worlds import lawcounts
    seeds = range(int(a), int(b) + 1); get = lambda k: json.loads((L.OUT / f"counts_{k}.json").read_text()) if (L.OUT / f"counts_{k}.json").exists() else {}; D = {k: get(k) for k in ("damage_soft", "damage_hard", "counts_soft")}; R = dict(worlds=len(seeds), cells={})  # noqa: E731
    for c, nm in enumerate(NAMES):
        ids = [s + 1000 * c for s in seeds]
        if not all((L.OUT / f"line_{i}.npz").exists() for i in ids): continue
        Z = {i: np.load(L.OUT / f"line_{i}.npz") for i in ids}; T = {i: truth(Z[i]) for i in ids}; A = {"waiting law": {i: two(Z[i], "line") for i in ids}, "power law": {i: two(Z[i], "power") for i in ids}, "waiting law, counts": {i: lawcounts(i) for i in ids}, "speed-up rule": {i: 100 * (1 - 1 / M) for i in ids}}
        for k, t in (("damage_soft", "AsymODE"), ("damage_hard", "multi-server queue"), ("counts_soft", "AsymODE, counts")):
            if all(str(i) in D[k] for i in ids): A[t] = {i: np.array(D[k][str(i)]["saved"]) for i in ids}; assert max(np.abs(np.array(D[k][str(i)]["true"]) - T[i]).max() for i in ids) < 1e-3
        E = {k: np.array([v[i] - T[i] for i in ids]) for k, v in A.items()}; ab = {k: np.abs(e).mean(1) for k, e in E.items()}; own = [k for k in ("AsymODE", "AsymODE, counts") if k in E]
        R["cells"][nm] = dict(true={str(m): ci(np.array([T[i][j] for i in ids])) for j, m in enumerate(M)}, per_world={str(i): dict(true=T[i].tolist(), **{k: v[i].tolist() for k, v in A.items()}) for i in ids}, errors={k: dict(error=ci(ab[k]), signed=ci(e.mean(1)), twice=ci(np.abs(e[:, 2])), signed_twice=ci(e[:, 2]), too_low=int((e.mean(1) < 0).sum())) for k, e in E.items()}, minus={o: {k: ci(ab[o] - ab[k]) for k in E if k != o} for o in own}); q = R["cells"][nm]
        print(nm, "| twice the crews save %.1f" % q["true"]["2.0"][0]); [print("   %-20s error %.2f [%.2f, %.2f]  signed %+.2f [%+.2f, %+.2f]  too low in %d | twice %.2f" % (k, *v["error"], *v["signed"], v["too_low"], v["twice"][0])) for k, v in q["errors"].items()]; [print("   ", o, "minus", {k: [round(x, 2) for x in v] for k, v in q["minus"][o].items()}) for o in own]
    f = lambda c: np.array([np.mean(np.array(w["AsymODE"]) - w["true"]) for w in R["cells"][NAMES[c]]["per_world"].values()]) if NAMES[c] in R["cells"] and "AsymODE" in R["cells"][NAMES[c]]["errors"] else None; S = {t: ci(f(i) - f(j)) for t, i, j in (("work 0.25 minus 0, no help", 4, 3), ("work 0.5 minus 0.25, no help", 5, 4), ("help as drawn minus none, work 0", 0, 3)) if f(i) is not None and f(j) is not None}; R["signed change"] = S  # noqa: E731
    R["load read lower from counts only"] = {nm: int(sum(sum(D["counts_soft"][i]["k"]) < sum(D["damage_soft"][i]["k"]) for i in w["per_world"])) for nm, w in R["cells"].items() if {"AsymODE", "AsymODE, counts"} <= set(w["errors"])}      # worlds in which the constants of the load, own plus pool, are smaller when only the counts are known
    print("change of the signed error", {k: [round(x, 2) for x in v] for k, v in S.items()})
    if name: (RES / f"{name}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"world": world, "read": read}[sys.argv[1]](*sys.argv[2:])
