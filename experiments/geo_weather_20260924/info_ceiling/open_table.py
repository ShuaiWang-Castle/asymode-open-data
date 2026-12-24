"""AsymODE (m in its own ceiling, open_worlds.py) against every other way to price crews in worlds 1 to 20 (report only: the registered readings
are the error of AsymODE itself, and its difference from the usual assumption and from the waiting law).

  python open_table.py    -> results/v1/info_ceiling/open_table.json: for every rival its error, and AsymODE's error minus it, with
                             95% intervals over the 20 worlds (the resampling of the registered reading)"""
import json

import numpy as np

from line_worlds import rival_errors
from probe import RES

J = lambda f: json.loads((RES / f"{f}.json").read_text())  # noqa: E731
ci = lambda v: [round(float(v.mean()), 2), *[round(float(q), 2) for q in np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975])]]  # noqa: E731
err = lambda p, t: np.abs(np.array(p[:3]) - np.array(t[:3])).mean()  # noqa: E731


def main():
    W, O, F, K = J("line_worlds"), J("open_worlds")["abs_open_clock"], J("line_fluid"), J("line_skill")["by_world"]; seeds = [str(s) for s in range(1, 21)]
    ours, small = (np.array([err(O["per_world"][s][k], O["per_world"][s]["true"]) for s in seeds]) for k in ("inside", "smaller")); assert ci(ours) == [round(x, 2) for x in O["inside"]] or abs(ours.mean() - O["inside"][0]) < 1e-6
    nm, E, _ = rival_errors(seeds, W["worlds"]); D = {k: E[:, j] for j, k in enumerate(nm)}
    D["waiting law"] = np.array([err(W["worlds"][s]["forecast"]["line"], W["worlds"][s]["forecast"]["true"]) for s in seeds]); D["waiting law, net counts"] = np.array([err(W["worlds"][s]["counts"]["line"], W["worlds"][s]["counts"]["true"]) for s in seeds])
    D["fixed repairs per hour"] = np.array([err(F["per_world"][s]["fluid"], F["per_world"][s]["true"]) for s in seeds]); D["AsymODE, smaller storm"] = small
    for k in ("gru", "graph gru"): D[k] = np.array(K[k])[:, 1]
    out = {k: dict(error=ci(v), asymode_minus=ci(ours - v)) for k, v in sorted(D.items(), key=lambda q: q[1].mean())}; out = dict(asymode=ci(ours), worlds=len(seeds), rivals=out)
    for k, v in out["rivals"].items(): print("%-32s %5.1f [%.1f, %.1f]   AsymODE minus it %+5.1f [%+.1f, %+.1f]" % (k, *v["error"], *v["asymode_minus"]))
    (RES / "open_table.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": main()
