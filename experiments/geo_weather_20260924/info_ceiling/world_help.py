"""How strongly do crews grow with the storm in the simulated worlds? A description of their set-up; no method is run and no error is read.

    python world_help.py      -> results/v1/info_ceiling/world_help.json

Outside help multiplies a pool's crews by min(1 + aid x customers hit in the pool in %, 4), twelve hours after the damage (jobsim.repair). For every world the
growth of this factor for a storm 1% larger, over its pools and storms, is averaged with the customers hit as weights (that of a pool at the limit is zero).
Worlds 201-220 are drawn from the same distribution; their storms are not stored.
In Brazil crews at work grow by 0.49 to 0.61% for 1% more faults (br_departures.py)."""
import json

import numpy as np

from jobsim import AID_MAX
from probe import RES, ROOT

IN = ROOT / "runs" / "geo_weather_20260924" / "whatif"


def main():
    out = {}
    for name, seeds in (("worlds 21-40", range(21, 41)), ("worlds 41-60", range(41, 61))):
        e, a = {}, {}
        for s in seeds:
            z = np.load(IN / f"line_{s}.npz"); A = 100 * np.concatenate([z["size"], z["size_future"]]).ravel(); w = A * np.tile(z["NP"], len(z["size"]) + len(z["size_future"])); aid = float(z["w_aid"]); g = 1 + aid * A; e[s] = float(np.average(np.where(g < AID_MAX, aid * A / g, 0.0), weights=w)); a[s] = aid
        v = np.array(list(e.values())); out[name] = dict(mean=float(v.mean()), smallest=float(v.min()), largest=float(v.max()), by_world=e, help_per_percent=a); print(name, "crews grow by %.2f%% for a storm 1%% larger, %.2f to %.2f over the worlds" % (v.mean(), v.min(), v.max()))
    (RES / "world_help.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__": main()
