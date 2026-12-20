"""PH5 supplement: conformal factors of C3, DEC, CONF1 and C3P under the three calibration rules
(pooled over regions, storm-weighted pooled CDF, one random region per storm), alpha = 0.10,
on all 2-degree regions of the test period and of the training period (out-of-fold), each seed.
Reads the extended dump written by scc_ext.py; writes results/v1/info_ceiling/scc_ext_ph5_factors.json."""
import sys
_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import json
import numpy as np
import scc_ext_eval as E

out = {}
for sp in ("J4", "J11"):
    Z = np.load(E.PARTS / f"PHX_{sp}.npz"); meta = json.loads((E.PARTS / f"PHX_{sp}_meta.json").read_text())
    for per in ("test", "train"):
        Pt = E.P(Z, per, meta["seeds_done"]); d = Pt.k["cell2"]
        for m in ("C3", "DEC", "CONF1", "C3P"):
            res = {r: [] for r in ("pooled", "storm_weighted", "one_per_storm")}
            for sd in meta["seeds_done"]:
                s = E.score(d, m, sd, 0.10)
                for r in res:
                    res[r].append(E.factors(s, d["n"], d["storm"], m, 0.10, rule=r, rng=np.random.default_rng([E.SEED, 131, sd, 0])))
            out[f"{sp}|{per}|{m}"] = {r: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for r, v in res.items()}
            print(sp, per, m, " ".join(f"{r} {np.mean(v):.3f}" for r, v in res.items()))
p = E.RES / "scc_ext_ph5_factors.json"; p.write_text(json.dumps(out, indent=1)); print("->", p.name)
