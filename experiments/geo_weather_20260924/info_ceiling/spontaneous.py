"""Why the population asymmetry shows no gain in forecasts issued during a storm (descriptive, reads no error; notes/ONE_EQUATION_SCOPE_20261224_ZH.md, last section).

  new damage   what a model's own forecast adds within 48 hours, over what is out at the origin: equation (2) and its control without the population asymmetry
  spontaneous  that control has the damage flow 10 u (p + e)(1 - p); the part e / (p + e) needs no outage before it

  python spontaneous.py dev | loaded      -> results/v1/info_ceiling/spontaneous.json (one entry per set; held-out rows, or the mean of the five folds' models)
Weights as in the readings: design weights for the development storms, every case once under a high load."""
import json
import sys

import numpy as np

import equation_table as Q
from evidence import ORIGINS, RES
from probe import folds


def main(s):
    import loaded_storms as LS
    import new_storms as N
    import torch
    from asymode import gcrk_train as G
    from torch.nn import functional as Fn
    torch.set_num_threads(2); name = Q.SETS[s]; z = np.load(N.OUT / f"features_{name}.npz"); F0 = {k: z[k] for k in z.files}; n = len(F0["y0"]); w0 = F0["w"].astype(float) if s != "loaded" else np.ones(n); pick = LS.rows_of(name)[3].reshape(4, n) if s == "loaded" else None; out = {}
    for m in ("AsymODE", "no populations"):
        label, arm, off = Q.OWN[m]; A = {g: np.zeros(6) for g in ("scored cases", "all county-events")}; eps = []
        for j, d in enumerate(ORIGINS):
            Fe = Q.inputs(F0, name, d, off); y0 = Fe["y0"].astype(float); ok = pick[j] if s == "loaded" else (y0 >= .01) & (Fe["m"][:, :48].sum(1) > 0)
            for k, dev, held in folds():
                ix = np.asarray(held) if s == "dev" else np.arange(n); e = Q.engine(Fe, k, label, arm); x = G.export(e, Fe, ix); p = np.concatenate([y0[ix][:, None], x["P"][:, :47].astype(float)], 1); u = x["u"][:, :48].astype(float); own = np.zeros_like(p)
                if m == "AsymODE": flow = u * (1 - p)
                else: ep = float(Fn.softplus(e.model.seed_raw).detach()); eps.append(ep); flow = 10 * u * (p + ep) * (1 - p); own = ep / (p + ep)
                for g, q in (("scored cases", ok[ix]), ("all county-events", np.ones(len(ix), bool))): w = w0[ix][q][:, None]; A[g] += [(w * flow[q]).sum(), (w[:, 0] * y0[ix][q]).sum(), (w * own[q] * flow[q]).sum(), (w * (own[q] > .5)).sum(), 48 * w.sum(), q.sum()]
        out[m] = {g: dict(new_damage_over_start=float(a[0] / a[1]), rows=int(a[5]), **({} if m == "AsymODE" else dict(spontaneous_share_of_damage=float(a[2] / a[0]), hours_mostly_spontaneous=float(a[3] / a[4])))) for g, a in A.items()}
        if eps: out[m]["rate"] = [min(eps), max(eps)]
        print(s, m, out[m], flush=True)
    f = RES / "spontaneous.json"; D = json.loads(f.read_text()) if f.exists() and "scored cases" not in json.loads(f.read_text()).get("dev", {}) else {}; D[s] = out; f.write_text(json.dumps(D, indent=1) + "\n")


if __name__ == "__main__": main(sys.argv[1])
