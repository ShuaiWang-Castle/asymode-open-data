"""Exploratory, training storms only (both out-of-time splits: 2018-22 and 2018-25; peak and +12 h origins). TX9 put the moment
estimate of a storm-wide floor in NSC's distance kernel at 0.04 for the 48 h sums and 0 for the workload sums. The delayed
mutual-aid reading of the shared-crew model (crews pooled across the whole footprint arrive after a delay, adding a storm-wide
random walk to the clock from then on) predicts a floor that rises with lead. Here: NSC refitted on all training storms as in J13,
then the moment floor for each lead's sums (6, 12, 24, 48 h), for the workload sums, and the excess kurtosis of the standardized
regional sums under that floor. Storm-cluster bootstrap of the 48 h floor is not attempted (descriptive only)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from joint_decision import WTS
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import SEED
from joint_struct import PAIR_CAP
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agg_lib as al  # noqa: E402
torch.set_num_threads(2)
EV = {"6h": [1, 0, 0, 0], "12h": [0, 1, 0, 0], "24h": [0, 0, 1, 0], "48h": [0, 0, 0, 1], "work": list(WTS[1:])}
for split in ("J4", "J11"):
    for o in (0, 12):
        R, b = rows_b(split, o, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
        Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
        rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        fits, _ = jn.stored(split, o); cf = json.loads((jn.PARTS / f"J13_{split}_o{o}.json").read_text())["selection"]["NSC"]["configs"]
        i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
        nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd.astype(np.float32), cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
        P, info = al.floor_moments(nsc, X, R, rw, zl, EV)
        print(f"{split} origin {o}: ell {nsc.globals_()['ell']:.0f} km | {json.dumps(info)} | " + " | ".join(
            f"{k} phi {v['phi']:.3f} (obs-impl {v['obs_minus_implied_at_0']:+.4f}, exkurt {v['excess_kurtosis']:.2f}, P>3 {v['p_abs_gt3']:.4f})" for k, v in P.items()), flush=True)
