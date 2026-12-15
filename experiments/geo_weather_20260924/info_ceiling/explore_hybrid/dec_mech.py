"""Descriptive, post hoc (TX22; after J27's registered readings). Why dependence raises decision regret under the residual-pool margin
and lowers it under the analog margin: for J27's scenarios (seed 0, primary setting p = 10, t = 5, both splits) the first-stage plan
x of each region against the observed workload W, as the storm's provision ratio sum(x) / sum(W), and the regret split into the
cost of capacity that was not needed (C * sum(x - W)+) and the cost of shortfall (the rest). Arms IND, STR, NSC, ATC under POOL and AN.
  python explore_hybrid/dec_mech.py J4|J11
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np
import joint_an as jan
import joint_an_decision as jx
import joint_atc_diag as jd
import joint_holdout as jh
import joint_nfc as jn
from joint_decision import C_STAGE, PRIMARY, TPTS, WTS, realized, solve
from joint_endog_nfc import rows_b
from joint_field import regions
from joint_gap import MDRAW, SEED

split = _ARGS[0]; sd = 0; p, t = PRIMARY
R, b = rows_b(split, 0, False); elig, st, pools, zs_, zl = jh.strata_h(R); fits, _ = jn.stored(split, 0)
params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = jan.analog_sets(R); stock = R["stock"]; J = [R["lags"].index(x) for x in TPTS]
E0, te, pos = jh.generate(R, st, pools, params, sd); storms_te = np.unique(R["g"][te])
rk = dict(np.load(jn.PARTS / f"J26_{split}_s{sd}_ranks.npz")); assert np.array_equal(rk.pop("te"), te); rk["STR"] = jx.str_ranks(R, params, sd, storms_te, te, pos)
EM = {"POOL": E0["IND"], "AN": jan.an_draws(R, A, P4, Y4, te, pos, sd, storms_te)}; del E0
obs = R["Y"][:, J] * stock[:, None]; v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]
members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + 7))
y = WTS[0] * stv + (obs[v] * np.array(WTS[1:])).sum(1); TY = np.array([y[mm].sum() for mm in members])
storms = sorted(set(r_storm.tolist())); reg = {s: np.flatnonzero(r_storm == s) for s in storms}
TS = {}
for mg in ("POOL", "AN"):
    srt = np.sort(EM[mg][pv], axis=1)
    for a in ("IND", "STR", "NSC", "ATC"):
        Ea = EM[mg][pv] if a == "IND" else np.take_along_axis(srt, rk[a][pv].astype(np.int64), axis=1)
        acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
        for k, (w, j) in enumerate(zip(WTS[1:], J)):
            acc = acc + w * np.clip(R["pred"][v, j][:, None] + Ea[:, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
        TS[f"{mg}-{a}"] = np.array([acc[mm].sum(0) for mm in members])
res = {}
for arm, T in TS.items():
    prov, over, short, reg_ = [], [], [], []
    for s in storms:
        ri = reg[s]; Wo = TY[ri]; x = solve(T[ri], p, t); oracle = C_STAGE * Wo.sum(); cost = realized(x, Wo, p, t)
        o = C_STAGE * np.clip(x - Wo, 0, None).sum(); prov.append(x.sum() / Wo.sum()); over.append(o / oracle); short.append((cost - oracle - o) / oracle)
        reg_.append((cost - oracle) / oracle)
    med = np.median(T, 1); q90 = np.quantile(T, 0.9, axis=1)
    res[arm] = dict(provision_ratio_median=float(np.median(prov)), provision_ratio_mean=float(np.mean(prov)), regret=float(np.mean(reg_)),
                    regret_unneeded_capacity=float(np.mean(over)), regret_shortfall=float(np.mean(short)),
                    regional_median_over_observed=float(np.median(med / np.maximum(TY, 1.0))), regional_q90_over_observed=float(np.median(q90 / np.maximum(TY, 1.0))),
                    observed_above_q90=float(np.mean(TY > q90)))
    print(f"{split} {arm}: provision ratio median {res[arm]['provision_ratio_median']:.3f} | regret {res[arm]['regret']:.3f} = unneeded capacity "
          f"{res[arm]['regret_unneeded_capacity']:.3f} + shortfall {res[arm]['regret_shortfall']:.3f} | regional median/observed "
          f"{res[arm]['regional_median_over_observed']:.3f}, q90/observed {res[arm]['regional_q90_over_observed']:.3f}, observed above q90 "
          f"{res[arm]['observed_above_q90']:.3f}", flush=True)
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / f"tx22_dec_mech_{split}.json").write_text(json.dumps(res, indent=1))
