"""Descriptive (TX25; J26's analog margins, models and cached latent ranks, seed 0; no new arm). Where independent aggregation fails:
90% coverage of regional totals (48 h and workload) by region size (counties per region) for AN-IND, AN-NSC, AN-ATC and AN-CONF, the
share of the observed total (cost) each size class holds, and Proposition B's prediction of IND's coverage from each region's design
effect DE = Var_dep(total) / Var_IND(total) of the dependence model's scenario totals: mean over regions of 2 Phi(1.645 / sqrt(DE)) - 1.
  python explore_hybrid/cov_size.py J4|J11
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np
from scipy.special import ndtr
import joint_an as jan
import joint_atc_diag as jd
import joint_holdout as jh
import joint_nfc as jn
from joint_endog_nfc import rows_b
from joint_field import regions
from joint_gap import SEED, cover

split, sd = _ARGS[0], 0
R, b = rows_b(split, 0, False); elig, st, pools, zs_, zl = jh.strata_h(R); fits, _ = jn.stored(split, 0)
params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = jan.analog_sets(R)
E0, te, pos = jh.generate(R, st, pools, params, sd); storms_te = np.unique(R["g"][te]); del E0
rk = dict(np.load(jn.PARTS / f"J26_{split}_s{sd}_ranks.npz")); assert np.array_equal(rk.pop("te"), te)
EAN = jan.an_draws(R, A, P4, Y4, te, pos, sd, storms_te); srt = np.sort(EAN, axis=1)
E = {"AN-IND": EAN, **{f"AN-{a}": np.take_along_axis(srt, rk[a].astype(np.int64), axis=1) for a in ("NSC", "ATC")}}; del srt
BINS = (5, 7, 10, 15, 30, 10 ** 9); out = {}
for L in (48, "w"):
    rs = SEED + (7 if L == "w" else L); v, y, Sf, st0 = jd.target(R, E, pos, te, L)
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(rs)); TY = np.array([y[mm].sum() for mm in members]); n = np.array([len(mm) for mm in members])
    TS = {}
    for a in E:
        S = Sf(a); TS[a] = np.array([S[mm].sum(0) for mm in members]); del S
    TC, _, _ = jd.calibrate({"AN-IND": TS["AN-IND"]}, TY, r_storm, members, [SEED, 21, sd]); TS["AN-CONF"] = TC["AN-INDC"]
    cov = {a: cover(T, TY)[0] for a, T in TS.items()}; vI = TS["AN-IND"].var(1)
    DE = {a: TS[a].var(1) / np.maximum(vI, 1e-12) for a in ("AN-NSC", "AN-ATC")}
    nb = np.digitize(n, BINS[1:-1]); rows_ = []
    for q in range(len(BINS) - 1):
        k = nb == q
        if not k.any():
            continue
        rows_.append(dict(counties=f"{BINS[q]}-{BINS[q + 1] - 1}" if BINS[q + 1] < 10 ** 8 else f"{BINS[q]}+", regions=int(k.sum()), cost_share=float(TY[k].sum() / TY.sum()),
                          coverage={a: float(c[k].mean()) for a, c in cov.items()},
                          propB_predicted_IND_coverage={a: float(np.mean(2 * ndtr(1.645 / np.sqrt(np.maximum(d[k], 1e-9))) - 1)) for a, d in DE.items()},
                          median_DE={a: float(np.median(d[k])) for a, d in DE.items()}))
    out[str(L)] = rows_
    print(f"{split} {L}: {len(members)} regions", flush=True)
    for r in rows_:
        print(f"  {r['counties']:>6} counties: {r['regions']:4d} regions, cost share {r['cost_share']:.2f} | coverage " + " ".join(f"{a[3:]} {c:.2f}" for a, c in r["coverage"].items())
              + " | Prop B predicted IND coverage from DE " + " ".join(f"{a[3:]} {c:.2f}" for a, c in r["propB_predicted_IND_coverage"].items())
              + " | median DE " + " ".join(f"{a[3:]} {c:.2f}" for a, c in r["median_DE"].items()), flush=True)
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / f"tx25_cov_size_{split}.json").write_text(json.dumps(out, indent=1))
