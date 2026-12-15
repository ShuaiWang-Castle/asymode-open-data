"""Descriptive (TX17): TX16 found, on the training-period fold 4, that the county marginals of region members are biased high at 48 h
(median PIT 0.255: observed outages sit at the scenarios' 25th percentile) and that 28-33% of the regional 48 h totals fall below
the scenarios' 5% quantile (3-5% above the 95%). Is this in the held-out periods too? County PIT of the host marginals (IND draws,
scenario seed 0) on the test storms of both splits and origins: region members (counties of storm x 2-degree cells with >= 5 counties)
against the other test counties, at 24 h, 48 h and on the workload, with the spread of the per-storm median PIT. Randomized PIT (ties at
the clipping bounds, e.g. full restoration, get a uniform draw over the tied mass), so a calibrated marginal gives uniform PITs; and the
regional PIT of the IND totals (continuous)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import joint_holdout as jh
import joint_nfc as jn
from joint_decision import TPTS, WTS
from joint_field import regions
from joint_gap import EVAL, SEED


def pit(S, y, rng):
    lo = (S < y[:, None]).mean(1); eq = (S == y[:, None]).mean(1)
    return lo + eq * rng.random(len(y))


for split in ("J4", "J11"):
    for origin in (0, 12):
        R = jn.split_rows(split, origin, False); elig, st, pools, zs_, zl = jh.strata_h(R); fits, _ = jn.stored(split, origin)
        E, te, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, 0); E = E["IND"]
        for L in (24, 48, "w"):
            if L == "w":
                J = [R["lags"].index(x) for x in TPTS]; obs = R["Y"][:, J] * R["stock"][:, None]; v = te[np.isfinite(obs[te]).all(1)]
                y = WTS[0] * R["stock"][v] + (obs[v] * np.array(WTS[1:])).sum(1)
                S = WTS[0] * R["stock"][v][:, None] + sum(w * np.clip(R["pred"][v, j][:, None] + E[pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]
                                                         for k, (w, j) in enumerate(zip(WTS[1:], J)))
            else:
                k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]
                S = np.clip(R["pred"][v, j][:, None] + E[pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]
            members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + (L if L != "w" else 7)))
            mem = np.zeros(len(v), bool); mem[np.concatenate(members)] = True; p = pit(S, y, np.random.default_rng(SEED + 41)); gv = R["g"][v]
            TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members]); pr = pit(TS, TY, np.random.default_rng(SEED + 43))
            sm = np.array([np.median(p[mem & (gv == s)]) for s in np.unique(gv[mem])]); nm = np.array([(mem & (gv == s)).sum() for s in np.unique(gv[mem])])
            big = sm < 0.3
            print(f"{split} o{origin} {L}: members n {mem.sum()} in {len(sm)} storms: median PIT {np.median(p[mem]):.3f}, <0.05 {np.mean(p[mem] < 0.05):.3f}, >0.95 {np.mean(p[mem] > 0.95):.3f}"
                  f" | others n {(~mem).sum()}: median {np.median(p[~mem]):.3f}, <0.05 {np.mean(p[~mem] < 0.05):.3f}, >0.95 {np.mean(p[~mem] > 0.95):.3f}"
                  f" | per-storm median PIT q10/50/90 {np.quantile(sm, [.1, .5, .9]).round(3).tolist()}; storms below 0.3: {int(big.sum())} holding {nm[big].sum() / nm.sum():.2f} of members"
                  f" | IND regional PIT (n {len(pr)}): <0.05 {np.mean(pr < 0.05):.3f} >0.95 {np.mean(pr > 0.95):.3f} median {np.median(pr):.3f}", flush=True)
