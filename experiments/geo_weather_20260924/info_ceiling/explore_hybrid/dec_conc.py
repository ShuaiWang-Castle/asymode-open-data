"""Descriptive, post hoc (TX24b: concentration of TX24's pooled gains; same plans and random numbers as TX24. TX24: after J27's registered readings, J27's arms only, no new arm). J27 averages each storm's regret
relative to that storm's oracle cost, so every storm counts the same. Here the same plans are scored by pooled regret,
sum over storms of (cost - oracle) / sum of oracle, which weights storms by their size as a utility's total cost would, and
by per-storm relative regret within terciles of storm size (oracle cost). Primary setting, both seeds, both splits.
  python explore_hybrid/dec_pool.py J4|J11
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
from joint_decision import C_STAGE, PRIMARY, TPTS, WTS, boot_gain, realized, solve
from joint_endog_nfc import rows_b
from joint_field import regions
from joint_gap import MDRAW, SEED

split = _ARGS[0]; p, t = PRIMARY
R, b = rows_b(split, 0, False); elig, st, pools, zs_, zl = jh.strata_h(R); fits, _ = jn.stored(split, 0)
params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = jan.analog_sets(R); stock = R["stock"]; J = [R["lags"].index(x) for x in TPTS]
PL = ("IND", "STR", "NFC", "NSC", "ATC", "ATCL", "CONF")
COMP = (("AN-STR", "AN-IND"), ("AN-NSC", "AN-IND"), ("AN-ATC", "AN-IND"), ("AN-NFC", "AN-IND"), ("AN-CONF", "AN-IND"), ("AN-NSC", "AN-STR"),
        ("AN-IND", "POOL-IND"), ("AN-STR", "POOL-STR"), ("AN-NSC", "POOL-NSC"), ("POOL-NSC", "POOL-IND"), ("POOL-STR", "POOL-IND"))
out = {}
for sd in (0,):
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
        for a in ("IND", "STR", "NFC", "NSC", "ATC", "ATCL"):
            Ea = EM[mg][pv] if a == "IND" else np.take_along_axis(srt, rk[a][pv].astype(np.int64), axis=1)
            acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
            for k, (w, j) in enumerate(zip(WTS[1:], J)):
                acc = acc + w * np.clip(R["pred"][v, j][:, None] + Ea[:, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            TS[f"{mg}-{a}"] = np.array([acc[mm].sum(0) for mm in members])
        TC, _, _ = jd.calibrate({"IND": TS[f"{mg}-IND"]}, TY, r_storm, members, [SEED, 21, sd]); TS[f"{mg}-CONF"] = TC["INDC"]
    orc = np.array([C_STAGE * TY[reg[s]].sum() for s in storms]); absr = {}
    for arm, T in TS.items():
        absr[arm] = np.array([realized(solve(T[reg[s]], p, t), TY[reg[s]], p, t) for s in storms]) - orc
    rel = {a: r / orc for a, r in absr.items()}; terc = np.digitize(orc, np.quantile(orc, [1 / 3, 2 / 3])); top = np.argsort(-orc)[:50]
    res = dict(storms=len(storms), pooled_regret={a: float(r.sum() / orc.sum()) for a, r in absr.items()},
               mean_relative_regret={a: float(r.mean()) for a, r in rel.items()},
               share_of_oracle_in_top50=float(orc[top].sum() / orc.sum()),
               pooled_gain={f"{x}_vs_{y_}": boot_gain(absr[x], absr[y_], SEED + 31) for x, y_ in COMP},
               relative_gain_by_size_tercile={f"{x}_vs_{y_}": [boot_gain(rel[x][terc == q], rel[y_][terc == q], SEED + 32 + q) for q in range(3)] for x, y_ in COMP},
               mean_relative_regret_by_tercile={a: [float(r[terc == q].mean()) for q in range(3)] for a, r in rel.items()})
    nreg = np.array([len(reg[s]) for s in storms]); ncty = np.array([sum(len(members[r]) for r in reg[s]) for s in storms]); o = np.argsort(-orc)
    conc = {}
    for x, y_ in (("AN-ATC", "AN-IND"), ("AN-NSC", "AN-IND"), ("AN-NFC", "AN-IND"), ("AN-STR", "AN-IND"), ("AN-CONF", "AN-IND"), ("POOL-NSC", "POOL-IND")):
        dlt = absr[y_] - absr[x]; tot = dlt.sum()
        conc[f"{x}_vs_{y_}"] = dict(share_of_difference_top={k: float(dlt[o[:k]].sum() / tot) for k in (1, 3, 5, 10, 20)},
                                    pooled_gain_without_top={k: float(1 - np.delete(absr[x], o[:k]).sum() / np.delete(absr[y_], o[:k]).sum()) for k in (0, 1, 3, 5, 10)},
                                    storms_better=int((dlt[o[:20]] > 0).sum()))
        print(f"  {x} vs {y_}: share of the regret difference in the top 1/3/5/10/20 storms " + " ".join(f"{v:.2f}" for v in conc[f'{x}_vs_{y_}']['share_of_difference_top'].values())
              + " | pooled gain without the top 0/1/3/5/10 storms " + " ".join(f"{100 * v:+.1f}" for v in conc[f'{x}_vs_{y_}']['pooled_gain_without_top'].values())
              + f" | better in {conc[f'{x}_vs_{y_}']['storms_better']} of the 20 largest", flush=True)
    print("  20 largest storms: oracle share " + " ".join(f"{orc[i] / orc.sum():.3f}" for i in o[:20]) + "\n  regions " + " ".join(str(nreg[i]) for i in o[:20])
          + "\n  counties " + " ".join(str(ncty[i]) for i in o[:20]) + f"\n  all storms: median regions {np.median(nreg):.0f}, median counties {np.median(ncty):.0f}", flush=True)
    res["concentration"] = conc; res["top20"] = dict(oracle_share=[float(orc[i] / orc.sum()) for i in o[:20]], regions=[int(nreg[i]) for i in o[:20]], counties=[int(ncty[i]) for i in o[:20]])
    out[str(sd)] = res
    f = lambda g: f"{100 * g[0]:+.2f} [{100 * g[1]:+.2f}, {100 * g[2]:+.2f}]"  # noqa: E731
    print(f"{split} seed {sd}: {len(storms)} storms, top 50 storms hold {res['share_of_oracle_in_top50']:.2f} of the oracle cost\n  pooled regret "
          + " ".join(f"{a}:{x:.3f}" for a, x in res["pooled_regret"].items()) + "\n  pooled gains " + " | ".join(f"{c}: {f(g)}" for c, g in res["pooled_gain"].items())
          + "\n  relative gain by size tercile (small, mid, large) " + " | ".join(f"{c}: " + ", ".join(f"{100 * g[0]:+.1f}" for g in gs) for c, gs in res["relative_gain_by_size_tercile"].items()), flush=True)
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / f"tx24b_dec_conc_{split}.json").write_text(json.dumps(out, indent=1))
