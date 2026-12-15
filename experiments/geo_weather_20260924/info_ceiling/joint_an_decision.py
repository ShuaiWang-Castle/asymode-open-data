"""J27 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): the pre-positioning decision of J22 under the analog county margins of J26.
Peak origin, both splits (2023-25 and 2014-17 test storms), both scenario seeds. No model is refitted or redrawn: the latent ranks
of NFC, NSC, ATC and ATCL are J26's (saved by joint_an.py run), STR's are joint_holdout.generate's (recomputed with its random
numbers and checked against its draws). Under each margin (POOL = J22's residual pool, AN = J26's analog margin) the ranks reorder
that margin's county draws; CONF stretches the margin's IND regional draws (J22's rule and halves); EV plans the margin's IND median.
Regions, LP, cost grid, regret (relative to the observed-workload oracle) and storm bootstrap are J22's. Check: every POOL arm's
regrets reproduce J22 (IND, STR, NFC, NSC, ATC, ATCL, CONF, EV).
  python joint_an_decision.py smoke      40 storms of J4 (needs J26_J4 ranks): shapes and checks only, no readings
  python joint_an_decision.py run J4     -> nfc_parts/J27_J4.json
  python joint_an_decision.py collect    -> results/v1/info_ceiling/joint_an_decision.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_an as jan  # noqa: E402
import joint_atc_diag as jd  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
from joint_decision import C_STAGE, GRID, PRIMARY, TPTS, WTS, boot_gain, realized, solve  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import regions  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_struct import gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTD = RES / "joint_an_decision.json"
LAT = ("NFC", "NSC", "ATC", "ATCL")
ARMS = ("IND", "STR", *LAT, "CONF")
PLANS = (*ARMS, "EV")
MARGS = ("POOL", "AN")
COMP = (*[(f"AN-{a}", f"POOL-{a}") for a in PLANS],
        *[(f"{mg}-{x}", f"{mg}-{y}") for mg in MARGS for x, y in (("NSC", "IND"), ("NSC", "ATC"), ("NSC", "ATCL"), ("NSC", "NFC"), ("NSC", "STR"),
                                                                   ("NSC", "CONF"), ("STR", "IND"), ("ATC", "IND"), ("NFC", "IND"), ("CONF", "IND"))])
MARGIN_D = -0.01


def str_ranks(R, params, sd, storms, te, pos):
    """STR's latent ranks [test rows, MDRAW, lags], as joint_holdout.generate draws them."""
    g, xyz = R["g"], R["xyz"]; nl = len(EVAL); base = SEED + sd; p = params["STR"]; out = np.zeros((len(te), MDRAW, nl), np.uint8)
    for s in storms:
        m = np.flatnonzero(g == s); p_ = pos[m]; d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1)
        rs = np.random.default_rng([base, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        Lsp = np.linalg.cholesky(p["ss"] * np.exp(-d / p["ell"]) + (p["sc"] + 1e-9) * np.eye(len(m)))
        S = np.einsum("ij,jmk,lk->iml", Lsp, Xi, np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
        out[p_] = np.argsort(np.argsort(S + Nu, axis=1), axis=1).astype(np.uint8)
    return out


def run(split, smoke):
    R, b = rows_b(split, 0, False); elig, st, pools, zs_, zl = jh.strata_h(R); fits, _ = jn.stored(split, 0)
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = jan.analog_sets(R); stock = R["stock"]; J = [R["lags"].index(x) for x in TPTS]
    j22 = None if smoke else json.loads((jn.PARTS / f"J22_{split}.json").read_text())
    out = dict(split=split, origin=0, k_analog=jan.K_AN, seeds={})
    for sd in jd.SEEDS:
        E0, te, pos = jh.generate(R, st, pools, params, sd); storms_te = np.unique(R["g"][te]); use = storms_te[:40] if smoke else storms_te
        rk = dict(np.load(jn.PARTS / f"J26_{split}_s{sd}_ranks.npz")); assert np.array_equal(rk.pop("te"), te)
        rk["STR"] = str_ranks(R, params, sd, use, te, pos); u = np.isin(R["g"][te], use); pu = pos[te[u]]
        str_ok = np.array_equal(np.take_along_axis(np.sort(E0["IND"][pu], axis=1), rk["STR"][pu].astype(np.int64), axis=1), E0["STR"][pu])
        EM = {"POOL": E0["IND"], "AN": jan.an_draws(R, A, P4, Y4, te, pos, sd, use)}; del E0
        te = te[u]; obs = R["Y"][:, J] * stock[:, None]; v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + 7))
        y = WTS[0] * stv + (obs[v] * np.array(WTS[1:])).sum(1); TY = np.array([y[mm].sum() for mm in members])
        storms = sorted(set(r_storm.tolist())); reg = {s: np.flatnonzero(r_storm == s) for s in storms}
        grid = GRID if sd == 0 else [PRIMARY]; rr = {pt: {f"{mg}-{pl}": np.zeros(len(storms)) for mg in MARGS for pl in PLANS} for pt in grid}
        TS, med, facs, cal_ok = {}, {}, {}, True
        for mg in MARGS:
            srt = np.sort(EM[mg][pv], axis=1)
            for a in ("IND", "STR", *LAT):
                Ea = EM[mg][pv] if a == "IND" else np.take_along_axis(srt, rk[a][pv].astype(np.int64), axis=1)
                acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
                for k, (w, j) in enumerate(zip(WTS[1:], J)):
                    acc = acc + w * np.clip(R["pred"][v, j][:, None] + Ea[:, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
                TS[f"{mg}-{a}"] = np.array([acc[mm].sum(0) for mm in members])
                if a == "IND":
                    med[mg] = np.median(acc, 1)
            TC, fc, ok = jd.calibrate({"IND": TS[f"{mg}-IND"]}, TY, r_storm, members, [SEED, 21, sd]); TS[f"{mg}-CONF"] = TC["INDC"]; facs[mg] = fc["IND"]; cal_ok &= ok
        for k, s in enumerate(storms):
            ri = reg[s]; Wo = TY[ri]; oracle = C_STAGE * Wo.sum()
            for (p, t) in grid:
                for mg in MARGS:
                    xev = np.array([med[mg][members[r]].sum() for r in ri])
                    for pl in PLANS:
                        x = xev if pl == "EV" else solve(TS[f"{mg}-{pl}"][ri], p, t)
                        rr[(p, t)][f"{mg}-{pl}"][k] = (realized(x, Wo, p, t) - oracle) / oracle
        if smoke:
            print(f"  smoke {split} seed {sd}: STR ranks reproduce generate {str_ok} | regions {len(members)} | storms {len(storms)} | regrets finite "
                  f"{all(np.isfinite(v_).all() for d_ in rr.values() for v_ in d_.values())} | CONF calibration ok {cal_ok} | "
                  f"AN totals differ from POOL {not np.allclose(TS['AN-IND'], TS['POOL-IND'])}", flush=True)
            continue
        rep = 0.0
        for (p, t) in grid:
            ref = j22["seeds"][str(sd)]["settings"][f"p{p:g}_t{t:g}"]["mean_relative_regret"]
            rep = max(rep, max(abs(float(rr[(p, t)][f"POOL-{pl}"].mean()) - ref[pl]) for pl in PLANS))
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + int(10 * p + t)
            res[f"p{p:g}_t{t:g}"] = dict(mean_relative_regret={k_: float(v_.mean()) for k_, v_ in d_.items()},
                                         **{f"{a}_vs_{c}": boot_gain(d_[a], d_[c], bseed) for a, c in COMP})
        out["seeds"][str(sd)] = dict(settings=res, storms=len(storms), regions=len(members), conformal_factors=facs, str_ranks_ok=bool(str_ok),
                                     reproduces_J22=rep, calibration_ok=bool(cal_ok))
        prim = res[f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]
        print(f"  {split} seed {sd}: STR ranks ok {str_ok} | reproduces J22 {rep:.1e} | storms {len(storms)} | primary " + json.dumps(
            {c: [round(100 * x, 2) for x in prim[c]] for c in ("AN-NSC_vs_AN-IND", "AN-NSC_vs_POOL-NSC", "AN-NSC_vs_AN-ATC", "AN-IND_vs_POOL-IND",
                                                          "AN-STR_vs_AN-IND", "AN-ATC_vs_AN-IND", "AN-NSC_vs_AN-CONF", "POOL-NSC_vs_POOL-IND")})
              + " | mean regret " + json.dumps({k_: round(v_, 4) for k_, v_ in prim["mean_relative_regret"].items()}), flush=True)
    if not smoke:
        (jn.PARTS / f"J27_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    parts = {sp: json.loads((jn.PARTS / f"J27_{sp}.json").read_text()) for sp in jd.SPLITS}
    P = f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"; S = [str(s) for s in jd.SEEDS]
    G = lambda sp, sd, c: parts[sp]["seeds"][sd]["settings"][P][c]  # noqa: E731
    dec = {"reproduces_J22": all(parts[sp]["seeds"][sd]["reproduces_J22"] < 1e-9 and parts[sp]["seeds"][sd]["str_ranks_ok"] for sp in jd.SPLITS for sd in S),
           "J27a_AN_NSC_better_than_AN_IND": {sp: all(G(sp, sd, "AN-NSC_vs_AN-IND")[1] > 0 for sd in S) for sp in jd.SPLITS},
           "J27b_AN_NSC_better_than_POOL_NSC": {sp: all(G(sp, sd, "AN-NSC_vs_POOL-NSC")[1] > 0 for sd in S) for sp in jd.SPLITS},
           "J27c_AN_NSC_noninferior_to_AN_ATC": {sp: all(G(sp, sd, "AN-NSC_vs_AN-ATC")[1] > MARGIN_D for sd in S) for sp in jd.SPLITS}}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J27)", "primary": P, "plans": PLANS, **parts, "decision": dec}
    OUTD.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTD, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        run("J4", True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
