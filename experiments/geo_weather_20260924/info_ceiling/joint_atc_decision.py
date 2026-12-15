"""J22 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): the pre-positioning decision of D1' / D2 on the out-of-time splits, with the
attention copulas. Peak origin, both splits (2023-25 and 2014-17 test storms), both scenario seeds. The models are J21's (loaded from
its saved weights: NSC, NFC, ATC, ATCL) and the scenarios are regenerated with J21's random numbers, so the regional workload draws are
J21's (checked: the workload CRPS gains reproduce J21). Regions, LP, cost settings, regret (relative to the observed-workload oracle),
EV plan and storm bootstrap are those of D1' / D2. Arms:
  IND, STR, NFC, NSC, ATC, ATCL   J21's scenarios (every arm keeps IND's county draws); ATC / ATCL draw each 2-degree cell in its
         own pass (J21's scoring choice), so their draws in different cells are independent
  ATCJ, ATCLJ   the same two models drawn the way they were trained, jointly over the storm: in every storm with >= 2 decision
         regions, the variables of all its region cells are drawn in one pass, revealed first in a random order (the model's exact
         marginal for that set); single-region storms and other cells keep ATC's / ATCL's draws
  CONF   IND's regional draws stretched about their median by the split-conformal factor of the region-size bin (D2's rule),
         cross-fitted over J21's two random halves of the test storms
  python joint_atc_decision.py smoke      few storms, tiny models: shapes and checks only, no readings
  python joint_atc_decision.py run J4     -> nfc_parts/J22_J4.json
  python joint_atc_decision.py collect    -> results/v1/info_ceiling/joint_atc_decision.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_atc as ja  # noqa: E402
import joint_atc_diag as jd  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_decision import C_STAGE, GRID, PRIMARY, WTS, TPTS, boot_gain, realized, solve  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import regions  # noqa: E402
from joint_gap import MDRAW, SEED, cover, crps  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTE = RES / "joint_atc_decision.json"
ARMS = ("IND", "CONF", "STR", "NFC", "NSC", "ATC", "ATCL", "ATCJ", "ATCLJ")
PLANS = (*ARMS, "EV")
COMP = (("NSC", "ATC"), ("NSC", "ATCL"), ("ATCL", "ATC"), ("ATC", "IND"), ("ATCL", "IND"), ("NSC", "IND"), ("NSC", "CONF"),
        ("ATC", "CONF"), ("NSC", "NFC"), ("NSC", "STR"), ("NFC", "IND"), ("CONF", "IND"), ("STR", "IND"),
        ("NSC", "ATCJ"), ("NSC", "ATCLJ"), ("ATCJ", "ATC"), ("ATCLJ", "ATCL"), ("ATCJ", "IND"), ("ATCLJ", "IND"))
JOINT = {"ATC": "ATCJ", "ATCL": "ATCLJ"}
ST_COMP = (("NSC", "ATCJ"), ("NSC", "ATC"), ("ATCJ", "ATC"), ("NSC", "ATCLJ"), ("NSC", "NFC"), ("NSC", "STR"), ("NSC", "CONF"), ("NSC", "IND"),
           ("ATCJ", "IND"), ("ATC", "IND"), ("CONF", "IND"))
MARGIN_D = -0.01


def load_models(split, smoke):
    """J21's fitted models (weights saved by joint_atc_diag.run); in smoke, J21's smoke fit."""
    import torch
    torch.set_num_threads(2)
    if smoke:
        R, st, pools, fits, _, Xn, X, models, _ = jd.fit_all(split, True)
        return R, st, pools, fits, Xn, X, models
    R, b = rows_b(split, 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    fits, _ = jn.stored(split, 0); Xn = jn.features(R, tr); X = torch.as_tensor(Xn)
    sel = json.loads((jn.PARTS / f"J21_{split}.json").read_text())["selection"]; W = torch.load(jn.PARTS / f"J21_{split}_models.pt")
    cf = json.loads((jn.PARTS / f"J13_{split}_o0.json").read_text())["selection"]["NSC"]["configs"]; i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
    cg = json.loads((jn.PARTS / f"{split}_o0.json").read_text())["selection"]["NFC"]["configs"]; i_f = min(range(len(cg)), key=lambda i: cg[i]["best_val"])
    models = {"NFC": jn.make_model(X.shape[1], cg[i_f]["cfg"], jn.start(cg[i_f]["cfg"], fits["STR"], i_f)),
              "NSC": js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]),
              "ATC": ja.make_atc(Xn.shape[1], sel["atc"]["chosen"]), "ATCL": ja.make_atc(Xn.shape[1], sel["atcl"]["cfg"])}
    for a, m in models.items():
        m.load_state_dict(W[a]); m.eval()
    return R, st, pools, fits, Xn, X, models


def cellkey(R, rows):
    return R["cx"][rows].astype(np.int64) * 100_000 + R["cy"][rows].astype(np.int64)


def atc_joint(model, Xn, R, m, key, lat_cell, keep):
    """lat_cell [n, MDRAW, NL] (ATC's per-cell draws for the rows m of one storm) with the variables of the rows at positions keep
    redrawn in one autoregressive pass, revealed first in a random order: the model's exact marginal for that set."""
    import torch
    it = ja.storm_items(R, Xn, None, m)[0]; n = len(it[0]); Xs, ds = torch.as_tensor(it[1]), torch.as_tensor(it[3])
    with torch.no_grad():
        h = model.encode(Xs[None], ds[None], torch.ones(1, n * ja.NL, dtype=torch.bool))[0]
    var = (keep[:, None] * ja.NL + np.arange(ja.NL)[None, :]).reshape(-1); rg = np.random.default_rng([*key, 1_000])
    order = var[rg.permutation(len(var))]; gen = torch.Generator().manual_seed(int(rg.integers(2 ** 62)))
    z = model.sample(Xs, ds, order, MDRAW, gen, h=h).numpy().reshape(MDRAW, n, ja.NL).transpose(1, 0, 2)
    out = lat_cell.copy(); out[keep] = z[keep]
    return out


def run(split, smoke):
    R, st, pools, fits, Xn, X, models = load_models(split, smoke)
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; J = [R["lags"].index(x) for x in TPTS]; stock = R["stock"]
    j21 = None if smoke else json.loads((jn.PARTS / f"J21_{split}.json").read_text())
    out = dict(split=split, origin=0, seeds={})
    for sd in jd.SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in (*models, *JOINT.values()):
            E[a] = np.empty_like(E["IND"])
        storms_te = np.unique(R["g"][te]); obs = R["Y"][:, J] * stock[:, None]
        if smoke:                                                                           # 40 storms + the 3 smallest multi-region ones
            v0 = te[np.isfinite(obs[te]).all(1)]; mb0, rs0, _, _ = regions(R, v0, np.random.default_rng(SEED + 7))
            us, uc = np.unique(rs0, return_counts=True); multi = us[uc >= 2]
            multi = multi[np.argsort([np.isin(R["g"], [s_]).sum() for s_ in multi], kind="stable")][:3]; use = np.union1d(storms_te[:40], multi)
        else:
            use = storms_te
        te = te[np.isin(R["g"][te], use)]
        v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + 7))              # J21's workload regions
        rcells = {}
        for k_, mm in enumerate(members):
            rcells.setdefault(int(r_storm[k_]), set()).add(int(cellkey(R, v[mm[:1]])[0]))
        nreg = {s_: int((r_storm == s_).sum()) for s_ in rcells}; joint_checks = []
        for s in use:
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            for a, mdl in models.items():
                lat = ja.atc_latents(mdl, Xn, R, m, [base, key, 11]) if a in ("ATC", "ATCL") else jn.latents(mdl, X, R, m, [base, key, 7])
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
                if a in JOINT:
                    if nreg.get(int(s), 0) >= 2:
                        keep = np.flatnonzero(np.isin(cellkey(R, m), list(rcells[int(s)])))
                        latj = atc_joint(mdl, Xn, R, m, [base, key, 11], lat, keep)
                        joint_checks.append((bool(np.isfinite(latj).all()), bool(np.allclose(np.delete(latj, keep, 0), np.delete(lat, keep, 0))),
                                             bool(not np.allclose(latj[keep], lat[keep]))))
                        E[JOINT[a]][p_] = np.take_along_axis(srt, np.argsort(np.argsort(latj, axis=1), axis=1), axis=1)
                    else:
                        E[JOINT[a]][p_] = E[a][p_]
        y = WTS[0] * stv + (obs[v] * np.array(WTS[1:])).sum(1)
        Wd = {}
        for a in ("IND", "STR", *models, *JOINT.values()):
            acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
            for k, (w, j) in enumerate(zip(WTS[1:], J)):
                acc = acc + w * np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            Wd[a] = acc
        del E
        TY = np.array([y[mm].sum() for mm in members]); TS = {a: np.array([Wd[a][mm].sum(0) for mm in members]) for a in Wd}
        TC, facs, cal_ok = jd.calibrate({"IND": TS["IND"]}, TY, r_storm, members, [SEED, 21, sd]); TS["CONF"] = TC["INDC"]
        rep = None
        if j21 is not None:                                                                 # the workload CRPS gains of J21
            bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm); T0 = np.maximum(np.array([(48.0 * stv)[mm].sum() for mm in members]), 1.0)
            rc = {a: np.bincount(bi, crps(TS[a], TY) / T0, minlength=len(bs)) for a in ("NSC", "ATC", "ATCL")}
            ref = j21["seeds"][str(sd)]["workload"]["gains"]
            rep = max(abs(a_ - b_) for c in ("NSC_vs_ATC", "ATCL_vs_ATC") for a_, b_ in zip(boot_gain(rc[c.split("_")[0]], rc[c.split("_")[2]], SEED + 7 + 2), ref[c]))
        med = np.median(Wd["IND"], 1); storms = sorted(set(r_storm.tolist())); reg = {s: np.flatnonzero(r_storm == s) for s in storms}
        multi = [s for s in storms if len(reg[s]) >= 2]                                      # amendment: storm totals (report only)
        T0s = np.array([max(sum((48.0 * stv)[members[r]].sum() for r in reg[s]), 1.0) for s in multi])
        YS = np.array([TY[reg[s]].sum() for s in multi]); SS = {a: np.array([TS[a][reg[s]].sum(0) for s in multi]) for a in ARMS}
        st_crps = {a: crps(SS[a], YS) / T0s for a in ARMS}; st_cov = {a: float(cover(SS[a], YS)[0].mean()) for a in ARMS}
        storm_total = dict(storms=len(multi), coverage90=st_cov, mean_crps_over_stock={a: float(st_crps[a].mean()) for a in ARMS},
                           **{f"{a}_vs_{c}": boot_gain(st_crps[a], st_crps[c], SEED + 31) for a, c in ST_COMP})
        grid = GRID if sd == 0 else [PRIMARY]; rr = {pt: {pl: np.zeros(len(storms)) for pl in PLANS} for pt in grid}
        for k, s in enumerate(storms):
            ri = reg[s]; Wo = TY[ri]; oracle = C_STAGE * Wo.sum(); xev = np.array([med[members[r]].sum() for r in ri])
            for (p, t) in grid:
                for pl in PLANS:
                    x = xev if pl == "EV" else solve(TS[pl][ri], p, t)
                    rr[(p, t)][pl][k] = (realized(x, Wo, p, t) - oracle) / oracle
        if smoke:
            print(f"  smoke {split} seed {sd}: regions {len(members)} | storms {len(storms)} | regrets finite "
                  f"{all(np.isfinite(v_).all() for d_ in rr.values() for v_ in d_.values())} | CONF calibration ok {cal_ok} | "
                  f"CONF median = IND median {np.allclose(np.median(TS['CONF'], 1), np.median(TS['IND'], 1))} | joint passes {len(joint_checks)}: "
                  f"finite {all(c[0] for c in joint_checks)}, other cells unchanged {all(c[1] for c in joint_checks)}, region cells redrawn "
                  f"{all(c[2] for c in joint_checks)} | single-region storms ATCJ = ATC "
                  f"{all(np.array_equal(TS['ATCJ'][ri], TS['ATC'][ri]) for s_, ri in reg.items() if len(ri) == 1)} | storm totals: {len(multi)} storms, "
                  f"CRPS finite {all(np.isfinite(v_).all() for v_ in st_crps.values())}", flush=True)
            continue
        res = {}
        for (p, t) in grid:
            d_ = rr[(p, t)]; bseed = SEED + int(10 * p + t)
            res[f"p{p:g}_t{t:g}"] = dict(mean_relative_regret={pl: float(d_[pl].mean()) for pl in PLANS},
                                         **{f"{a}_vs_{c}": boot_gain(d_[a], d_[c], bseed) for a, c in COMP})
        out["seeds"][str(sd)] = dict(settings=res, storms=len(storms), regions=len(members), conformal_factors=facs["IND"], reproduces_J21_workload=rep,
                                     joint_passes=len(joint_checks), multi_region_storms=int(sum(len(ri) >= 2 for ri in reg.values())), storm_total=storm_total)
        prim = res[f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]
        print(f"  {split} seed {sd}: reproduces J21 {rep:.1e} | storms {len(storms)} | primary " + json.dumps(
            {c: [round(100 * x, 2) for x in prim[c]] for c in ("NSC_vs_ATC", "NSC_vs_ATCJ", "NSC_vs_ATCL", "NSC_vs_ATCLJ", "ATCJ_vs_ATC", "ATC_vs_IND",
                                                       "NSC_vs_CONF", "ATC_vs_CONF", "NSC_vs_IND")}) + " | storm totals " + json.dumps(
            {c: [round(100 * x, 2) for x in storm_total[c]] for c in ("NSC_vs_ATCJ", "ATCJ_vs_ATC", "NSC_vs_IND")}) + " cov " + json.dumps(
            {a: round(st_cov[a], 3) for a in ("IND", "NSC", "ATC", "ATCJ", "CONF")}), flush=True)
    if not smoke:
        (jn.PARTS / f"J22_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    parts = {sp: json.loads((jn.PARTS / f"J22_{sp}.json").read_text()) for sp in jd.SPLITS}
    P = f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"; S = [str(s) for s in jd.SEEDS]
    G = lambda sp, sd, c: parts[sp]["seeds"][sd]["settings"][P][c]  # noqa: E731
    dec = {"reproduces_J21": all(parts[sp]["seeds"][sd]["reproduces_J21_workload"] < 1e-9 for sp in jd.SPLITS for sd in S),
           "J22a_NSC_noninferior_to_ATC": {sp: all(G(sp, sd, "NSC_vs_ATC")[1] > MARGIN_D for sd in S) for sp in jd.SPLITS},
           "J22b_ATC_better_than_IND": {sp: all(G(sp, sd, "ATC_vs_IND")[1] > 0 for sd in S) for sp in jd.SPLITS},
           "J22c_NSC_better_than_CONF": {sp: all(G(sp, sd, "NSC_vs_CONF")[1] > 0 for sd in S) for sp in jd.SPLITS},
           "J22d_NSC_noninferior_to_ATCL": {sp: all(G(sp, sd, "NSC_vs_ATCL")[1] > MARGIN_D for sd in S) for sp in jd.SPLITS},
           "J22e_NSC_noninferior_to_ATCJ": {sp: all(G(sp, sd, "NSC_vs_ATCJ")[1] > MARGIN_D for sd in S) for sp in jd.SPLITS},
           "J22f_NSC_noninferior_to_ATCLJ": {sp: all(G(sp, sd, "NSC_vs_ATCLJ")[1] > MARGIN_D for sd in S) for sp in jd.SPLITS}}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J22)", "primary": P, "arms": ARMS, **parts, "decision": dec}
    OUTE.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTE, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        run("J4", True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
