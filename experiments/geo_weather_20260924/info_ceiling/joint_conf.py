"""M3 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): can calibrating the regional totals after the fact replace the shared clock?
Split-conformal calibration of the independent (IND) regional totals, Mondrian by region size (5-6, 7-9, 10-14, 15+ counties) x
lag, against the derived template (STR), on the held-out periods of J4 (fit 2018-2022, test 2023-2025) and J11 (fit 2018-2025, test
2014-2017), both origins, two scenario seeds.
  Calibration: training-period regions (storm x 2-degree cell, >= 5 counties, the J4 region rule); IND totals from out-of-fold
  residual pools (training folds other than the region's own, J1-J3 strata). Score s = the factor by which the IND draws must be
  stretched about their median for the central 90% interval to reach the observed total,
      s = max((med - Y) / (med - q05), (Y - med) / (q95 - med)),
  q = the ceil((N + 1) 0.9)-th smallest score of the bin (the largest score if N is too small).
  CONF: test totals med + q (T_IND - med); its central 90% interval is exactly the conformal interval.
  The 48 h workload (customer-hours, trapezoid on 0-48 h) gets its own calibration on training workload totals.
Readings (test period only):
  (a) the calibrated aggregate: 2-degree regions (the J4 / J11 regions);
  (b) aggregates the calibrator was not built for: 4-degree regions and whole storms (>= 5 counties), q by size bin;
  (c) the counties: CONF county scenarios stretch each county's draws about its median by its region's q (the simplest way to
      turn calibrated totals into scenarios); county CRPS (fraction of customers) and 90% coverage against IND (= STR's marginals);
  (d) the 48 h workload: 2-degree regions (own calibration) and whole storms.
Also (descriptive, Proposition B): IND and STR 90% coverage of the 2-degree regions by effective county number n_eff.
IND / SEP / STR / PERM test draws are J4 / J11's exactly (stored fits, same random numbers; checked against the stored gains).
  python joint_conf.py smoke   few storms: shapes and checks only, no readings
  python joint_conf.py         -> results/v1/info_ceiling/joint_conf.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_holdout as jh  # noqa: E402
from joint_decision import TPTS, WTS  # noqa: E402
from joint_field import boot_gain, boot_ratio, regions, strata  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED, cover, crps  # noqa: E402
from joint_nfc import ORIGINS, SEEDS, SPLITS, split_rows, stored  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTC = RES / "joint_conf.json"
ALPHA, BINS = 0.1, (5, 7, 10, 15)
ARMS = ("IND", "SEP", "STR", "PERM", "CONF")
TYPES = ("cell2", "cell4", "storm")


def size_bin(n):
    return np.digitize(n, BINS) - 1


def groups(R, v, kind, rng_seed):
    """Regions among rows v (members index v) and their storms: the J4 regions (cell2) or storm x 4-degree cell or whole storms."""
    if kind == "cell2":
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(rng_seed)); return members, r_storm
    g = R["g"][v]
    if kind == "storm":
        rid, uniq = pd.factorize(pd.Series(g)); uniq = [(u,) for u in uniq]
    else:
        lat = np.degrees(np.arcsin(R["xyz"][v, 2] / 6371.0)); lon = np.degrees(np.arctan2(R["xyz"][v, 1], R["xyz"][v, 0]))
        rid, uniq = pd.factorize(pd.MultiIndex.from_arrays([g, np.floor(lon / 4.0).astype(int), np.floor(lat / 4.0).astype(int)]))
    order = np.argsort(rid, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1, len(order)]
    members = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= NMIN]
    return members, np.array([g[m[0]] for m in members])


def stretch_score(TS, TY):
    med, q05, q95 = np.median(TS, 1), np.quantile(TS, .05, axis=1), np.quantile(TS, .95, axis=1)
    return np.maximum((med - TY) / np.maximum(med - q05, 1e-9), (TY - med) / np.maximum(q95 - med, 1e-9))


def qhat(s, nb):
    out = {}
    for b in range(len(BINS)):
        x = np.sort(s[nb == b]); N = len(x); k = int(np.ceil((N + 1) * (1 - ALPHA)))
        out[str(b)] = dict(q=float(x[min(k, N) - 1]) if N else 1.0, n=int(N), capped=bool(k > N))
    return out


def lag_scen(R, rowsel, draws_e, k, j):
    """Customer scenarios [rows, MDRAW] at evaluation lag index k (row lag j) from residual draws [rows, MDRAW, lags]."""
    return np.clip(R["pred"][rowsel, j][:, None] + draws_e[:, :, k].astype(np.float64), 0, 1.5) * R["stock"][rowsel][:, None]


def work_scen(R, rowsel, draws_e):
    J = [R["lags"].index(L) for L in TPTS]; st = R["stock"][rowsel]; acc = WTS[0] * st[:, None] * np.ones((1, MDRAW))
    for k, (w, j) in enumerate(zip(WTS[1:], J)):
        acc = acc + w * np.clip(R["pred"][rowsel, j][:, None] + draws_e[:, :, k].astype(np.float64), 0, 1.5) * st[:, None]
    return acc


def work_obs(R, rowsel):
    J = [R["lags"].index(L) for L in TPTS]; st = R["stock"][rowsel]
    return WTS[0] * st + (R["Y"][rowsel][:, J] * st[:, None] * np.array(WTS[1:])).sum(1)


def calibrate(R, smoke):
    """Conformal stretch factors per lag (and workload) x size bin from training-period 2-degree regions, IND out-of-fold draws."""
    tr = np.flatnonzero(R["fold"] < jh.TEST); Rt = {k: (v[tr] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
    _, elig, sid, pools, _ = strata(Rt); g, fl = Rt["g"], Rt["fold"]; jev = [Rt["lags"].index(L) for L in EVAL]
    rj = (Rt["Y"] - Rt["pred"])[:, jev]; DR = np.full((len(g), MDRAW), -1, np.int64)
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); assert (fl[m] == f).all()
        U = ndtr(np.random.default_rng([SEED, 4242, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)))
        for k, i in enumerate(m):
            pool = pools[(f, sid[i])]; DR[i] = pool[np.minimum((U[k] * len(pool)).astype(np.int64), len(pool) - 1)]
    assert (DR >= 0).all() and (fl[DR] != fl[:, None]).all() and elig[DR].all()
    Ecal = rj[DR].astype(np.float32); q, nreg = {}, {}
    for k, L in enumerate(EVAL):
        j = Rt["lags"].index(L); v = np.flatnonzero(np.isfinite(Rt["Y"][:, j]))
        members, _ = groups(Rt, v, "cell2", SEED + 900 + L); S = lag_scen(Rt, v, Ecal[v], k, j); y = Rt["Y"][v, j] * Rt["stock"][v]
        TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members])
        q[f"L{L}"] = qhat(stretch_score(TS, TY), size_bin(np.array([len(mm) for mm in members]))); nreg[f"L{L}"] = len(members)
    J = [Rt["lags"].index(L) for L in TPTS]; v = np.flatnonzero(np.isfinite(Rt["Y"][:, J]).all(1))
    members, _ = groups(Rt, v, "cell2", SEED + 907); S = work_scen(Rt, v, Ecal[v]); y = work_obs(Rt, v)
    TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members])
    q["work"] = qhat(stretch_score(TS, TY), size_bin(np.array([len(mm) for mm in members]))); nreg["work"] = len(members)
    return q, nreg


def score_totals(TSd, TY, T0, r_storm, rng_seed):
    """rCRPS per storm sums, 90% coverage (storm-cluster bootstrap) and gains for the region totals of each arm."""
    bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm); ps = lambda x: np.bincount(bi, x, minlength=len(bs))  # noqa: E731
    one, zero = ps(np.ones(len(TY))), np.zeros(len(bs)); rc, res = {}, {}
    for a, TS in TSd.items():
        c90, _ = cover(TS, TY); rc[a] = ps(crps(TS, TY) / np.maximum(T0, 1.0))
        res[a] = dict(coverage90=boot_ratio(ps(c90.astype(float)), one, zero, one, np.random.default_rng(rng_seed + 1)), rcrps=float(rc[a].sum() / len(TY)))
    gains = {f"{x}_vs_{y}": boot_gain(rc[x], rc[y], np.random.default_rng(rng_seed + 2))
             for x, y in (("STR", "CONF"), ("CONF", "IND"), ("STR", "IND"), ("SEP", "IND"), ("PERM", "IND"))}
    return dict(regions=int(len(TY)), storms=int(len(bs)), arms=res, gains=gains)


def conf_totals(TS_ind, n, qd):
    med = np.median(TS_ind, 1)[:, None]; f = np.array([qd[str(b)]["q"] for b in size_bin(n)])[:, None]
    return med + f * (TS_ind - med)


def run(split, origin, smoke):
    R = split_rows(split, origin, smoke); elig, st, pools, _, _ = jh.strata_h(R)
    fits, gains_ref = stored(split, origin); params = {k: fits[k] for k in ("COP", "SEP", "STR")}
    q, nreg = calibrate(R, smoke)
    out = dict(split=split, origin=origin, calibration=q, calibration_regions=nreg, seeds={})
    for sd in SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); res = {}
        for k, L in enumerate(EVAL):
            j = R["lags"].index(L); v = te[np.isfinite(R["Y"][te, j])]; pv = pos[v]; y = R["Y"][v, j] * R["stock"][v]; st0 = R["stock"][v]
            S = {a: lag_scen(R, v, E[a][pv], k, j) for a in ARMS[:-1]}; res[f"L{L}"] = {}
            for kind in TYPES:
                rs = SEED + 100 * origin + L
                members, r_storm = groups(R, v, kind, rs); n = np.array([len(mm) for mm in members])
                if len(members) < 30:
                    res[f"L{L}"][kind] = dict(regions=len(members)); continue
                TSd = {a: np.array([S[a][mm].sum(0) for mm in members]) for a in S}; TSd["CONF"] = conf_totals(TSd["IND"], n, q[f"L{L}"])
                TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
                res[f"L{L}"][kind] = score_totals(TSd, TY, T0, r_storm, rs)
                if kind == "cell2":
                    # Proposition B (descriptive): IND and STR coverage by the effective county number n_eff = (sum w)^2 / sum w^2,
                    # w = sd of each county's IND customer draws
                    neff = np.array([S["IND"][mm].std(1).sum() ** 2 / max((S["IND"][mm].std(1) ** 2).sum(), 1e-12) for mm in members])
                    nb = np.digitize(neff, (3.0, 5.0, 8.0)); cv = {a: cover(TSd[a], TY)[0] for a in ("IND", "STR")}
                    res[f"L{L}"]["propB"] = {str(b_): dict(regions=int((nb == b_).sum()), neff_mean=float(neff[nb == b_].mean()) if (nb == b_).any() else None,
                                                           **{f"{a}_coverage90": float(cv[a][nb == b_].mean()) if (nb == b_).any() else None for a in cv})
                                             for b_ in range(4)}
                if smoke and k == 0 and kind == "cell2":
                    med = np.median(TSd["IND"], 1); fq = np.array([q[f"L{L}"][str(b)]["q"] for b in size_bin(n)])
                    c_ok = np.allclose(np.quantile(TSd["CONF"], [.05, .95], axis=1), med + fq * (np.quantile(TSd["IND"], [.05, .95], axis=1) - med))
                    print(f"  smoke {split} origin {origin}: calibration regions {nreg} | bins filled {[q[f'L{L}'][b_]['n'] > 0 for b_ in q[f'L{L}']]}"
                          f" | CONF interval = stretched IND interval {c_ok}", flush=True)
                if kind == "cell2":
                    # (c) counties of the 2-degree regions: IND (= every template's marginals) vs CONF-stretched county draws
                    rows_in = np.concatenate(members); fq = np.concatenate([np.full(len(mm), q[f"L{L}"][str(b)]["q"]) for mm, b in zip(members, size_bin(n))])
                    x = S["IND"][rows_in] / st0[rows_in][:, None]; med = np.median(x, 1)[:, None]; xc = np.clip(med + fq[:, None] * (x - med), 0, 1.5)
                    yf = R["Y"][v, j][rows_in]; cs = r_storm.repeat(n); bs = np.unique(cs); bi = np.searchsorted(bs, cs)
                    ps = lambda z: np.bincount(bi, z, minlength=len(bs))  # noqa: E731
                    one, zero = ps(np.ones(len(yf))), np.zeros(len(bs))
                    res[f"L{L}"]["county"] = dict(rows=int(len(yf)), IND_vs_CONF_crps=boot_gain(ps(crps(x, yf)), ps(crps(xc, yf)), np.random.default_rng(rs + 5)),
                                                  coverage90={a: boot_ratio(ps(cover(z, yf)[0].astype(float)), one, zero, one, np.random.default_rng(rs + 6))
                                                              for a, z in (("IND", x), ("CONF", xc))})
        J = [R["lags"].index(L) for L in TPTS]; v = te[np.isfinite(R["Y"][te][:, J]).all(1)]; pv = pos[v]
        Sw = {a: work_scen(R, v, E[a][pv]) for a in ARMS[:-1]}; yw = work_obs(R, v); st48 = 48.0 * R["stock"][v]; res["workload"] = {}
        for kind in ("cell2", "storm"):
            members, r_storm = groups(R, v, kind, SEED + 100 * origin + 7); n = np.array([len(mm) for mm in members])
            TSd = {a: np.array([Sw[a][mm].sum(0) for mm in members]) for a in Sw}; TSd["CONF"] = conf_totals(TSd["IND"], n, q["work"])
            res["workload"][kind] = score_totals(TSd, np.array([yw[mm].sum() for mm in members]), np.array([st48[mm].sum() for mm in members]),
                                                 r_storm, SEED + 100 * origin + 7)
        rep = max([abs(a - b) for L in EVAL if "gains" in res[f"L{L}"]["cell2"]
                   for a, b in zip(res[f"L{L}"]["cell2"]["gains"]["STR_vs_IND"], gains_ref[str(sd)][f"L{L}"])] or [np.nan])
        out["seeds"][str(sd)] = dict(res, reproduces_stored_STR_vs_IND_maxdiff=rep)
        if smoke:
            print(f"  smoke {split} origin {origin}: workload keys {sorted(res['workload'])} | finite {all(np.isfinite(E[a]).all() for a in ARMS[:-1])}", flush=True)
            return out
        print(f"  {split} origin {origin} seed {sd}: reproduces J4/J11 {rep:.1e} | L48 " + " | ".join(
            f"{kd} STR_vs_CONF {[round(100 * x, 2) for x in res['L48'][kd]['gains']['STR_vs_CONF']]}" for kd in TYPES if "gains" in res["L48"][kd]), flush=True)
        del E
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (M3)", "alpha": ALPHA, "size_bins": BINS, "types": TYPES}
    for sp in SPLITS:
        for org in ORIGINS:
            r = run(sp, org, smoke)
            if not smoke:
                out[f"{sp}_origin_{org}"] = r
    if smoke:
        return
    SD = [str(x) for x in SEEDS]; key = lambda s, o: f"{s}_origin_{o}"  # noqa: E731
    G_ = lambda s, o, sd, kd, c: out[key(s, o)]["seeds"][sd]["L48"][kd]["gains"][c]  # noqa: E731
    al = lambda f: {s: bool(all(f(s, o, sd) for o in ORIGINS for sd in SD)) for s in SPLITS}  # noqa: E731
    rep = max(out[key(s, o)]["seeds"][sd]["reproduces_stored_STR_vs_IND_maxdiff"] for s in SPLITS for o in ORIGINS for sd in SD)
    out["decision"] = {
        "reproduces_J4_J11": bool(rep < 1e-12),                     # all 2-degree region sets have >= 30 regions in the full run
        "M3a_CONF_better_than_STR_cell2_48h": al(lambda s, o, sd: G_(s, o, sd, "cell2", "STR_vs_CONF")[2] < 0),
        "M3a_STR_better_than_CONF_cell2_48h": al(lambda s, o, sd: G_(s, o, sd, "cell2", "STR_vs_CONF")[1] > 0),
        "M3b_STR_better_than_CONF_48h": {kd: al(lambda s, o, sd, kd=kd: "gains" in out[key(s, o)]["seeds"][sd]["L48"][kd]
                                                and G_(s, o, sd, kd, "STR_vs_CONF")[1] > 0) for kd in ("cell4", "storm")},
        "M3c_CONF_scenarios_damage_counties_48h": al(lambda s, o, sd: out[key(s, o)]["seeds"][sd]["L48"]["county"]["IND_vs_CONF_crps"][1] > 0),
        "M3d_STR_better_than_CONF_workload": {kd: al(lambda s, o, sd, kd=kd: out[key(s, o)]["seeds"][sd]["workload"][kd]["gains"]["STR_vs_CONF"][1] > 0)
                                              for kd in ("cell2", "storm")}}
    OUTC.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTC, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
