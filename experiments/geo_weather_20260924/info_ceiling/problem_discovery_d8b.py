"""D8b (notes/PROBLEM_DISCOVERY_SCOPE_20261209_ZH.md): online storm-field update at mid-storm.

Latent l = log(peak + 0.001), censored below at peak < 0.1%; marginal mu = a_regime + b * host score, common sigma (weighted
Tobit); storm field E (storm-wide constant) or X (exponential) on the standardised latent, fitted by pairwise censored
composite likelihood on training storms. Cross-fitted by event fold. For each held-out storm: t_c = median hour of the host's
largest damage rate, forecast time T_c = t_c + 12 h. Evaluation set = counties with host time after t_c, max outage < 1% up
to T_c, observed after T_c. Conditioning = every other county, from observations up to T_c only.
Arms: P0 marginal, P1E / P1X conditional (Gibbs for censored conditioning units), C_reg storm-type climatology,
C_ana online statistical analog (10 nearest training groups by early hit and severe shares)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, ndtr, ndtri

from geo_evidence import fold_of_unit
from probe import FEAT, OUT, RES, ROOT, load_static
from score_dose import collect
from storm_field import pair_loglik, rho_of

D0, CEN, SEV, HIT, LAG, TMAX = 1e-3, 1e-3, 0.10, 0.01, 12, 120
TAUS, CHAINS, SWEEPS, BURN, K_ANA = (.5, .8, .9, .95), 1000, 200, 150, 10


def trunc_below(mean, sd, b, rng):
    """X ~ N(mean, sd^2) given X <= b (vectorised; exponential tail approximation beyond 6 sd)."""
    a = (b - mean) / sd; u = rng.random(a.shape)
    x = np.where(a > -6, ndtri(np.clip(u * ndtr(a), 1e-300, 1 - 1e-16)), a - rng.exponential(size=a.shape) / np.maximum(-a, 1e-6))
    return mean + sd * np.minimum(x, a)


def trunc_above(mean, sd, b, rng):
    return -trunc_below(-mean, sd, -b, rng)


def crps_ens(E, y):
    """E [k, M] samples, y [k] -> CRPS [k]."""
    Es = np.sort(E, 1); M = E.shape[1]; j = np.arange(1, M + 1)[None, :]
    return np.abs(E - y[:, None]).mean(1) - ((2 * j - M - 1) * Es).sum(1) / M ** 2


def conditional_draws(R, obs_kind, obs_val, cond, tgt, rng):
    """Standardised latent with correlation R. cond units: kind 0 exact (value), -1 below bound, +1 above bound.
    Returns draws of the target units [len(tgt), CHAINS]."""
    Rcc = R[np.ix_(cond, cond)] + 1e-8 * np.eye(len(cond)); Q = np.linalg.inv(Rcc)
    kd, bv = obs_kind[cond], obs_val[cond]
    E = np.repeat(bv[:, None], CHAINS, 1).astype(float)
    E[kd < 0] -= 0.5; E[kd > 0] += 0.5
    cen = np.where(kd != 0)[0]; qd = np.diag(Q)
    for sweep in range(SWEEPS if len(cen) else 0):
        for j in cen:
            mean = -(Q[j] @ E - qd[j] * E[j]) / qd[j]; sd = 1.0 / np.sqrt(qd[j])
            E[j] = trunc_below(mean, sd, np.full(CHAINS, bv[j]), rng) if kd[j] < 0 else trunc_above(mean, sd, np.full(CHAINS, bv[j]), rng)
    Rtc = R[np.ix_(tgt, cond)]; A = Rtc @ Q
    mu = A @ E; C = R[np.ix_(tgt, tgt)] - A @ Rtc.T
    L = np.linalg.cholesky(C + 1e-8 * np.eye(len(tgt)))
    return mu + L @ rng.standard_normal((len(tgt), CHAINS))


def main() -> None:
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, sysv, peak = s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(peak); cust = z["cust"].astype(float); fips = z["fips"].astype(str); fold = fold_of_unit(n)
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; sys_reg = {q: reg[idx[q][0]] for q in systems}
    Dm = {q: 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[i][:, None] - la[i][None, :]) / 2) ** 2 + np.cos(la[i][:, None]) * np.cos(la[i][None, :]) * np.sin((lo[i][:, None] - lo[i][None, :]) / 2) ** 2)) for q, i in idx.items()}
    P = collect("v1_host_s0", n)[0]; score = np.log(np.clip(P.max(1), 0, None) + 1e-3)
    hp = np.load(OUT / "host_parts_v1_host_s0.npz"); assert np.allclose(hp["P"], P, equal_nan=True)
    th = np.nanargmax(hp["u"], 1)
    lp = np.log(np.clip(peak, 0, None) + D0); cl = np.log(CEN + D0)
    kind_full = np.where(peak < CEN, -1, 0); val_full = np.where(kind_full < 0, cl, lp)
    regs = sorted(np.unique(reg)); ri = np.array([regs.index(r) for r in reg]); nr = len(regs)
    S = peak >= SEV
    rng = np.random.default_rng(20261212)
    fits, county_rows, group_rows = {}, [], []
    for k in range(1, 6):
        tr = fold != k

        def nll(t):
            mu = t[ri[tr]] + t[nr] * score[tr]; sg = np.exp(t[nr + 1]); e = (val_full[tr] - mu) / sg
            return -float(np.sum(w[tr] * np.where(kind_full[tr] == 0, -0.5 * e ** 2 - np.log(sg), log_ndtr(e))))
        t_ = minimize(nll, np.r_[np.full(nr, -3.0), 0.5, 0.5], method="L-BFGS-B").x
        mu_all = t_[ri] + t_[nr] * score; sg = float(np.exp(t_[nr + 1])); e_all = (val_full - mu_all) / sg
        A, B, D_ = [], [], []
        for q in systems:
            if fold[idx[q][0]] == k:
                continue
            ii = idx[q]; iu = np.triu_indices(len(ii), 1); A.append(ii[iu[0]]); B.append(ii[iu[1]]); D_.append(Dm[q][iu])
        A, B, D_ = np.concatenate(A), np.concatenate(B), np.concatenate(D_)
        thf = {}
        for mdl, starts in (("E", [[-1.0]]), ("X", [[-1.0, np.log(50)], [-1.0, np.log(300)]])):
            f = lambda tt, mdl=mdl: -float(pair_loglik(kind_full[A], kind_full[B], e_all[A], e_all[B], np.clip(rho_of(mdl, tt, D_), 0, .999)).sum())  # noqa: E731
            thf[mdl] = min((minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-2, maxiter=600)) for x0 in starts), key=lambda r_: r_.fun).x
        fits[k] = dict(intercepts={r: float(t_[j]) for j, r in enumerate(regs)}, slope=float(t_[nr]), sigma=sg,
                       E_c0=float(expit(thf["E"][0])), X_c=float(expit(thf["X"][0])), X_range_km=float(np.exp(thf["X"][1])))
        print(f"fold {k}:", {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in fits[k].items() if kk != "intercepts"}, flush=True)
        for q in systems:
            if fold[idx[q][0]] != k:
                continue
            ii = idx[q]; nq = len(ii); tq = th[ii]; tc = float(np.median(tq)); Tc = int(np.floor(tc)) + LAG
            if Tc > TMAX:
                continue
            mm = m[ii, :Tc + 1] > 0; yy = y[ii, :Tc + 1]
            Mx = np.where(mm, yy, -np.inf).max(1); Mx = np.where(np.isfinite(Mx), Mx, 0.0)
            lastt = np.where(mm.any(1), mm.shape[1] - 1 - np.argmax(mm[:, ::-1], 1), -1)
            ylast = np.where(lastt >= 0, yy[np.arange(nq), np.maximum(lastt, 0)], 0.0)
            after = (m[ii, Tc + 1:] > 0).any(1)
            early = tq <= tc; late = ~early
            ev = late & (Mx < HIT) & after
            if ev.sum() == 0 or (~ev).sum() == 0:
                continue
            kind = np.zeros(nq, int); bound = np.zeros(nq)
            lM = np.log(Mx + D0)
            kind[(Mx >= CEN) & (ylast >= 0.8 * Mx)] = 1                     # still near its maximum: lower bound
            kind[Mx < CEN] = -1                                                # nothing yet: below the censoring level
            kind[late & (Mx >= HIT)] = 1                                        # late but already out: lower bound
            kind[late & ~after & (Mx < HIT)] = np.where(Mx[late & ~after & (Mx < HIT)] >= CEN, 0, -1)   # window over: final
            bound = np.where(kind < 0, cl, lM)
            mu_q = mu_all[ii]; ob = (bound - mu_q) / sg
            cond, tgt = np.where(~ev)[0], np.where(ev)[0]
            draws = {"P0": rng.standard_normal((len(tgt), CHAINS))}
            for mdl in ("E", "X"):
                R = rho_of(mdl, thf[mdl], Dm[q]); np.fill_diagonal(R, 1.0)
                draws[f"P1{mdl}"] = conditional_draws(R, kind, ob, cond, tgt, rng)
            gi = ii[tgt]; st_ = np.array([f_[:2] for f_ in fips[gi]])
            for arm, Z in draws.items():
                pk = np.clip(np.exp(mu_q[tgt][:, None] + sg * Z) - D0, 0, 1); Ss = pk >= SEV; ps = Ss.mean(1)
                cr = crps_ens(np.log(pk + D0), lp[gi])
                for j, u_ in enumerate(gi):
                    county_rows.append(dict(system=q, regime=reg[u_], fold=k, unit=int(u_), arm=arm, w=w[u_], S=bool(S[u_]), p_sev=float(ps[j]),
                                            brier=float((ps[j] - S[u_]) ** 2), crps_logpeak=float(cr[j])))
                for gname, jj in [("all", np.arange(len(gi)))] + [(f"st{u}", np.where(st_ == u)[0]) for u in np.unique(st_) if (st_ == u).sum() >= 3]:
                    N = Ss[jj].sum(0).astype(float); K = (cust[gi][jj][:, None] * Ss[jj]).sum(0) / cust[gi][jj].sum()
                    row = dict(system=q, regime=reg[ii[0]], fold=k, group=gname, arm=arm, n=int(len(jj)), obsN=float(S[gi][jj].sum()),
                               obsK=float((cust[gi][jj] * S[gi][jj]).sum() / cust[gi][jj].sum()))
                    for qn, sim in (("N", N), ("K", K)):
                        obs = row[f"obs{qn}"]
                        for tau in TAUS:
                            Qv = np.quantile(sim, tau); row[f"{qn}_pin{int(tau * 100)}"] = float(tau * max(obs - Qv, 0) + (1 - tau) * max(Qv - obs, 0))
                        for lev in (.8, .95):
                            lo_, hi_ = np.quantile(sim, [(1 - lev) / 2, (1 + lev) / 2]); row[f"{qn}_cov{int(lev * 100)}"] = bool(lo_ - 1e-12 <= obs <= hi_ + 1e-12)
                    if arm == "P0":                     # early shares of the group's state (or the storm) for the analog
                        ee = early & ((np.array([f_[:2] for f_ in fips[ii]]) == gname[2:]) if gname != "all" else True)
                        if ee.sum() == 0:
                            ee = early
                        row["early_hit"] = float(np.mean(Mx[ee] >= HIT)); row["early_sev"] = float(np.mean(Mx[ee] >= SEV))
                    group_rows.append(row)
        print(f"fold {k} done: storms {len({r['system'] for r in group_rows if r['fold'] == k})}, eval units {sum(1 for r in county_rows if r['fold'] == k and r['arm'] == 'P0')}", flush=True)
    CR, GR = pd.DataFrame(county_rows), pd.DataFrame(group_rows)
    CR.to_csv(RES / "problem_discovery_d8b_county.csv", index=False); GR.to_csv(RES / "problem_discovery_d8b_groups.csv", index=False)
    (RES / "problem_discovery_d8b_fits.json").write_text(json.dumps(fits, indent=1) + "\n")
    # climatology and analog references
    base = GR[GR.arm == "P0"].copy(); base["lvl"] = np.where(base.group == "all", "system", "state"); base["share"] = base.obsN / base.n
    refs = []
    for _, r in base.iterrows():
        trn = base[(base.fold != r.fold) & (base.lvl == r.lvl)]
        reg_tr = trn[trn.regime == r.regime]
        dist = np.hypot(trn.early_hit - r.early_hit, trn.early_sev - r.early_sev); ana = trn.loc[dist.nsmallest(K_ANA).index]
        for arm, ref in (("C_reg", reg_tr), ("C_ana", ana)):
            row = dict(system=r.system, regime=r.regime, fold=r.fold, group=r.group, arm=arm, n=r.n, obsN=r.obsN, obsK=r.obsK)
            for qn, sim in (("N", r.n * ref.share.values), ("K", ref.obsK.values)):
                obs = row[f"obs{qn}"]
                for tau in TAUS:
                    Qv = np.quantile(sim, tau); row[f"{qn}_pin{int(tau * 100)}"] = float(tau * max(obs - Qv, 0) + (1 - tau) * max(Qv - obs, 0))
                for lev in (.8, .95):
                    lo_, hi_ = np.quantile(sim, [(1 - lev) / 2, (1 + lev) / 2]); row[f"{qn}_cov{int(lev * 100)}"] = bool(lo_ - 1e-12 <= obs <= hi_ + 1e-12)
            refs.append(row)
    G = pd.concat([GR.drop(columns=["early_hit", "early_sev"], errors="ignore"), pd.DataFrame(refs)], ignore_index=True)
    G.to_csv(RES / "problem_discovery_d8b_groups.csv", index=False)
    # comparisons
    by_reg = {}
    for q in sorted(G.system.unique()):
        by_reg.setdefault(sys_reg[q], []).append(q)
    draws_b = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    out = {"fits": fits, "storms": int(G.system.nunique()), "eval_units": int((CR.arm == "P0").sum()), "eval_severe": int(CR[CR.arm == "P0"].S.sum()), "levels": {}}

    def ratio(tab, a, b):
        gs = tab.groupby("system")[[a, b]].sum(); pt = float(gs[a].sum() / gs[b].sum() - 1)
        bs = [float(gs[a].reindex(d).sum() / gs[b].reindex(d).sum() - 1) for d in draws_b]
        return [pt, float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
    for lvl, sel in (("system", G.group == "all"), ("system_x_state", G.group != "all")):
        Gl = G[sel]; res = {"groups": int(Gl[Gl.arm == "P0"].shape[0])}
        piv = {c: Gl.pivot_table(index=["system", "group"], columns="arm", values=c).reset_index() for c in [f"{qn}_pin{int(t * 100)}" for qn in ("N", "K") for t in TAUS]}
        for c, pv in piv.items():
            for a, b in (("P1X", "C_reg"), ("P1X", "C_ana"), ("P1X", "P0"), ("P1X", "P1E"), ("P1E", "P0"), ("C_ana", "C_reg"), ("P0", "C_reg")):
                res[f"{a} vs {b} {c}"] = ratio(pv, a, b)
        for arm in ("P0", "P1E", "P1X", "C_reg", "C_ana"):
            ga = Gl[Gl.arm == arm]; res[f"coverage {arm}"] = {f"{qn}_cov{lv}": float(ga[f"{qn}_cov{lv}"].mean()) for qn in ("N", "K") for lv in (80, 95)}
        out["levels"][lvl] = res
    cp = {c: CR.pivot_table(index=["system", "unit"], columns="arm", values=c).reset_index() for c in ("brier", "crps_logpeak")}
    wmap = CR.drop_duplicates("unit").set_index("unit").w
    out["county"] = {}
    for c, pv in cp.items():
        for arm in ("P0", "P1E", "P1X"):
            pv[arm] = pv[arm] * pv.unit.map(wmap).values
        for a, b in (("P1X", "P0"), ("P1X", "P1E"), ("P1E", "P0")):
            out["county"][f"{a} vs {b} {c}"] = ratio(pv, a, b)
    (RES / "problem_discovery_d8b.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"storms {out['storms']}, evaluation county-events {out['eval_units']} ({out['eval_severe']} severe)")
    for lvl, res in out["levels"].items():
        print("==", lvl, res["groups"], "groups")
        for kk, v in res.items():
            if isinstance(v, list) and ("pin50" in kk or "pin90" in kk):
                print(f"  {kk}: {100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]")
        for arm in ("P0", "P1E", "P1X", "C_reg", "C_ana"):
            print(f"  coverage {arm}:", {kk: round(v, 2) for kk, v in res[f"coverage {arm}"].items()})
    for kk, v in out["county"].items():
        print(f"county {kk}: {100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]")


if __name__ == "__main__":
    main()
