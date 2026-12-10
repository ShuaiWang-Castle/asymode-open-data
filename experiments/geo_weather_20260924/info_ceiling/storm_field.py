"""Stochastic AsymODE with a latent storm field on the damage rate, two-stage (notes/STORM_FIELD_SCOPE_20261209_ZH.md).
u_it(z_i) = U * sigmoid(logit(u_it / U) + z_i); z_i = a + b*score_i + sigma*eta_i; eta ~ N(0, R_storm), independent across storms.
Host = v1_host_s0 (not retrained). Field parameters are cross-fitted by event fold on the host's held-out predictions."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, logit, ndtr
from scipy.stats import kstest

from geo_evidence import fold_of_unit
from probe import FEAT, RES, ROOT, load_static
from problem_discovery import _bvn
from score_dose import collect

U_CAP, ZGRID, M_ENS, TAUS = 0.515, np.arange(-10.0, 10.0001, 0.25), 200, (.5, .8, .9, .95)


def roll(u, r, y0):
    p = y0.astype(np.float64).copy(); out = np.empty(u.shape)
    for t in range(u.shape[-1]):
        p = np.clip(p + u[..., t] * (1.0 - p) - r[..., t] * p, 0.0, 1.0); out[..., t] = p
    return out


def shift(u, z):
    return U_CAP * expit(logit(np.clip(u / U_CAP, 1e-7, 1 - 1e-7)) + z)


def rho_of(model, th, d):
    if model == "I":
        return np.zeros_like(d)
    if model == "E":
        return np.full_like(d, expit(th[0]))
    if model == "X":
        return expit(th[0]) * np.exp(-d / np.exp(th[1]))
    tot, a = expit(th[0]), expit(th[1])
    return tot * a + tot * (1 - a) * np.exp(-d / np.exp(th[2]))


def pair_loglik(kind_i, kind_j, e_i, e_j, rho):
    """Censored standard-bivariate-normal pair log-likelihood (marginals standardised). kind: 0 exact, -1 below, +1 above;
    for censored units e is the standardised bound."""
    sq = np.sqrt(1 - rho ** 2); ll = np.zeros_like(rho)
    ee = (kind_i == 0) & (kind_j == 0)
    ll[ee] = -np.log(2 * np.pi) - np.log(sq[ee]) - (e_i[ee] ** 2 - 2 * rho[ee] * e_i[ee] * e_j[ee] + e_j[ee] ** 2) / (2 * sq[ee] ** 2)
    for a_, b_, ka, kb in ((e_i, e_j, kind_i, kind_j), (e_j, e_i, kind_j, kind_i)):     # one exact, one censored
        sel = (ka == 0) & (kb != 0)
        cond = (b_[sel] - rho[sel] * a_[sel]) / sq[sel]
        ll[sel] = -0.5 * np.log(2 * np.pi) - a_[sel] ** 2 / 2 + np.where(kb[sel] < 0, log_ndtr(cond), log_ndtr(-cond))
    cc = (kind_i != 0) & (kind_j != 0)
    si, sj = np.where(kind_i[cc] < 0, 1.0, -1.0), np.where(kind_j[cc] < 0, 1.0, -1.0)
    ll[cc] = np.log(np.clip(_bvn(si * e_i[cc], sj * e_j[cc], si * sj * rho[cc]), 1e-300, None))
    return ll


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--structure", required=True, choices=["E", "X", "T"])
    ap.add_argument("--action", default="logit", choices=["logit", "burst", "excess"]); ap.add_argument("--delta", type=float, default=1e-3)
    a = ap.parse_args(); DELTA = a.delta
    tag = a.structure if (a.action == "logit" and DELTA == 1e-3) else f"{a.structure}_{a.action}_d{DELTA:g}"
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, sysv, peak = s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(y); S = peak >= .10; cust = z["cust"].astype(float); fips = z["fips"].astype(str); y0 = z["y0"].astype(float); fold = fold_of_unit(n)
    P, U, R, _, _ = collect("v1_host_s0", n)
    rep = roll(U, R, y0); err = float(np.nanmax(np.abs(rep - P)))
    assert err < 2e-3, f"offline replay does not match the host: {err}"
    score = np.log(np.clip(P.max(1), 0, None) + 1e-3)
    umed = np.median(U, 1, keepdims=True); Bpath = roll(np.minimum(U, umed), R, y0)

    def traj(ii, zz):
        """Trajectories of units ii under latent zz ([len(ii)] or [len(ii), M]) for the chosen action."""
        zz = np.asarray(zz, float); ens = zz.ndim == 2
        uu, rr, yy0 = (U[ii][:, None, :], R[ii][:, None, :], y0[ii][:, None]) if ens else (U[ii], R[ii], y0[ii])
        ze = zz[..., None]
        if a.action == "logit":
            return roll(shift(uu, ze), rr, yy0)                     # broadcasting gives [n_i, M, 144] for ensembles
        if a.action == "burst":
            um = umed[ii][:, None, :] if ens else umed[ii]
            u2 = np.clip(uu + np.expm1(ze) * np.maximum(uu - um, 0), 0, U_CAP)
            return roll(u2, np.broadcast_to(rr, u2.shape), np.broadcast_to(yy0, u2.shape[:-1]))
        bb, pp = (Bpath[ii][:, None, :], P[ii][:, None, :]) if ens else (Bpath[ii], P[ii])
        return np.clip(bb + np.exp(ze) * np.maximum(pp - bb, 0), 0, 1)
    mo = m > 0; valid = mo.any(1)
    # 1. model peak on the grid, peak-matching latent, censoring
    PK = np.empty((n, len(ZGRID)))
    allu = np.arange(n)
    for g, zz in enumerate(ZGRID):
        PK[:, g] = np.where(mo, traj(allu, np.full(n, zz)), -1.0).max(1)
    PK = np.maximum.accumulate(PK, axis=1)
    floor, ceil = PK[:, 0], PK[:, -1]
    kind = np.zeros(n, int); zt = np.empty(n)
    for i in range(n):
        xp = PK[i] + np.arange(len(ZGRID)) * 1e-12
        if peak[i] <= floor[i] + DELTA:
            kind[i] = -1; zt[i] = np.interp(floor[i] + DELTA, xp, ZGRID)
        elif peak[i] >= ceil[i] - DELTA:
            kind[i] = 1; zt[i] = np.interp(ceil[i] - DELTA, xp, ZGRID)
        else:
            zt[i] = np.interp(peak[i], xp, ZGRID)
    # distances within storms
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g_.zfill(5): (a_, b_) for g_, a_, b_ in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}
    Dm = {q: 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[i][:, None] - la[i][None, :]) / 2) ** 2 + np.cos(la[i][:, None]) * np.cos(la[i][None, :]) * np.sin((lo[i][:, None] - lo[i][None, :]) / 2) ** 2)) for q, i in idx.items()}
    starts = {"E": [[-1.0]], "X": [[-1.0, np.log(50)], [-1.0, np.log(300)]], "T": [[-0.5, 0.0, np.log(60)], [-0.5, -1.0, np.log(100)]]}[a.structure]
    rng = np.random.default_rng(20261211)
    fits, county_rows, region_rows = {}, [], []
    for k in range(1, 6):
        tr = (fold != k) & valid
        def neg_tobit(th):
            mu = th[0] + th[1] * score[tr]; sg = np.exp(th[2]); e = (zt[tr] - mu) / sg; kd = kind[tr]
            ll = np.where(kd == 0, -0.5 * e ** 2 - np.log(sg), np.where(kd < 0, log_ndtr(e), log_ndtr(-e)))
            return -float(np.sum(w[tr] * ll))
        mth = minimize(neg_tobit, [0.0, 0.0, 0.0], method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-4, fatol=1e-4)).x
        mu_all = mth[0] + mth[1] * score; sg = float(np.exp(mth[2])); e_all = (zt - mu_all) / sg
        trs = [q for q in systems if fold[idx[q][0]] != k]
        A, B, D_ = [], [], []
        for q in trs:
            ii = idx[q]; iu = np.triu_indices(len(ii), 1); ok = valid[ii[iu[0]]] & valid[ii[iu[1]]]
            A.append(ii[iu[0]][ok]); B.append(ii[iu[1]][ok]); D_.append(Dm[q][iu][ok])
        A, B, D_ = np.concatenate(A), np.concatenate(B), np.concatenate(D_)
        f = lambda th: -float(pair_loglik(kind[A], kind[B], e_all[A], e_all[B], np.clip(rho_of(a.structure, th, D_), 0, .999)).sum())  # noqa: E731
        cth = min((minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-2, maxiter=600)) for x0 in starts), key=lambda r_: r_.fun).x
        fits[k] = dict(a=float(mth[0]), b=float(mth[1]), sigma=sg, structure=a.structure, theta=[float(x) for x in cth],
                       share_censored_below=float(np.mean(kind[tr] < 0)), share_censored_above=float(np.mean(kind[tr] > 0)))
        print(f"fold {k}: a {mth[0]:+.2f} b {mth[1]:+.3f} sigma {sg:.2f} | theta {np.round(cth, 3).tolist()}", flush=True)
        for q in systems:
            if fold[idx[q][0]] != k:
                continue
            ii = idx[q]; ns = len(ii); Rm = rho_of(a.structure, cth, Dm[q]); np.fill_diagonal(Rm, 1.0)
            L = np.linalg.cholesky(Rm + 1e-9 * np.eye(ns))
            eta = {"F": L @ rng.standard_normal((ns, M_ENS)), "F0": rng.standard_normal((ns, M_ENS))}
            ens = {}
            for arm, et in eta.items():
                zz = mu_all[ii][:, None] + sg * et                                   # [ns, M]
                ens[arm] = traj(ii, zz)
            yy, mm = y[ii], m[ii]
            # county level
            for arm, E in ens.items():
                Em = E.mean(1); Es = np.sort(E, axis=1); j = np.arange(1, M_ENS + 1)[None, :, None]
                crps = np.abs(E - yy[:, None, :]).mean(1) - ((2 * j - M_ENS - 1) * Es).sum(1) / M_ENS ** 2
                psev = (np.where(mm[:, None, :] > 0, E, -1).max(2) >= .10).mean(1)
                county_rows.append(pd.DataFrame(dict(unit=ii, arm=arm, sse=(mm * (Em - yy) ** 2).sum(1), crps=(mm * crps).sum(1), brier=(psev - S[ii]) ** 2)))
            county_rows.append(pd.DataFrame(dict(unit=ii, arm="H", sse=(mm * (P[ii] - yy) ** 2).sum(1), crps=(mm * np.abs(P[ii] - yy)).sum(1), brier=np.nan)))
            st = np.array([f_[:2] for f_ in fips[ii]])
            groups = [("all", np.arange(ns))] + [(f"st{u_}", np.where(st == u_)[0]) for u_ in np.unique(st) if (st == u_).sum() >= 3]
            for gname, j_ in groups:
                c = cust[ii][j_]; tot = c.sum(); mk = mm[j_]
                Dobs = (c[:, None] * yy[j_] * mk).sum(0) / tot
                row = dict(system=q, regime=reg[ii[0]], fold=k, group=gname, n=int(len(j_)), CH_obs=float(Dobs.sum()), PK_obs=float(Dobs.max()))
                Dh = (c[:, None] * P[ii][j_] * mk).sum(0) / tot
                row["H_crps_t"] = float(np.abs(Dh - Dobs).mean())
                for qn, obs, val in (("CH", Dobs.sum(), Dh.sum()), ("PK", Dobs.max(), Dh.max())):
                    for tau in TAUS:
                        row[f"H_{qn}_pin{int(tau * 100)}"] = float(tau * max(obs - val, 0) + (1 - tau) * max(val - obs, 0))
                for arm, E in ens.items():
                    Ds = (c[:, None, None] * E[j_] * mk[:, None, :]).sum(0) / tot            # [M, 144]
                    Dss = np.sort(Ds, 0); jj = np.arange(1, M_ENS + 1)[:, None]
                    row[f"{arm}_crps_t"] = float((np.abs(Ds - Dobs[None, :]).mean(0) - ((2 * jj - M_ENS - 1) * Dss).sum(0) / M_ENS ** 2).mean())
                    for qn, obs, sim in (("CH", Dobs.sum(), Ds.sum(1)), ("PK", Dobs.max(), Ds.max(1))):
                        row[f"{arm}_{qn}_pit"] = float(np.mean(sim < obs) + rng.uniform() * np.mean(sim == obs))
                        for lev in (.5, .8, .95):
                            lo_, hi_ = np.quantile(sim, [(1 - lev) / 2, (1 + lev) / 2]); row[f"{arm}_{qn}_cov{int(lev * 100)}"] = bool(lo_ <= obs <= hi_)
                        for tau in TAUS:
                            Q = np.quantile(sim, tau); row[f"{arm}_{qn}_pin{int(tau * 100)}"] = float(tau * max(obs - Q, 0) + (1 - tau) * max(Q - obs, 0))
                region_rows.append(row)
    CR, RG = pd.concat(county_rows), pd.DataFrame(region_rows)
    CR.to_csv(RES / f"storm_field_{tag}_county.csv", index=False); RG.to_csv(RES / f"storm_field_{tag}_region.csv", index=False)
    (RES / f"storm_field_{tag}_fits.json").write_text(json.dumps(fits, indent=1) + "\n")
    # summaries with storm-cluster bootstrap within regime
    sys_reg = {q: reg[idx[q][0]] for q in systems}; by_reg = {}
    for q in systems:
        by_reg.setdefault(sys_reg[q], []).append(q)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    out = {"fits": fits, "replay_max_abs_err": err, "units_without_observed_hours": int((~valid).sum()), "county": {}, "region": {}}
    CR["system"] = sysv[CR["unit"].to_numpy()]; CR["w"] = w[CR["unit"].to_numpy()]
    for met in ("sse", "crps", "brier"):
        piv = CR.assign(v=CR[met] * CR["w"]).pivot_table(index="system", columns="arm", values="v", aggfunc="sum")
        res = {}
        for a_, b_ in (("F", "F0"), ("F", "H"), ("F0", "H")):
            if a_ not in piv.columns or b_ not in piv.columns or piv[b_].fillna(0).abs().sum() == 0:
                continue
            pt = float(piv[a_].sum() / piv[b_].sum() - 1); bs = [float(piv[a_].reindex(d).sum() / piv[b_].reindex(d).sum() - 1) for d in draws]
            res[f"{a_} vs {b_}"] = [pt, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        out["county"][met] = res
    for lvl, D in (("storm", RG[RG.group == "all"]), ("storm_x_state", RG[RG.group != "all"])):
        res = {"groups": int(len(D))}
        g = D.groupby("system")
        def ratio(col_a, col_b):
            sa, sb = g[col_a].sum(), g[col_b].sum()
            pt = float(sa.sum() / sb.sum() - 1); bs = [float(sa.reindex(d).sum() / sb.reindex(d).sum() - 1) for d in draws]
            return [pt, float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
        res["crps_t"] = {f"{a_} vs {b_}": ratio(f"{a_}_crps_t", f"{b_}_crps_t") for a_, b_ in (("F", "F0"), ("F", "H"), ("F0", "H"))}
        for qn in ("CH", "PK"):
            for arm in ("F", "F0"):
                res[f"{arm}_{qn}"] = dict(cov50=float(D[f"{arm}_{qn}_cov50"].mean()), cov80=float(D[f"{arm}_{qn}_cov80"].mean()), cov95=float(D[f"{arm}_{qn}_cov95"].mean()),
                                          pit_ks=float(kstest(D[f"{arm}_{qn}_pit"], "uniform").statistic))
            for tau in TAUS:
                res[f"{qn}_pin{int(tau * 100)}"] = {f"{a_} vs {b_}": ratio(f"{a_}_{qn}_pin{int(tau * 100)}", f"{b_}_{qn}_pin{int(tau * 100)}") for a_, b_ in (("F", "F0"), ("F", "H"), ("F0", "H"))}
        out["region"][lvl] = res
    cat = np.where(peak >= .10, "severe", np.where(peak >= .02, "moderate", "quiet"))
    CR["cat"] = cat[CR["unit"].to_numpy()]
    gc = CR.assign(c=CR["crps"] * CR["w"]).groupby(["cat", "arm"])["c"].sum().unstack("arm")
    out["county"]["crps_by_category_vs_H"] = {c_: dict(F=float(gc.loc[c_, "F"] / gc.loc[c_, "H"] - 1), F0=float(gc.loc[c_, "F0"] / gc.loc[c_, "H"] - 1)) for c_ in gc.index}
    stg = RG[RG.group == "all"]
    out["region"]["storm_pit_location"] = {f"{arm}_{qn}": dict(mean_pit=float(stg[f"{arm}_{qn}_pit"].mean()), below_2p5=float(np.mean(stg[f"{arm}_{qn}_pit"] < .025)), above_97p5=float(np.mean(stg[f"{arm}_{qn}_pit"] > .975))) for arm in ("F", "F0") for qn in ("CH", "PK")}
    (RES / f"storm_field_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    f2 = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print("variant", tag, "| replay max abs err", err)
    print("county CRPS by category vs H", {k_: {kk: f"{100 * vv:+.1f}%" for kk, vv in v.items()} for k_, v in out["county"]["crps_by_category_vs_H"].items()})
    print("storm PIT location", {k_: {kk: round(vv, 2) for kk, vv in v.items()} for k_, v in out["region"]["storm_pit_location"].items()})
    for met, v in out["county"].items():
        if met == "crps_by_category_vs_H":
            continue
        print("county", met, {k_: f2(x) for k_, x in v.items()})
    for lvl, v in out["region"].items():
        if lvl == "storm_pit_location":
            continue
        print(lvl, "groups", v["groups"], "| hourly-total CRPS", {k_: f2(x) for k_, x in v["crps_t"].items()})
        for qn in ("CH", "PK"):
            for arm in ("F", "F0"):
                x = v[f"{arm}_{qn}"]; print(f"   {arm:2s} {qn}: cov50 {x['cov50']:.2f} cov80 {x['cov80']:.2f} cov95 {x['cov95']:.2f} KS {x['pit_ks']:.3f}")
            for tau in TAUS:
                print(f"   {qn} pinball τ{int(tau * 100)}:", {k_: f2(x) for k_, x in v[f'{qn}_pin{int(tau * 100)}'].items()})


if __name__ == "__main__":
    main()
