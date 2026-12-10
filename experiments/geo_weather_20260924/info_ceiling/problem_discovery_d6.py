"""D6: which latent dependence structure does the storm field need (independent / storm-wide / exponential / two-scale),
and what is it worth for a quantile (newsvendor) decision. notes/PROBLEM_DISCOVERY_SCOPE_20261209_ZH.md, section D6."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import kstest
from sklearn.linear_model import LogisticRegression

from geo_evidence import fold_of_unit
from probe import FEAT, RES, ROOT, load_static
from problem_discovery import _bvn
from score_dose import collect

NSIM, TAUS = 4000, (.5, .8, .9, .95)


def main() -> None:
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    reg, sysv, peak = s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(peak); S = peak >= .10; cust = z["cust"].astype(float); fips = z["fips"].astype(str); fold = fold_of_unit(n)
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}
    Dm = {q: 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[i][:, None] - la[i][None, :]) / 2) ** 2 + np.cos(la[i][:, None]) * np.cos(la[i][None, :]) * np.sin((lo[i][:, None] - lo[i][None, :]) / 2) ** 2)) for q, i in idx.items()}
    P = collect("v1_host_s0", n)[0]; sc = np.log(np.clip(P.max(1), 0, None) + 1e-3)
    p = np.empty(n)
    for k in range(1, 6):
        tr = fold != k
        p[fold == k] = LogisticRegression(C=1e6).fit(sc[tr, None], S[tr]).predict_proba(sc[fold == k, None])[:, 1]
    p = np.clip(p, 1e-5, 1 - 1e-5); h = ndtri(p)

    def rho_of(model, th, d):
        if model == "I":
            return np.zeros_like(d)
        if model == "E":
            return np.full_like(d, expit(th[0]))
        if model == "X":
            return expit(th[0]) * np.exp(-d / np.exp(th[1]))
        tot, a = expit(th[0]), expit(th[1])
        return tot * a + tot * (1 - a) * np.exp(-d / np.exp(th[2]))

    def pairs(sys_list):
        out = []
        for q in sys_list:
            ii = idx[q]; iu = np.triu_indices(len(ii), 1)
            out.append((np.full(len(iu[0]), q), ii[iu[0]], ii[iu[1]], Dm[q][iu]))
        return [np.concatenate([o[j] for o in out]) for j in range(4)]

    def pair_ll(model, th, a, b, d):
        rho = np.clip(rho_of(model, th, d), 0, .999); p11 = _bvn(h[a], h[b], rho) if model != "I" else p[a] * p[b]
        pr = np.where(S[a] & S[b], p11, np.where(S[a], p[a] - p11, np.where(S[b], p[b] - p11, 1 - p[a] - p[b] + p11)))
        return np.log(np.clip(pr, 1e-12, None))
    starts = {"E": [[-1.0]], "X": [[-1.0, np.log(50)], [-1.0, np.log(300)]], "T": [[-0.5, 0.0, np.log(60)], [-0.5, -1.0, np.log(100)]]}
    fits, held_ll, rows, sub_rows = {}, [], [], []
    rng = np.random.default_rng(20261210)
    for k in range(1, 6):
        tr = [q for q in systems if fold[idx[q][0]] != k]; te = [q for q in systems if fold[idx[q][0]] == k]
        _, a, b, d = pairs(tr)
        th = {"I": np.array([])}
        for mdl, st in starts.items():
            res = min((minimize(lambda t_: -float(pair_ll(mdl, t_, a, b, d).sum()), x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-2, maxiter=600)) for x0 in st), key=lambda r_: r_.fun)
            th[mdl] = res.x
        fits[k] = {mdl: [float(x) for x in t_] for mdl, t_ in th.items()}
        qq, a, b, d = pairs(te)
        held_ll.append(pd.DataFrame({"system": qq, **{mdl: pair_ll(mdl, th[mdl], a, b, d) for mdl in ("I", "E", "X", "T")}}))
        for q in te:
            ii = idx[q]; m_ = len(ii); st_ = np.array([f[:2] for f in fips[ii]])
            lat = {"I": rng.standard_normal((m_, NSIM))}
            g = rng.standard_normal(NSIM); c0 = expit(th["E"][0]); lat["E"] = np.sqrt(c0) * g[None, :] + np.sqrt(1 - c0) * rng.standard_normal((m_, NSIM))
            for mdl in ("X", "T"):
                R = rho_of(mdl, th[mdl], Dm[q]); np.fill_diagonal(R, 1.0)
                lat[mdl] = np.linalg.cholesky(R + 1e-9 * np.eye(m_)) @ rng.standard_normal((m_, NSIM))
            groups = [("all", np.arange(m_))] + [(f"st{u}", np.where(st_ == u)[0]) for u in np.unique(st_) if (st_ == u).sum() >= 3]
            for gname, j in groups:
                obsN = float(S[ii][j].sum()); obsK = float((cust[ii][j] * S[ii][j]).sum() / cust[ii][j].sum())
                row = dict(system=q, regime=reg[ii[0]], fold=k, group=gname, n=int(len(j)), obsN=obsN, obsK=obsK)
                for mdl, L_ in lat.items():
                    Ss = L_[j] <= h[ii][j][:, None]; N = Ss.sum(0).astype(float); K = (cust[ii][j][:, None] * Ss).sum(0) / cust[ii][j].sum()
                    for qn, obs, sim in (("N", obsN, N), ("K", obsK, K)):
                        lt, eq = np.mean(sim < obs - 1e-12), np.mean(np.abs(sim - obs) <= 1e-12)
                        row[f"{mdl}_{qn}_pit"] = float(lt + rng.uniform() * eq); row[f"{mdl}_{qn}_mean"] = float(sim.mean()); row[f"{mdl}_{qn}_var"] = float(sim.var())
                        for lev in (.5, .8, .95):
                            lo_, hi_ = np.quantile(sim, [(1 - lev) / 2, (1 + lev) / 2]); row[f"{mdl}_{qn}_cov{int(lev * 100)}"] = bool(lo_ - 1e-12 <= obs <= hi_ + 1e-12)
                        for tau in TAUS:
                            Q = np.quantile(sim, tau); row[f"{mdl}_{qn}_pin{int(tau * 100)}"] = float(tau * max(obs - Q, 0) + (1 - tau) * max(Q - obs, 0))
                    row[f"{mdl}_N_logscore"] = float(-np.log(max(np.mean(N == obsN), 1 / (2 * NSIM))))
                (rows if gname == "all" else sub_rows).append(row)
    HL = pd.concat(held_ll); df, sub = pd.DataFrame(rows), pd.DataFrame(sub_rows)
    HL.groupby("system")[["I", "E", "X", "T"]].agg(["sum", "count"]).to_csv(RES / "problem_discovery_d6_paircl.csv")
    (RES / "problem_discovery_d6_fits.json").write_text(json.dumps(fits, indent=1) + "\n")
    df.to_csv(RES / "problem_discovery_d6_systems.csv", index=False); sub.to_csv(RES / "problem_discovery_d6_substate.csv", index=False)
    sys_reg = {q: reg[idx[q][0]] for q in systems}; by_reg = {}
    for q in systems:
        by_reg.setdefault(sys_reg[q], []).append(q)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    out = {"fits_by_fold": fits, "pair_cl": {}, "totals": {}}
    agg = HL.groupby("system")[["I", "E", "X", "T"]].agg(["sum", "count"])
    for a_, b_ in (("E", "I"), ("X", "I"), ("T", "I"), ("T", "E"), ("T", "X")):
        diff = (agg[(a_, "sum")] - agg[(b_, "sum")]); cnt = agg[(a_, "count")]
        pt = float(diff.sum() / cnt.sum()); bs = [float(diff.reindex(dr).sum() / cnt.reindex(dr).sum()) for dr in draws]
        out["pair_cl"][f"{a_} vs {b_}"] = dict(mean_loglik_gain_per_pair=pt, ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
    for lvl, D in (("system", df), ("system_x_state", sub)):
        res_ = {"groups": int(len(D))}
        for mdl in ("I", "E", "X", "T"):
            for qn in ("N", "K"):
                x = dict(cov50=float(D[f"{mdl}_{qn}_cov50"].mean()), cov80=float(D[f"{mdl}_{qn}_cov80"].mean()), cov95=float(D[f"{mdl}_{qn}_cov95"].mean()),
                         pit_ks=float(kstest(D[f"{mdl}_{qn}_pit"], "uniform").statistic), dispersion=float(((D[f"obs{qn}"] - D[f"{mdl}_{qn}_mean"]) ** 2).sum() / D[f"{mdl}_{qn}_var"].sum()))
                for tau in (TAUS if mdl != "I" else ()):
                    col = f"{mdl}_{qn}_pin{int(tau * 100)}"; base = f"I_{qn}_pin{int(tau * 100)}"
                    gs = D.groupby("system")[[col, base]].sum()
                    pt = float(gs[col].sum() / gs[base].sum() - 1)
                    bs = [float(gs[col].reindex(dr).sum() / gs[base].reindex(dr).sum() - 1) for dr in draws]
                    x[f"pinball{int(tau * 100)}_vs_I"] = [pt, float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
                res_[f"{mdl}_{qn}"] = x
            res_[f"{mdl}_N_logscore"] = float(D[f"{mdl}_N_logscore"].mean())
        out["totals"][lvl] = res_
    (RES / "problem_discovery_d6.json").write_text(json.dumps(out, indent=1) + "\n")
    print("fits (fold: model -> params)")
    for k, v in fits.items():
        e = expit(v["E"][0]); x0, xl = expit(v["X"][0]), np.exp(v["X"][1]); tt, ta, tl = expit(v["T"][0]), expit(v["T"][1]), np.exp(v["T"][2])
        print(f"  fold {k}: E c0 {e:.2f} | X c {x0:.2f} range {xl:.0f} | T storm-wide {tt * ta:.2f} + local {tt * (1 - ta):.2f} range {tl:.0f}")
    for k_, v in out["pair_cl"].items():
        print(f"pair CL {k_}: {v['mean_loglik_gain_per_pair'] * 1e3:+.3f} e-3 per pair [{v['ci95'][0] * 1e3:+.3f}, {v['ci95'][1] * 1e3:+.3f}]")
    for lvl, v in out["totals"].items():
        print(lvl, "groups", v["groups"])
        for mdl in ("I", "E", "X", "T"):
            for qn in ("N", "K"):
                x = v[f"{mdl}_{qn}"]
                pins = " ".join(f"τ{t_[8:]} {100 * x[t_][0]:+.1f}% [{100 * x[t_][1]:+.1f},{100 * x[t_][2]:+.1f}]" for t_ in x if t_.startswith("pinball") and mdl != "I")
                print(f"  {mdl} {qn}: cov50 {x['cov50']:.2f} cov80 {x['cov80']:.2f} cov95 {x['cov95']:.2f} KS {x['pit_ks']:.3f} disp {x['dispersion']:.2f} | {pins}")
            print(f"  {mdl} N logscore {v[f'{mdl}_N_logscore']:.3f}")


if __name__ == "__main__":
    main()
