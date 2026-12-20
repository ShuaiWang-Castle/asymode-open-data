"""J29 (notes/SCC_20261220_ZH.md): the calibrated correlogram copula (C3) on the two held-out periods untouched by its development,
J4 (fit 2018-22, test 2023-25) and J11 (fit 2018-25, test 2014-17). Peak origin, scenario seeds 0 and 1, 48 h workload
(customer-hours, trapezoid on 0-48 h). C3 was developed on 2018-22 only (TX30-TX32, explore_hybrid/scc_dev.py).
  C3       county draws of the margin are re-paired across counties, whole four-lead trajectories at a time: each county's draws are
           sorted by their workload, scenario m takes the draw whose rank equals the rank of S[c, m], S ~ N(0, C), C[c, c'] =
           a exp(-d / l) + b (unit diagonal); a, l, b fitted by weighted least squares to binned pair products of the training rows'
           normal scores (PIT of the observed workload within the row's own out-of-fold analog draws; same-storm pairs <= 300 km).
           Then one pooled split-conformal stretch of the regional totals about their median.
Baselines (same family; all on the same county draws): IND (independent pairing); CONF (Mondrian split conformal on IND totals,
bins 5-6, 7-9, 10-14, 15+, a bin with < 20 calibration regions uses the pooled factor); CONF1 (pooled); CQR (additive CQR score on
IND totals normalized by 48 h x customers out); COCQR (CoCopula-style: C3's copula totals with the additive CQR correction); NFC
(GPVar-style) and ATC (TACTiS-2-style) with J21's weights and J26's stored latent ranks (per-lead re-pairing); ATCC (ATC + Mondrian
conformal). Ablations: C3R (C3 without the conformal step), C3P (paired null: C3 with county locations permuted within the storm,
its own conformal factor), C3L (C3's latent re-pairing each lead separately), DEC (IND totals stretched by q sqrt(DE_A), the
closed-form design effect of the same correlogram, regions independent), STR (the four-constant template of J4 / J11, per lead).
Calibration of every conformal arm: cross-fitted over two random halves of the test storms (J21's halves), each region's factor
from the other half's 2-degree regions; 4-degree regions and whole storms use the same factors (not calibrated on them).
Readings: coverage, width, Winkler at alpha 0.05 / 0.10 / 0.15 / 0.20 (normalized by 48 h x customers out at the origin) on 2-degree
regions, 4-degree regions and whole storms, coverage by size bin; regional CRPS of the alpha 0.10 scenario totals; the staging LP
(p = 10, t = 5; seed 0 also the J22 grid) with pooled regret sum(cost - oracle) / sum(oracle) and mean per-storm relative regret;
storm bootstrap (B = 2000). Margins: AN (J26's analog margin, primary) and POOL (J4's residual pool; IND, CONF, C3, DEC only).
  python scc_test.py smoke          few storms of J4: shapes and checks only, no readings
  python scc_test.py run J4|J11     -> nfc_parts/J29_{split}.json
  python scc_test.py collect        -> results/v1/info_ceiling/scc_test.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_an as jan  # noqa: E402
import joint_an_decision as jxa  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import scc  # noqa: E402
from joint_decision import C_STAGE, GRID, PRIMARY, TPTS, WTS, boot_gain, realized, solve  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import regions  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED, crps  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTT = RES / "scc_test.json"
SPLITS, SEEDS, NCAL = ("J4", "J11"), (0, 1), 20
EDGES = np.r_[0, 10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300]; MID = 0.5 * (EDGES[:-1] + EDGES[1:])
KINDS = ("cell2", "cell4", "storm")
AN_ARMS = ("IND", "CONF", "CONF1", "CQR", "COCQR", "NFC", "ATC", "ATCC", "C3", "C3R", "C3P", "C3L", "DEC", "STR")
POOL_ARMS = ("IND", "CONF", "C3", "DEC")
DEC_COMP = (("C3", "IND"), ("C3", "CONF"), ("C3", "ATCC"), ("C3", "CONF1"), ("C3", "CQR"), ("C3", "COCQR"), ("C3", "NFC"), ("C3", "ATC"),
            ("C3", "C3P"), ("C3", "C3R"), ("C3", "C3L"), ("C3", "DEC"), ("C3", "STR"), ("CONF", "IND"), ("ATCC", "IND"), ("DEC", "CONF"))
TOT_ALPHA = 0.10
DUMP = {}                                                         # post hoc (PH1-PH2): per-group arrays, filled only by the "dump" stage


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def groups(R, v, kind):
    if kind == "cell2":
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + 7)); return members, r_storm
    gv = R["g"][v]
    if kind == "storm":
        rid = pd.factorize(pd.Series(gv))[0]
    else:
        xyz = R["xyz"][v]; lat = np.degrees(np.arcsin(xyz[:, 2] / 6371.0)); lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        rid = pd.factorize(pd.MultiIndex.from_arrays([gv, np.floor(lon / 4.0).astype(int), np.floor(lat / 4.0).astype(int)]))[0]
    order = np.argsort(rid, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1, len(order)]
    members = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= NMIN]
    return members, np.array([gv[m[0]] for m in members])


def correlogram(R, smoke):
    """a, l, b from the training rows (fold < TEST): normal scores of the observed workload within out-of-fold analog draws (seed 0)."""
    fl = R["fold"]; jev = [R["lags"].index(L) for L in EVAL]; Y4 = R["Y"][:, jev]; stock = R["stock"]; xyz = R["xyz"]
    tr = np.flatnonzero((fl < jh.TEST) & np.isfinite(Y4).all(1))
    if smoke:
        tr = tr[np.isin(R["g"][tr], np.unique(R["g"][tr])[:600])]
    A = scc.analog_sets(R, tr, fl < jh.TEST, fold_excl=True); Arow = np.full((len(R["g"]), scc.K_AN), -1); Arow[tr] = A
    assert (fl[Arow[tr]] != fl[tr][:, None]).all() and (fl[Arow[tr]] < jh.TEST).all()
    obs = scc.WTS[0] + (Y4 * np.array(scc.WTS[1:])).sum(1); rng = np.random.default_rng(SEED + 9); nb = len(MID)
    num, cnt, zs = np.zeros(nb), np.zeros(nb), {}
    for s in np.unique(R["g"][tr]):
        rs_ = tr[R["g"][tr] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_)); zs[s] = (rs_, ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW)))
    allz = np.concatenate([z for _, z in zs.values()]); zm, zv = allz.mean(), allz.var()
    for s, (rs_, z) in zs.items():
        if len(rs_) < 2:
            continue
        d = np.linalg.norm(xyz[rs_][:, None, :] - xyz[rs_][None, :, :], axis=-1); iu = np.triu_indices(len(rs_), 1)
        pr = ((z[:, None] - zm) * (z[None, :] - zm))[iu] / zv; b = np.digitize(d[iu], EDGES) - 1; ok = (b >= 0) & (b < nb)
        num += np.bincount(b[ok], pr[ok], minlength=nb); cnt += np.bincount(b[ok], minlength=nb)
    corr = num / np.maximum(cnt, 1)
    a, l, b_ = least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-MID / p[1]) + p[2] - corr), x0=[0.3, 60.0, 0.02], bounds=([0, 1, 0], [1, 2000, 0.5])).x
    return dict(a=float(a), l=float(l), b=float(b_), corr=corr.tolist(), pairs=cnt.tolist(), z_mean=float(zm), z_var=float(zv), rows=int(len(tr)),
                storms=int(len(zs)))


def stretch_score(md, lo, hi, y, f=1.0):
    return np.maximum((md - y) / np.maximum((md - lo) * f, 1e-9), (y - md) / np.maximum((hi - md) * f, 1e-9))


def take(X, S):
    """Re-pair: X [n, M] values sorted per row; scenario m takes the value whose rank equals the rank of S[c, m]."""
    return np.take_along_axis(X, np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable"), axis=1)


def run(split, smoke):
    R, _ = rows_b(split, 0, False); elig, st, pools, zs_, zl = jh.strata_h(R); fits, _ = jn.stored(split, 0)
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; A, P4, Y4 = jan.analog_sets(R); stock = R["stock"]; J = [R["lags"].index(x) for x in TPTS]
    assert tuple(TPTS) == tuple(EVAL)
    cg = correlogram(R, smoke); print(f"J29 {split}: correlogram a {cg['a']:.3f} l {cg['l']:.1f} b {cg['b']:.3f} | rows {cg['rows']} storms {cg['storms']}", flush=True)
    out = dict(split=split, origin=0, correlogram=cg, seeds={})
    for sd in SEEDS:
        E0, te, pos = jh.generate(R, st, pools, params, sd); storms_te = np.unique(R["g"][te]); use = storms_te[:60] if smoke else storms_te
        rk = dict(np.load(jn.PARTS / f"J26_{split}_s{sd}_ranks.npz")); assert np.array_equal(rk.pop("te"), te)
        rk["STR"] = jxa.str_ranks(R, params, sd, use, te, pos)
        EM = {"AN": jan.an_draws(R, A, P4, Y4, te, pos, sd, use), "POOL": E0["IND"]}; del E0
        te = te[np.isin(R["g"][te], use)]; obs = R["Y"][:, J] * stock[:, None]; v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]
        y = WTS[0] * stv + (obs[v] * np.array(WTS[1:])).sum(1); gs = {k: groups(R, v, k) for k in KINDS}
        loc = {s: np.flatnonzero(R["g"][v] == s) for s in np.unique(R["g"][v])}

        def wl(E):
            acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
            for k, (w, j) in enumerate(zip(WTS[1:], J)):
                acc = acc + w * np.clip(R["pred"][v, j][:, None] + E[:, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            return acc

        res = {}
        for mg in ("AN", "POOL"):
            Eb = EM[mg][pv]; X = {"IND": wl(Eb)}; srt = np.sort(Eb, axis=1)
            if mg == "AN":
                for a in ("NFC", "ATC", "STR"):
                    X[a] = wl(np.take_along_axis(srt, rk[a][pv].astype(np.int64), axis=1))
            X["C3"] = np.zeros_like(X["IND"]); X["C3P"] = np.zeros_like(X["IND"]); X["C3L"] = np.zeros_like(X["IND"]) if mg == "AN" else None
            sig = X["IND"].std(1); DEm = {}
            for s, ii in loc.items():
                n = len(ii); xyz = R["xyz"][v[ii]]; d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
                C = cg["a"] * np.exp(-d / cg["l"]) + cg["b"]; np.fill_diagonal(C, 1.0); Lc = np.linalg.cholesky(C + 1e-9 * np.eye(n))
                xi = np.random.default_rng([SEED + sd, int(s) % (2 ** 31), 81]).standard_normal((n, MDRAW)); S = Lc @ xi
                perm = np.random.default_rng([SEED + sd, int(s) % (2 ** 31), 83]).permutation(n); dp = d[np.ix_(perm, perm)]
                Cp = cg["a"] * np.exp(-dp / cg["l"]) + cg["b"]; np.fill_diagonal(Cp, 1.0); Sp = np.linalg.cholesky(Cp + 1e-9 * np.eye(n)) @ xi
                Xs = np.sort(X["IND"][ii], axis=1); X["C3"][ii] = take(Xs, S); X["C3P"][ii] = take(Xs, Sp)
                if mg == "AN":
                    rkS = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable")
                    X["C3L"][ii] = wl_rows(R, v[ii], stv[ii], np.take_along_axis(srt[ii], np.repeat(rkS[:, :, None], len(EVAL), axis=2), axis=1), J)
                DEm[s] = C
            arms = AN_ARMS if mg == "AN" else POOL_ARMS
            # base scenario totals per group kind (stretch arms reuse their base)
            base_of = {"IND": "IND", "CONF": "IND", "CONF1": "IND", "CQR": "IND", "DEC": "IND", "COCQR": "C3", "NFC": "NFC", "ATC": "ATC",
                       "ATCC": "ATC", "C3": "C3", "C3R": "C3", "C3P": "C3P", "C3L": "C3L", "STR": "STR"}
            TOT, DEg, T0g, TYg, ng = {}, {}, {}, {}, {}
            for k in KINDS:
                members, gst = gs[k]; TOT[k] = {b: np.array([X[b][m].sum(0) for m in members]) for b in set(base_of[a] for a in arms)}
                T0g[k] = np.array([48.0 * stv[m].sum() for m in members]); TYg[k] = np.array([y[m].sum() for m in members]); ng[k] = np.array([len(m) for m in members])
                DEg[k] = np.zeros(len(members))
                for gi, m in enumerate(members):
                    s = gst[gi]; ii = loc[s]; pos_in = np.searchsorted(ii, m); sm = sig[m]
                    DEg[k][gi] = float(sm @ DEm[s][np.ix_(pos_in, pos_in)] @ sm / (sm ** 2).sum()) if (sm ** 2).sum() > 0 else 1.0
            us = np.unique(gs["cell2"][1]); half = np.zeros(len(us), int); half[np.random.default_rng([SEED, 21, sd]).permutation(len(us))[: len(us) // 2]] = 1
            hmap = dict(zip(us.tolist(), half.tolist()))
            hf = {k: np.array([hmap.get(s_, 0) for s_ in gs[k][1]]) for k in KINDS}
            rd = {k: {} for k in KINDS}; adj_tot = {}; FACS = {}
            for al in scc.ALPHAS:
                c2 = "cell2"; q = {}
                for b in set(base_of[a] for a in arms):
                    T = TOT[c2][b]; md, lo, hi = np.median(T, 1), np.quantile(T, al / 2, axis=1), np.quantile(T, 1 - al / 2, axis=1)
                    q[b] = (md, lo, hi)
                yv, nb2 = TYg[c2], np.searchsorted(scc.CONF_BINS, ng[c2], side="right") - 1
                fac = {}
                for a in arms:
                    b = base_of[a]; md, lo, hi = q[b]
                    if a in ("IND", "NFC", "ATC", "C3R", "STR"):
                        continue
                    if a == "CQR" or a == "COCQR":
                        s_ = np.maximum(lo - yv, yv - hi) / T0g[c2]
                    elif a == "DEC":
                        s_ = stretch_score(md, lo, hi, yv, np.sqrt(DEg[c2]))
                    else:
                        s_ = stretch_score(md, lo, hi, yv)
                    fa = {}
                    for h in (0, 1):
                        cal = hf[c2] != h
                        if a in ("CONF", "ATCC"):
                            fa[h] = {j: (scc.conformal_q(s_[cal & (nb2 == j)], al) if (cal & (nb2 == j)).sum() >= NCAL else scc.conformal_q(s_[cal], al))
                                     for j in range(len(scc.CONF_BINS))}
                        else:
                            fa[h] = scc.conformal_q(s_[cal], al)
                    fac[a] = fa
                FACS[str(al)] = {a_: (fa_ if not isinstance(fa_[0], dict) else {h: list(v.values()) for h, v in fa_.items()}) for a_, fa_ in fac.items()}
                for k in KINDS:
                    nbk = np.searchsorted(scc.CONF_BINS, ng[k], side="right") - 1; yk, T0k = TYg[k], T0g[k]
                    for a in arms:
                        b = base_of[a]; T = TOT[k][b]; md, lo, hi = np.median(T, 1), np.quantile(T, al / 2, axis=1), np.quantile(T, 1 - al / 2, axis=1)
                        if a in fac:
                            if a in ("CONF", "ATCC"):
                                f = np.array([fac[a][h_][j] for h_, j in zip(hf[k], nbk)])
                            else:
                                f = np.array([fac[a][h_] for h_ in hf[k]])
                            if a == "DEC":
                                f = f * np.sqrt(DEg[k])
                        else:
                            f = np.ones(len(yk))
                        if a in ("CQR", "COCQR"):
                            l_, h_ = lo - f * T0k, hi + f * T0k
                        else:
                            l_, h_ = md - f * (md - lo), md + f * (hi - md)
                        cv = (l_ <= yk) & (yk <= h_); wk = scc.winkler(l_, h_, yk, al)
                        rd[k].setdefault(a, {})[str(al)] = dict(cov=cv, wid=(h_ - l_) / T0k, wk=wk / T0k, wkraw=wk)
                        if k == "cell2" and al == TOT_ALPHA:
                            mdc = md[:, None]
                            if a in ("CQR", "COCQR"):
                                adj = np.clip(T + np.sign(T - mdc) * (f * T0k)[:, None], 0, None)
                            else:
                                adj = np.clip(mdc + f[:, None] * (T - mdc), 0, None)
                            adj_tot[a] = adj
            # readings
            e = {}
            for k in KINDS:
                nbk = scc.size_bin(ng[k]); st_k = gs[k][1]; ust = np.unique(st_k); bi = np.searchsorted(ust, st_k)
                e[k] = dict(groups=int(len(ng[k])), storms=int(len(ust)), arms={})
                for a in arms:
                    ea = {}
                    for al in scc.ALPHAS:
                        r_ = rd[k][a][str(al)]
                        ea[str(al)] = dict(coverage=float(r_["cov"].mean()), width=float(r_["wid"].mean()), winkler=float(r_["wk"].mean()),
                                           cw_winkler=float(r_["wkraw"].sum() / T0g[k].sum()),
                                           by_bin=[[int((nbk == j).sum()), float(r_["cov"][nbk == j].mean()) if (nbk == j).any() else None] for j in range(len(scc.BINS))])
                    e[k]["arms"][a] = ea
                if k in ("cell2", "storm"):
                    wks = {a: np.bincount(bi, rd[k][a][str(TOT_ALPHA)]["wk"], minlength=len(ust)) for a in arms}
                    e[k]["winkler_gain"] = {f"{x}_vs_{y_}": boot_gain(wks[x], wks[y_], SEED + 51) for x, y_ in DEC_COMP if x in arms and y_ in arms}
            # regional CRPS of the alpha 0.10 scenario totals (2-degree regions)
            st2 = gs["cell2"][1]; ust = np.unique(st2); bi = np.searchsorted(ust, st2)
            rc = {a: np.bincount(bi, crps(adj_tot[a] if a in adj_tot else TOT["cell2"][base_of[a]], TYg["cell2"]) / T0g["cell2"], minlength=len(ust)) for a in arms}
            e["rcrps"] = {a: float(v_.sum() / len(st2)) for a, v_ in rc.items()}
            e["rcrps_gain"] = {f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], SEED + 52) for x, y_ in DEC_COMP if x in arms and y_ in arms}
            # decisions
            storms = sorted(set(st2.tolist())); reg = {s: np.flatnonzero(st2 == s) for s in storms}; orc = np.array([C_STAGE * TYg["cell2"][reg[s]].sum() for s in storms])
            grid = (GRID if (sd == 0 and mg == "AN") else [PRIMARY])
            dec = {}
            for (p, t) in grid:
                absr = {}
                for a in arms:
                    Tpl = adj_tot[a] if a in adj_tot else TOT["cell2"][base_of[a]]
                    absr[a] = np.array([realized(solve(Tpl[reg[s]], p, t), TYg["cell2"][reg[s]], p, t) for s in storms]) - orc
                rel = {a: r / orc for a, r in absr.items()}
                dd = dict(pooled_regret={a: float(r.sum() / orc.sum()) for a, r in absr.items()}, mean_relative_regret={a: float(r.mean()) for a, r in rel.items()})
                if (p, t) == tuple(PRIMARY):
                    o = np.argsort(-orc)
                    dd["pooled_gain"] = {f"{x}_vs_{y_}": boot_gain(absr[x], absr[y_], SEED + 31) for x, y_ in DEC_COMP if x in arms and y_ in arms}
                    dd["relative_gain"] = {f"{x}_vs_{y_}": boot_gain(rel[x], rel[y_], SEED + 32) for x, y_ in DEC_COMP if x in arms and y_ in arms}
                    dd["pooled_gain_without_top"] = {f"{x}_vs_{y_}": {kk: float(1 - np.delete(absr[x], o[:kk]).sum() / np.delete(absr[y_], o[:kk]).sum()) for kk in (1, 3, 10)}
                                                     for x, y_ in DEC_COMP if x in arms and y_ in arms}
                    dd["share_of_oracle_top"] = {kk: float(orc[o[:kk]].sum() / orc.sum()) for kk in (1, 3, 10, 50)}
                    dd["absolute_regret"] = {a: r.tolist() for a, r in absr.items()}; dd["oracle"] = orc.tolist()
                dec[f"p{p:g}_t{t:g}"] = dd
            e["decision"] = dec; e["storms"] = len(storms)
            res[mg] = e
            if DUMP.get("on"):
                DUMP[f"s{sd}_{mg}"] = dict(groups={k: dict(n=ng[k], storm=gs[k][1], half=hf[k], DE=DEg[k], y=TYg[k], T0=T0g[k],
                                           cov={a: np.array([rd[k][a][str(al)]["cov"] for al in scc.ALPHAS]) for a in arms},
                                           wk={a: np.array([rd[k][a][str(al)]["wk"] for al in scc.ALPHAS]) for a in arms}) for k in KINDS},
                                           fac_by_alpha=FACS)
            if smoke:
                Xs_ok = all(np.allclose(np.sort(X[a], 1), np.sort(X["IND"], 1)) for a in ("C3", "C3P"))
                print(f"  smoke J29 {split} seed {sd} {mg}: regions {len(gs['cell2'][0])} | 4-degree {len(gs['cell4'][0])} | storms {len(gs['storm'][0])} | "
                      f"C3 keeps county draws {Xs_ok} | finite {all(np.isfinite(x).all() for x in X.values() if x is not None)} | "
                      f"LP storms {len(storms)} | DE >= 1 {bool((DEg['cell2'] >= 1 - 1e-9).all())}", flush=True)
        if smoke:
            continue
        out["seeds"][str(sd)] = res
        d0 = res["AN"]["decision"][f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"]; f_ = lambda g: f"{100 * g[0]:+.1f} [{100 * g[1]:+.1f}, {100 * g[2]:+.1f}]"  # noqa: E731
        print(f"  J29 {split} seed {sd}: storms {res['AN']['storms']} | pooled regret " + json.dumps({a: round(x, 4) for a, x in d0["pooled_regret"].items()})
              + " | C3 vs IND " + f_(d0["pooled_gain"]["C3_vs_IND"]) + " | C3 vs CONF " + f_(d0["pooled_gain"]["C3_vs_CONF"]) + " | C3 vs ATCC "
              + f_(d0["pooled_gain"]["C3_vs_ATCC"]), flush=True)
    if not smoke and not DUMP.get("on"):
        (jn.PARTS / f"J29_{split}.json").write_text(json.dumps(jsonable(out)))
    return out


def wl_rows(R, rows, stv, E, J):
    acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
    for k, (w, j) in enumerate(zip(WTS[1:], J)):
        acc = acc + w * np.clip(R["pred"][rows, j][:, None] + E[:, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
    return acc


def collect():
    P = f"p{PRIMARY[0]:g}_t{PRIMARY[1]:g}"; D = {sp: json.loads((jn.PARTS / f"J29_{sp}.json").read_text()) for sp in SPLITS}
    S = [str(s) for s in SEEDS]
    G = lambda sp, sd, c: D[sp]["seeds"][sd]["AN"]["decision"][P]["pooled_gain"][c]  # noqa: E731
    W = lambda sp, sd, k, a: D[sp]["seeds"][sd]["AN"][k]["arms"][a][str(TOT_ALPHA)]["winkler"]  # noqa: E731
    pooled = {}
    for sd in S:                                                   # the two periods pooled: storm bootstrap over both
        x = np.r_[D["J4"]["seeds"][sd]["AN"]["decision"][P]["absolute_regret"]["C3"], D["J11"]["seeds"][sd]["AN"]["decision"][P]["absolute_regret"]["C3"]]
        y = np.r_[D["J4"]["seeds"][sd]["AN"]["decision"][P]["absolute_regret"]["CONF"], D["J11"]["seeds"][sd]["AN"]["decision"][P]["absolute_regret"]["CONF"]]
        pooled[sd] = boot_gain(x, y, SEED + 61)
    dec = {"V1_C3_beats_IND_both_periods": all(G(sp, sd, "C3_vs_IND")[1] > 0 for sp in SPLITS for sd in S),
           "V2_C3_beats_CONF_point_each_period_and_pooled_ci": all(G(sp, sd, "C3_vs_CONF")[0] > 0 for sp in SPLITS for sd in S) and all(pooled[sd][1] > 0 for sd in S),
           "V3_C3_beats_ATCC_point_each_period": all(G(sp, sd, "C3_vs_ATCC")[0] > 0 for sp in SPLITS for sd in S),
           "V4_C3_winkler_le_CONF_cell2_and_lt_storm": all(W(sp, sd, "cell2", "C3") <= W(sp, sd, "cell2", "CONF") and W(sp, sd, "storm", "C3") < W(sp, sd, "storm", "CONF")
                                                          for sp in SPLITS for sd in S),
           "V5_C3_beats_paired_null": all(G(sp, sd, "C3_vs_C3P")[0] > 0 and D[sp]["seeds"][sd]["AN"]["storm"]["winkler_gain"]["C3_vs_C3P"][0] > 0 for sp in SPLITS for sd in S)}
    out = dict(design="notes/SCC_20261220_ZH.md (J29)", primary=P, pooled_periods_C3_vs_CONF=pooled, decision=dec, **{sp: D[sp] for sp in SPLITS})
    OUTT.write_text(json.dumps(jsonable(out))); print("decision", json.dumps(dec), "| pooled C3 vs CONF", json.dumps(pooled), "->", OUTT, flush=True)


if __name__ == "__main__":
    stage, smoke = (_ARGS[0] if _ARGS else ""), ("smoke" in _ARGS)
    if stage == "smoke":
        run("J4", True)
    elif stage == "run":
        run(_ARGS[1], False)
    elif stage == "collect":
        collect()
    elif stage == "dump":                                         # post hoc PH1-PH2 (notes/SCC_20261220_ZH.md): same run, per-group arrays saved
        DUMP["on"] = True; run(_ARGS[1], False); DUMP.pop("on")
        import pickle
        (jn.PARTS / f"J29_{_ARGS[1]}_dump.pkl").write_bytes(pickle.dumps(DUMP))
