"""Post hoc PH36 (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict).
(i) Storm-level shared error: one-way random-effects decomposition of seed-0 county normal scores z (as rt_ph34.py) into a
between-storm variance tau^2 and a within-storm variance, by the number of counties in the storm (<10, 10-49, >=50), training
(out-of-fold) and test rows, both origins and periods; same-storm pair correlations (overall mean and variance, as PH33) over all
pairs and over 300-800 km, before and after removing each storm's mean, in storms of >= 50 counties.
(ii) County interval conventions on test rows (seed-0 draws): closed central intervals from np.quantile (Table 25 / Appendix J)
against randomized-PIT coverage (Table 37), the share of outcomes at the workload's lower bound, and the share of outcomes equal to
an interval endpoint, at nominal 0.90 and 0.80.
  python rt_ph36.py [hindcast|daily] [J4|J11] [smoke]   -> results/v1/info_ceiling/rt_ph36_{origin}_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402

E = P3.E
ORIGIN, SP = _ARGS[0], _ARGS[1]
SMOKE = len(_ARGS) > 2 and _ARGS[2] == "smoke"
LR = (300.0, 800.0)


def rows_hindcast(sp):
    """As rt_ph34.z_hindcast, also returning the test draws, outcomes, lower bounds and coordinates."""
    import scc
    import scc_ext as SX
    R, _ = SX.rows_b(sp, 0, False); stock = R["stock"]; J = [R["lags"].index(x) for x in SX.EVAL]
    fl = R["fold"]; Y4 = R["Y"][:, J]; TEST = SX.jh.TEST; g = np.asarray(R["g"])
    trc = np.flatnonzero((fl < TEST) & np.isfinite(Y4).all(1))
    A = scc.analog_sets(R, trc, fl < TEST, fold_excl=True); Arow = np.full((len(g), scc.K_AN), -1); Arow[trc] = A
    obs = scc.WTS[0] + (Y4 * np.array(scc.WTS[1:])).sum(1); rng = np.random.default_rng(SX.SEED + 9); zrows, zval = [], []
    for s in np.unique(g[trc]):
        rs_ = trc[g[trc] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_))
        zrows.append(rs_); zval.append(ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW)))
    zr = np.concatenate(zrows); ztr = np.full(len(g), np.nan); ztr[zr] = np.concatenate(zval)
    A2, P4, Y4a = SX.jan.analog_sets(R)
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te))
    use = np.unique(g[te]); te_u = te[np.isin(g[te], use)]; obs4 = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs4[te_u]).all(1)]
    yv = SX.WTS[0] * stock[v] + (obs4[v] * np.array(SX.WTS[1:])).sum(1)
    E0 = SX.jan.an_draws(R, A2, P4, Y4a, te, pos, 0, use); Xte = SX.wl_from(R, v, stock[v], E0[pos[v]], J)
    r2 = np.random.default_rng(SX.SEED + 93); pit = (Xte < yv[:, None]).mean(1) + (Xte == yv[:, None]).mean(1) * r2.random(len(yv))
    zte = np.full(len(g), np.nan); zte[v] = ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW))
    return dict(ztr=ztr, zte=zte, storm=g, xyz=np.asarray(R["xyz"]), X=Xte, y=yv, lb=SX.WTS[0] * stock[v])


def rows_daily(sp):
    """As rt_ph34.z_daily, also returning the test draws, outcomes, lower bounds and coordinates."""
    import rt_c3 as RC
    R, _ = RC.load(); Zg = np.load(RC.GBM); P4 = Zg[f"{sp}_pred"]; fold = Zg[f"{sp}_fold"]; tr, te = RC.masks(R, sp)
    wobs = RC.WTS[0] + (np.clip(R[RC.RC].to_numpy(), 0, RC.RMAX) * RC.WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy(); trp, tep = np.flatnonzero(tr), np.flatnonzero(te)
    A_tr = RC.analogs(P4, tr, bcls, trp, fold, fold); A_te = RC.analogs(P4, tr, bcls, tep, np.full(len(R), -1), fold)
    X0 = RC.draws(A_tr, trp, sid, n, wobs, 0); z, _ = RC.pit_z(X0, y[trp], RC.SEED + 9)
    Xte = RC.draws(A_te, tep, sid, n, wobs, 0); zt_, _ = RC.pit_z(Xte, y[tep], RC.SEED + 93)
    ztr = np.full(len(R), np.nan); ztr[trp] = z; zte = np.full(len(R), np.nan); zte[tep] = zt_
    return dict(ztr=ztr, zte=zte, storm=sid, xyz=RC.xyz_of(R.lat.to_numpy(), R.lon.to_numpy()), X=Xte, y=y[tep], lb=n[tep] * RC.WTS[0])


def anova(z, storm):
    """One-way random effects (unbalanced, method of moments) over storms with >= 2 rows."""
    us, inv, cnt = np.unique(storm, return_inverse=True, return_counts=True); keep = cnt[inv] >= 2; z, inv = z[keep], inv[keep]
    us2, inv2, n_s = np.unique(inv, return_inverse=True, return_counts=True); S, N = len(us2), len(z)
    if S < 2:
        return None
    zbar_s = np.bincount(inv2, z) / n_s; zbar = z.mean()
    msw = float(((z - zbar_s[inv2]) ** 2).sum() / (N - S)); msb = float((n_s * (zbar_s - zbar) ** 2).sum() / (S - 1))
    n0 = (N - (n_s ** 2).sum() / N) / (S - 1); tau2 = (msb - msw) / n0
    return dict(storms=int(S), rows=int(N), tau2=float(tau2), within_var=msw, icc=float(tau2 / (tau2 + msw)), total_var=float(z.var()))


def pair_corr(z, storm, xyz, rows_mask, zm, zv, demean):
    """Mean same-storm pair product / zv over all pairs and over 300-800 km, storms of >= 50 rows."""
    sa = ca = sl = cl = 0.0
    for s in np.unique(storm[rows_mask]):
        idx = np.flatnonzero(rows_mask & (storm == s))
        if len(idx) < 50:
            continue
        zz = z[idx] - (z[idx].mean() if demean else zm); xx = xyz[idx]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1)
        iu = np.triu_indices(len(idx), 1); pr = (zz[:, None] * zz[None, :])[iu] / zv; dd = d[iu]; m = (dd >= LR[0]) & (dd < LR[1])
        sa += pr.sum(); ca += len(pr); sl += pr[m].sum(); cl += m.sum()
    return dict(all_pairs=float(sa / max(ca, 1)), lr_300_800=float(sl / max(cl, 1)), pairs=int(ca), lr_pairs=int(cl))


def decomposition(z, storm, xyz):
    ok = np.isfinite(z); _, inv, cnt = np.unique(storm[ok], return_inverse=True, return_counts=True); size = np.zeros(len(z), int); size[ok] = cnt[inv]
    out = {}
    for name, m in (("lt10", ok & (size < 10)), ("10to49", ok & (size >= 10) & (size < 50)), ("ge50", ok & (size >= 50)), ("all", ok)):
        out[name] = anova(z[m], storm[m])
    zm, zv = float(np.nanmean(z)), float(np.nanvar(z))
    out["ge50_pairs_raw"] = pair_corr(z, storm, xyz, ok & (size >= 50), zm, zv, False)
    out["ge50_pairs_storm_demeaned"] = pair_corr(z, storm, xyz, ok & (size >= 50), zm, zv, True)
    return out


def county_conventions(X, y, lb, z):
    out = dict(rows=int(len(y)), share_y_at_lower_bound=float(np.isclose(y, lb, rtol=0, atol=1e-6 * np.maximum(lb, 1)).mean()))
    for al in (0.10, 0.20):
        lo, hi = np.quantile(X, al / 2, axis=1), np.quantile(X, 1 - al / 2, axis=1); zc = ndtri(1 - al / 2)
        closed = (lo <= y) & (y <= hi); open_ = (lo < y) & (y < hi); tie = closed & ~open_
        out[str(al)] = dict(closed=float(closed.mean()), open=float(open_.mean()), tie_at_endpoint=float(tie.mean()),
                            tie_at_lower_bound=float((tie & np.isclose(y, lb, rtol=0, atol=1e-6 * np.maximum(lb, 1))).mean()),
                            randomized_pit=float((np.abs(z) < zc).mean()))
    return out


def main():
    t0 = time.time(); D = rows_hindcast(SP) if ORIGIN == "hindcast" else rows_daily(SP)
    zte_rows = D["zte"][np.isfinite(D["zte"])]
    assert len(zte_rows) == len(D["y"]), (len(zte_rows), len(D["y"]))
    tr = decomposition(D["ztr"], D["storm"], D["xyz"]); te = decomposition(D["zte"], D["storm"], D["xyz"])
    cc = county_conventions(D["X"], D["y"], D["lb"], zte_rows)
    if SMOKE:
        print(ORIGIN, SP, f"smoke ok ({time.time() - t0:.0f}s): test rows {len(D['y'])}, keys {sorted(tr)} {sorted(cc)}", flush=True)
        return
    out = dict(design="notes/SCC_20261220_ZH.md PH36 (registered before running)", origin=ORIGIN, split=SP, train=tr, test=te, county_test=cc)
    path = E.RES / f"rt_ph36_{ORIGIN}_{SP}.json"; path.write_text(json.dumps(out))
    print(ORIGIN, SP, f"done {time.time() - t0:.0f}s ->", path.name, flush=True)


if __name__ == "__main__":
    main()
