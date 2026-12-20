"""Post hoc PH38, part C (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict).
C3 itself (Gaussian-copula reordering, not the closed form) with the correlogram refitted without any training storm that has an
aggregate of >= 50 counties of any kind (arm 0 of PH35, pair-weighted; the constants are checked against rt_ph35_*.json). Scenario
totals of every kind for the training and test periods, seeds 0-2, the same county draws and reordering streams as the stored
arrays (checked: seed-0 test 2-degree totals with the full correlogram reproduce the stored C3R quantiles). No readings here;
rt_ph38.py reads the totals.
  python rt_ph38_c3.py hindcast|daily J4|J11 [smoke]   -> nfc_parts/PH38C_{origin}_{split}.npz
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402
import rt_ph32 as Q2  # noqa: E402
import rt_ph33 as Q3  # noqa: E402

E = P3.E
ORIGIN, SP = _ARGS[0], _ARGS[1]
SMOKE = len(_ARGS) > 2 and _ARGS[2] == "smoke"
SEEDS = (0,) if SMOKE else (0, 1, 2)
NC = 4
FIELDS = ("n", "storm", "y", "T0", "time", "year", "chain")


def large_storms(fn):
    Zs = np.load(E.PARTS / f"{fn}_{SP}.npz"); Ptr = E.P(Zs, "train", (0,))
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"])); S, C, K, ST, W, N = Q2.pool(Ptr, "CONF1", 0, kinds)
    return np.unique(ST[C == NC - 1]), Zs


def arm0_constants(groups_rows, gid_of_row, z, xyz, edges, fit, big):
    """Pair-weighted refit on the training storms that have no >= 50-county aggregate (PH35 arm 0)."""
    zm, zv = np.nanmean(z), np.nanvar(z); nb = len(edges) - 1; NUM, CNT = np.zeros(nb), np.zeros(nb)
    for idx in groups_rows:
        if len(idx) < 2 or gid_of_row[idx[0]] in big:
            continue
        zz = z[idx] - zm; xx = xyz[idx]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1); iu = np.triu_indices(len(idx), 1)
        pr = (zz[:, None] * zz[None, :])[iu] / zv; b = np.digitize(d[iu], edges) - 1; ok = (b >= 0) & (b < nb)
        NUM += np.bincount(b[ok], pr[ok], minlength=nb); CNT += np.bincount(b[ok], minlength=nb)
    a, l, b = fit(NUM, CNT)
    return dict(a=float(a), l=float(l), b=float(b))


def check_against_ph35(cg0):
    ref = json.loads((E.RES / f"rt_ph35_{ORIGIN}_{SP}.json").read_text())["constants_alb"]["pw_0.0"]["mean"]
    assert np.allclose([cg0["a"], cg0["l"], cg0["b"]], ref, rtol=1e-5, atol=1e-6), (cg0, ref)


def run_hindcast(store):
    import scc
    import scc_ext as SX
    big, Zs = large_storms("PHX")
    orig = SX.reorder_storm
    SX.reorder_storm = lambda Xs, xyz, a, l, b, sd, s, perm_too=True, b_alt=(): orig(Xs, xyz, a, l, b, sd, s, False, ())
    R, _ = SX.rows_b(SP, 0, False); M = SX.meta_rows(SP, R); stock = R["stock"]; J = [R["lags"].index(x) for x in SX.EVAL]
    fl = R["fold"]; Y4 = R["Y"][:, J]; xyz = R["xyz"]; TEST = SX.jh.TEST
    meta = json.loads((E.PARTS / f"PHX_{SP}_meta.json").read_text()); cg = meta["correlogram"]
    trc = np.flatnonzero((fl < TEST) & np.isfinite(Y4).all(1))
    A = scc.analog_sets(R, trc, fl < TEST, fold_excl=True); Arow = np.full((len(R["g"]), scc.K_AN), -1); Arow[trc] = A
    obs = scc.WTS[0] + (Y4 * np.array(scc.WTS[1:])).sum(1); rng = np.random.default_rng(SX.SEED + 9); zrows, zval = [], []
    for s in np.unique(R["g"][trc]):
        rs_ = trc[R["g"][trc] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_))
        zrows.append(rs_); zval.append(Q3.ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW)))
    zr = np.concatenate(zrows); zfull = np.full(len(R["g"]), np.nan); zfull[zr] = np.concatenate(zval)
    cg0 = arm0_constants(zrows, np.asarray(R["g"]), zfull, xyz, SX.s3.EDGES, lambda a, b: SX.corr_fit(a, b), set(big.tolist()))
    check_against_ph35(cg0)
    A2, P4, Y4a = SX.jan.analog_sets(R)
    te = np.flatnonzero(fl == TEST); pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te))
    use = np.unique(R["g"][te]); te_u = te[np.isin(R["g"][te], use)]; obs4 = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs4[te_u]).all(1)]
    yv = SX.WTS[0] * stock[v] + (obs4[v] * np.array(SX.WTS[1:])).sum(1)
    tr = np.flatnonzero((fl < TEST) & np.isfinite(Y4).all(1) & (Arow[:, 0] >= 0)); ytr = stock[tr] * (SX.WTS[0] + (Y4[tr] * np.array(SX.WTS[1:])).sum(1))
    Gte, Gtr = SX.build_groups(R, v, M), SX.build_groups(R, tr, M)
    if SMOKE:
        keep_te = set(np.unique(R["g"][v])[:40].tolist()); keep_tr = set(np.unique(R["g"][tr])[:120].tolist())
        Gte = {k: ([m for m, s in zip(*g) if s in keep_te], [s for s in g[1] if s in keep_te]) for k, g in Gte.items()}
        Gtr = {k: ([m for m, s in zip(*g) if s in keep_tr], [s for s in g[1] if s in keep_tr]) for k, g in Gtr.items()}
    for sd in SEEDS:
        t0 = time.time()
        E0 = SX.jan.an_draws(R, A2, P4, Y4a, te, pos, sd, use); Xte = SX.wl_from(R, v, stock[v], E0[pos[v]], J)
        gtr = R["g"][tr]; Dtr = np.empty((len(tr), SX.MDRAW), np.int64)
        for s in np.unique(gtr):
            m = np.flatnonzero(gtr == s); Dtr[m] = scc.ind_draws(Arow[tr[m]], s, sd, len(m))
        Xtr = stock[tr][:, None] * scc.wfrac(Y4[Dtr])
        if sd == 0 and not SMOKE:                               # reproduction check with the full correlogram
            chk = SX.period_totals(R, v, Xte, yv, stock[v], {"cell2": Gte["cell2"]}, cg, 0, M)["cell2"]["q_C3R"]
            ref = Zs["test|cell2|q_C3R|s0"]; assert np.allclose(chk, ref, atol=1e-5), float(np.max(np.abs(chk - ref)))
        for per, res in (("test", SX.period_totals(R, v, Xte, yv, stock[v], Gte, cg0, sd, M)),
                         ("train", SX.period_totals(R, tr, Xtr, ytr, stock[tr], Gtr, cg0, sd, M))):
            for kind, r in res.items():
                for f_ in FIELDS:
                    if f_ in r:
                        store.setdefault(f"{per}|{kind}|{f_}", r[f_])
                store[f"{per}|{kind}|q_C3R0|s{sd}"] = r["q_C3R"]; store[f"{per}|{kind}|DE|s{sd}"] = r["DE"]
        print(f"  {ORIGIN} {SP} seed {sd}: {time.time() - t0:.0f}s", flush=True)
    return cg0


def run_daily(store):
    import rt_c3 as RC
    big, Zs = large_storms("RTX")
    R, _ = RC.load(); Zg = np.load(RC.GBM); P4 = Zg[f"{SP}_pred"]; fold = Zg[f"{SP}_fold"]; tr, te = RC.masks(R, SP)
    wobs = RC.WTS[0] + (np.clip(R[RC.RC].to_numpy(), 0, RC.RMAX) * RC.WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    xyz = RC.xyz_of(R.lat.to_numpy(), R.lon.to_numpy()); ci = R.ci.to_numpy(); sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy()
    trp, tep = np.flatnonzero(tr), np.flatnonzero(te)
    A_tr = RC.analogs(P4, tr, bcls, trp, fold, fold); A_te = RC.analogs(P4, tr, bcls, tep, np.full(len(R), -1), fold)
    X0 = RC.draws(A_tr, trp, sid, n, wobs, 0); z, _ = RC.pit_z(X0, y[trp], RC.SEED + 9); cg, _ = RC.correlogram(trp, z, xyz, ci, sid, fold)
    zfull = np.full(len(R), np.nan); zfull[trp] = z
    cg0 = arm0_constants([trp[sid[trp] == s] for s in np.unique(sid[trp])], sid, zfull, xyz, RC.EDGES, lambda a, b: RC.corr_fit(a, b), set(big.tolist()))
    check_against_ph35(cg0)
    Dtr, Dte = R.iloc[trp].reset_index(drop=True), R.iloc[tep].reset_index(drop=True)
    Gtr = RC.groups(Dtr, RC.territory_for(range(RC.SPLITS[SP][0][0], RC.SPLITS[SP][0][1] + 1)))
    Gte = RC.groups(Dte, RC.territory_for(range(RC.SPLITS[SP][1][0], RC.SPLITS[SP][1][1] + 1)))
    for sd in SEEDS:
        t0 = time.time()
        Xtr = X0 if sd == 0 else RC.draws(A_tr, trp, sid, n, wobs, sd); Xte = RC.draws(A_te, tep, sid, n, wobs, sd)
        if sd == 0 and not SMOKE:
            chk = RC.period_totals(Dte, Xte, y[tep], n[tep], xyz[tep], ci[tep], Gte, {k: cg[k] for k in ("a", "l", "b")}, 0, kinds_only=("cell2",),
                                   methods=("IND", "C3R"))["cell2"]["q_C3R"]
            ref = Zs["test|cell2|q_C3R|s0"]; assert np.allclose(chk, ref, atol=1e-5), float(np.max(np.abs(chk - ref)))
        for per, D_, X_, rows_, G_ in (("test", Dte, Xte, tep, Gte), ("train", Dtr, Xtr, trp, Gtr)):
            res = RC.period_totals(D_, X_, y[rows_], n[rows_], xyz[rows_], ci[rows_], G_, cg0, sd, methods=("IND", "C3R"),
                                   kinds_only=("cell2", "cell4") if SMOKE else None)
            for kind, r in res.items():
                for f_ in FIELDS:
                    if f_ in r:
                        store.setdefault(f"{per}|{kind}|{f_}", r[f_])
                store[f"{per}|{kind}|q_C3R0|s{sd}"] = r["q_C3R"]; store[f"{per}|{kind}|DE|s{sd}"] = r["DE"]
        print(f"  {ORIGIN} {SP} seed {sd}: {time.time() - t0:.0f}s", flush=True)
    return cg0


def main():
    t0 = time.time(); store = {}
    cg0 = run_hindcast(store) if ORIGIN == "hindcast" else run_daily(store)
    fin = all(np.isfinite(x).all() for k, x in store.items() if "|q_" in k or "|DE|" in k)
    if SMOKE:
        print(ORIGIN, SP, f"smoke ok ({time.time() - t0:.0f}s): arrays {len(store)}, finite {fin}", flush=True)
        return
    assert fin
    np.savez_compressed(E.PARTS / f"PH38C_{ORIGIN}_{SP}.npz", **store)
    (E.PARTS / f"PH38C_{ORIGIN}_{SP}_meta.json").write_text(json.dumps(dict(correlogram_arm0=cg0, seeds=list(SEEDS))))
    print(ORIGIN, SP, f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
