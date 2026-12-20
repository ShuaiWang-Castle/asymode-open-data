"""Post hoc PH4-PH12 (notes/SCC_20261220_ZH.md, registered 2026-12-20 02:00; does not change J29's verdicts): an extended J29 run that
stores, per aggregate, the quantiles of the scenario totals before calibration, so that calibration rules, prospective and
time-ordered calibration, irregular aggregates, one-sided decisions and joint scores can be evaluated offline (scc_ext_eval.py).

Per split (J4, J11), analog margin, scenario seeds 0-9 (seeds 0-1 draw the same county samples as J29):
  test aggregates    cell2, cell4, storm (J29), state (one state within a storm, >= NMIN counties), compactK and corridorK for
                     K = 5, 10, 20 (storms with >= 3K counties, two seed counties per storm; compact = the K counties nearest the seed,
                     corridor = the K nearest in an anisotropic distance whose along-axis component is divided by 6, random axis)
  training aggregates the same kinds on the training storms, with out-of-fold analog draws (scc.analog_sets, own fold excluded)
  methods            IND, C3R (correlogram copula before calibration), C3P (locations permuted within the storm); seeds 0-1 of the
                     test period also ATC and NFC (J26's stored ranks) and C3R with b at the development folds' extremes
  stored             quantiles QL of each total / T0, y / T0, n, storm, kind, DE (the correlogram's design effect), storm time
                     (earliest county peak hour) and year; seeds 0-1: the full 2-degree scenario totals (joint scores)
  county level       coverage of county central intervals (IND, ATC, NFC), PIT histogram and normal-score moments (IND)
  correlogram        storm bootstrap (B = 200), storm-weighted fit, bins beyond 300 km, refit on the test period (descriptive)
  python scc_ext.py smoke          J4, few storms, seed 0: shapes and checks only (no readings)
  python scc_ext.py run J4|J11     -> nfc_parts/PHX_{split}.npz and PHX_{split}_meta.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_an as jan  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_period3 as jp  # noqa: E402
import scc  # noqa: E402
import scc_test as s3  # noqa: E402
from cohort_kernel import data as ck_data  # noqa: E402
from joint_decision import WTS  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_gap import EVAL, MDRAW, NMIN, SEED  # noqa: E402

SEEDS = tuple(range(10))
QL = np.array([0.025, 0.05, 0.075, 0.10, 0.50, 0.75, 0.90, 0.925, 0.95, 0.975])
KS_SHAPE = (5, 10, 20)
B_EXT = (0.015, 0.039)                                    # the development folds' extremes of b (TX31)
EDGES_L = np.r_[300, 450, 600, 800, 1000]
R_EARTH = 6371.0


def meta_rows(split, R):
    """County FIPS, state code, peak hour (h from 2018-01-01) and year per row of R (row-aligned; checked by coordinates)."""
    df = ck_data(0, False)[0]
    if split == "J11":
        d3 = pd.read_parquet(jp.P3 / "regional_context_rows.parquet"); df = pd.concat([df[d3.columns.intersection(df.columns)], d3[d3.columns.intersection(df.columns)]])
    lat = np.degrees(np.arcsin(R["xyz"][:, 2] / R_EARTH)); lon = np.degrees(np.arctan2(R["xyz"][:, 1], R["xyz"][:, 0]))
    assert len(df) == len(lat) and np.abs(df.lat.to_numpy(float) - lat).max() < 1e-6 and np.abs(df.lon.to_numpy(float) - lon).max() < 1e-6
    fips = df.county.astype(str).str.zfill(5).to_numpy()
    return dict(state=np.array([int(f[:2]) for f in fips]), tpk=df.tpk.to_numpy(float), year=df.year.to_numpy(float), lat=lat, lon=lon)


def corr_fit(num, cnt):
    corr = num / np.maximum(cnt, 1)
    return least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-s3.MID / p[1]) + p[2] - corr), x0=[0.3, 60.0, 0.02],
                         bounds=([0, 1, 0], [1, 2000, 0.5])).x


def correlogram_ext(R, smoke):
    """J29's correlogram (same random numbers) plus its out-of-fold analog sets and diagnostics."""
    fl = R["fold"]; jev = [R["lags"].index(L) for L in EVAL]; Y4 = R["Y"][:, jev]; xyz = R["xyz"]
    tr = np.flatnonzero((fl < jh.TEST) & np.isfinite(Y4).all(1))
    if smoke:
        tr = tr[np.isin(R["g"][tr], np.unique(R["g"][tr])[:600])]
    A = scc.analog_sets(R, tr, fl < jh.TEST, fold_excl=True); Arow = np.full((len(R["g"]), scc.K_AN), -1); Arow[tr] = A
    obs = scc.WTS[0] + (Y4 * np.array(scc.WTS[1:])).sum(1); rng = np.random.default_rng(SEED + 9); nb = len(s3.MID); zs = {}
    for s in np.unique(R["g"][tr]):
        rs_ = tr[R["g"][tr] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_)); zs[s] = (rs_, ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW)))
    allz = np.concatenate([z for _, z in zs.values()]); zm, zv = allz.mean(), allz.var()
    ss = [s for s, (rs_, _) in zs.items() if len(rs_) >= 2]; NUM = np.zeros((len(ss), nb)); CNT = np.zeros((len(ss), nb))
    numL, cntL = np.zeros(len(EDGES_L) - 1), np.zeros(len(EDGES_L) - 1)
    for i, s in enumerate(ss):
        rs_, z = zs[s]; d = np.linalg.norm(xyz[rs_][:, None, :] - xyz[rs_][None, :, :], axis=-1); iu = np.triu_indices(len(rs_), 1)
        pr = ((z[:, None] - zm) * (z[None, :] - zm))[iu] / zv; b = np.digitize(d[iu], s3.EDGES) - 1; ok = (b >= 0) & (b < nb)
        NUM[i] = np.bincount(b[ok], pr[ok], minlength=nb); CNT[i] = np.bincount(b[ok], minlength=nb)
        bl = np.digitize(d[iu], EDGES_L) - 1; okl = (bl >= 0) & (bl < len(EDGES_L) - 1)
        numL += np.bincount(bl[okl], pr[okl], minlength=len(EDGES_L) - 1); cntL += np.bincount(bl[okl], minlength=len(EDGES_L) - 1)
    a, l, b_ = corr_fit(NUM.sum(0), CNT.sum(0))
    rb = np.random.default_rng(SEED + 91); boot = []
    for _ in range(200):
        i = rb.integers(0, len(ss), len(ss)); boot.append(corr_fit(NUM[i].sum(0), CNT[i].sum(0)))
    boot = np.array(boot); w = 1.0 / np.maximum(CNT.sum(1), 1)[:, None]
    aw, lw, bw = corr_fit((NUM * w).sum(0) / (CNT * w).sum(0) * CNT.sum(0), CNT.sum(0))
    diag = dict(a=float(a), l=float(l), b=float(b_), z_mean=float(zm), z_var=float(zv), corr=(NUM.sum(0) / np.maximum(CNT.sum(0), 1)).tolist(),
                pairs=CNT.sum(0).tolist(), boot_ci={k: [float(np.quantile(boot[:, j], .025)), float(np.quantile(boot[:, j], .975))] for j, k in enumerate("alb")},
                storm_weighted=dict(a=float(aw), l=float(lw), b=float(bw)), long_range=dict(edges=EDGES_L.tolist(), corr=(numL / np.maximum(cntL, 1)).tolist(),
                pairs=cntL.tolist()), storms=len(zs), rows=int(len(tr)))
    return diag, Arow


def test_refit(R, v, X, y, stock):
    """Descriptive (uses test outcomes): the correlogram refitted to the test rows' normal scores within their analog draws (seed 0)."""
    rng = np.random.default_rng(SEED + 93); pit = (X < y[:, None]).mean(1) + (X == y[:, None]).mean(1) * rng.random(len(y))
    z = ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW)); zm, zv = z.mean(), z.var(); nb = len(s3.MID); num, cnt = np.zeros(nb), np.zeros(nb)
    gv = R["g"][v]
    for s in np.unique(gv):
        ii = np.flatnonzero(gv == s)
        if len(ii) < 2:
            continue
        xyz = R["xyz"][v[ii]]; d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1); iu = np.triu_indices(len(ii), 1)
        pr = ((z[ii][:, None] - zm) * (z[ii][None, :] - zm))[iu] / zv; b = np.digitize(d[iu], s3.EDGES) - 1; ok = (b >= 0) & (b < nb)
        num += np.bincount(b[ok], pr[ok], minlength=nb); cnt += np.bincount(b[ok], minlength=nb)
    a, l, b_ = corr_fit(num, cnt)
    hist = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    return dict(a=float(a), l=float(l), b=float(b_), corr=(num / np.maximum(cnt, 1)).tolist(), pairs=cnt.tolist()), dict(
        pit_hist=hist.tolist(), z_mean=float(zm), z_var=float(zv))


def shapes(R, v, M, kind_k):
    """compactK / corridorK members (positions in v): two seed counties per storm with >= 3K counties."""
    kind, K = kind_k; gv = R["g"][v]; out, sto = [], []
    for s in np.unique(gv):
        ii = np.flatnonzero(gv == s)
        if len(ii) < 3 * K:
            continue
        rng = np.random.default_rng([SEED, 97, int(s) % (2 ** 31), K]); seeds = rng.choice(len(ii), 2, replace=False); th = rng.uniform(0, np.pi, 2)
        lat, lon = np.radians(M["lat"][v[ii]]), np.radians(M["lon"][v[ii]])
        for j, c in enumerate(seeds):
            x = R_EARTH * np.cos(lat[c]) * (lon - lon[c]); y = R_EARTH * (lat - lat[c])
            if kind == "compact":
                dd = np.hypot(x, y)
            else:
                al_ = x * np.cos(th[j]) + y * np.sin(th[j]); pe = -x * np.sin(th[j]) + y * np.cos(th[j]); dd = np.hypot(al_ / 6.0, pe)
            out.append(ii[np.argsort(dd, kind="stable")[:K]]); sto.append(s)
    return out, np.array(sto, dtype=np.int64)


def build_groups(R, v, M):
    """All aggregate kinds for the rows v: dict kind -> (members as positions in v, storm ids)."""
    G = {k: s3.groups(R, v, k) for k in s3.KINDS}
    gv = R["g"][v]; st = M["state"][v]; key = pd.MultiIndex.from_arrays([gv, st]); rid = pd.factorize(key)[0]
    order = np.argsort(rid, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1, len(order)]
    mem = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= NMIN]; G["state"] = (mem, np.array([gv[m[0]] for m in mem], dtype=np.int64))
    for K in KS_SHAPE:
        for kind in ("compact", "corridor"):
            G[f"{kind}{K}"] = shapes(R, v, M, (kind, K))
    return G


def reorder_storm(Xs, xyz, a, l, b, sd, s, perm_too=True, b_alt=()):
    """C3R (and C3P, C3R with other b) scenario matrices for one storm's counties; Xs = county workloads sorted per row."""
    n = len(Xs); d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    xi = np.random.default_rng([SEED + sd, int(s) % (2 ** 31), 81]).standard_normal((n, MDRAW))

    def lat(dm, bb):
        C = a * np.exp(-dm / l) + bb; np.fill_diagonal(C, 1.0); return np.linalg.cholesky(C + 1e-9 * np.eye(n)) @ xi, C

    S, C = lat(d, b); out = {"C3R": s3.take(Xs, S)}
    if perm_too:
        perm = np.random.default_rng([SEED + sd, int(s) % (2 ** 31), 83]).permutation(n); Sp, _ = lat(d[np.ix_(perm, perm)], b); out["C3P"] = s3.take(Xs, Sp)
    for bb in b_alt:
        Sb, _ = lat(d, bb); out[f"C3R_b{bb:g}"] = s3.take(Xs, Sb)
    return out, C


def period_totals(R, v, X, y, stock, G, cg, sd, M, extra=None, b_alt=(), full_kinds=()):
    """Per kind: quantiles of the totals (/T0) per method, y/T0, n, storm, DE; full scenario totals for full_kinds."""
    gv = R["g"][v]; loc = {s: np.flatnonzero(gv == s) for s in np.unique(gv)}; sig = X.std(1)
    need = sorted({int(s) for _, (_, sto) in G.items() for s in sto}); methods = ["IND", "C3R", "C3P"] + list(extra or {}) + [f"C3R_b{bb:g}" for bb in b_alt]
    Xm = {m: np.zeros_like(X) for m in methods if m != "IND"}; Xm["IND"] = X; Cst = {}
    for m in (extra or {}):
        Xm[m] = extra[m]
    for s in need:
        ii = loc[s]; Xs = np.sort(X[ii], axis=1); out, C = reorder_storm(Xs, R["xyz"][v[ii]], cg["a"], cg["l"], cg["b"], sd, s, True, b_alt)
        for m, Z in out.items():
            Xm[m][ii] = Z
        Cst[s] = C
    res = {}
    for kind, (mem, sto) in G.items():
        if not len(mem):
            continue
        T0 = np.array([48.0 * stock[m].sum() for m in mem]); Y = np.array([y[m].sum() for m in mem]) / T0
        DE = np.empty(len(mem))
        for gi, m in enumerate(mem):
            ii = loc[sto[gi]]; p_ = np.searchsorted(ii, m); sm = sig[m]; den = (sm ** 2).sum()
            DE[gi] = float(sm @ Cst[sto[gi]][np.ix_(p_, p_)] @ sm / den) if den > 0 else 1.0
        r = dict(n=np.array([len(m) for m in mem]), storm=sto, y=Y.astype(np.float64), T0=T0, DE=DE,
                 time=np.array([M["tpk"][v[loc[s_]]].min() for s_ in sto]), year=np.array([M["year"][v[loc[s_]][0]] for s_ in sto]))
        for m in methods:
            T = np.array([Xm[m][mm].sum(0) for mm in mem]) / T0[:, None]
            r[f"q_{m}"] = np.quantile(T, QL, axis=1).T.astype(np.float32)
            if kind in full_kinds:
                r[f"full_{m}"] = T.astype(np.float32)
        res[kind] = r
    return res


def county_diag(X, y, Xa):
    """Coverage of county central intervals per method, PIT histogram and normal-score moments of IND (test rows)."""
    out = {}
    for m, Z in Xa.items():
        out[m] = {str(al): float(((np.quantile(Z, al / 2, axis=1) <= y) & (y <= np.quantile(Z, 1 - al / 2, axis=1))).mean()) for al in scc.ALPHAS}
    rng = np.random.default_rng(SEED + 95); pit = (X < y[:, None]).mean(1) + (X == y[:, None]).mean(1) * rng.random(len(y))
    z = ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW))
    out["pit_hist_IND"] = (np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)).tolist(); out["z_mean"] = float(z.mean()); out["z_var"] = float(z.var())
    out["share_y_above_all_draws"] = float((y > X.max(1)).mean()); out["share_y_below_all_draws"] = float((y < X.min(1)).mean())
    return out


def wl_from(R, rows, stv, E, J):
    acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
    for k, (w, j) in enumerate(zip(WTS[1:], J)):
        acc = acc + w * np.clip(R["pred"][rows, j][:, None] + E[:, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
    return acc


def run(split, smoke):
    R, _ = rows_b(split, 0, False); M = meta_rows(split, R); stock = R["stock"]; J = [R["lags"].index(x) for x in EVAL]
    fl = R["fold"]; jev = J; Y4 = R["Y"][:, jev]
    cg, Arow = correlogram_ext(R, smoke)
    reg = json.loads((s3.RES / "scc_test.json").read_text())[split]["correlogram"] if not smoke else None
    if reg is not None:
        assert all(abs(cg[k] - reg[k]) < 1e-6 for k in ("a", "l", "b")), (cg, reg)
    print(f"PHX {split}: correlogram {'fitted on the smoke subset' if smoke else 'reproduces J29'} | training rows {cg['rows']} storms {cg['storms']}", flush=True)
    A, P4, Y4a = jan.analog_sets(R)
    te = np.flatnonzero(fl == jh.TEST); pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te))
    use = np.unique(R["g"][te]); use = use[:60] if smoke else use
    te_u = te[np.isin(R["g"][te], use)]; obs = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs[te_u]).all(1)]
    yv = WTS[0] * stock[v] + (obs[v] * np.array(WTS[1:])).sum(1)
    tr = np.flatnonzero((fl < jh.TEST) & np.isfinite(Y4).all(1) & (Arow[:, 0] >= 0))
    if smoke:
        tr = tr[np.isin(R["g"][tr], np.unique(R["g"][tr])[:300])]
    ytr = stock[tr] * (WTS[0] + (Y4[tr] * np.array(WTS[1:])).sum(1))
    Gte, Gtr = build_groups(R, v, M), build_groups(R, tr, M)
    meta = dict(split=split, correlogram=cg, QL=QL.tolist(), kinds=sorted(Gte), seeds=list(SEEDS), groups_test={k: len(g[0]) for k, g in Gte.items()},
                groups_train={k: len(g[0]) for k, g in Gtr.items()}, county={}, seeds_done=[])
    store = {}
    for sd in ((0,) if smoke else SEEDS):
        E = jan.an_draws(R, A, P4, Y4a, te, pos, sd, use); Xte = wl_from(R, v, stock[v], E[pos[v]], J)
        extra = {}
        if sd in (0, 1) and not smoke:
            rk = dict(np.load(jn.PARTS / f"J26_{split}_s{sd}_ranks.npz")); assert np.array_equal(rk.pop("te"), te)
            srt = np.sort(E[pos[v]], axis=1)
            for a in ("ATC", "NFC"):
                extra[a] = wl_from(R, v, stock[v], np.take_along_axis(srt, rk[a][pos[v]].astype(np.int64), axis=1), J)
            meta["county"][str(sd)] = county_diag(Xte, yv, {"IND": Xte, **extra})
            if sd == 0:
                meta["test_refit"], meta["test_pit"] = test_refit(R, v, Xte, yv, stock)
        gtr = R["g"][tr]
        Dtr = np.empty((len(tr), MDRAW), np.int64)
        for s in np.unique(gtr):
            m = np.flatnonzero(gtr == s); Dtr[m] = scc.ind_draws(Arow[tr[m]], s, sd, len(m))
        Xtr = stock[tr][:, None] * scc.wfrac(Y4[Dtr])
        res_te = period_totals(R, v, Xte, yv, stock[v], Gte, cg, sd, M, extra, B_EXT if sd in (0, 1) and not smoke else (), ("cell2",) if sd in (0, 1) else ())
        res_tr = period_totals(R, tr, Xtr, ytr, stock[tr], Gtr, cg, sd, M)
        for per, res in (("test", res_te), ("train", res_tr)):
            for kind, r in res.items():
                for k, x in r.items():
                    if k in ("n", "storm", "y", "T0", "time", "year") and sd != SEEDS[0]:
                        continue
                    store[f"{per}|{kind}|{k}" + ("" if k in ("n", "storm", "y", "T0", "time", "year") else f"|s{sd}")] = x
        meta["seeds_done"].append(sd)
        if smoke:
            chk = all(np.allclose(np.sort(res_te[k]["q_IND"], 1), res_te[k]["q_IND"]) for k in res_te)
            kt = ", ".join(f"{k}: {len(res_te[k]['n'])}" for k in res_te); kr = ", ".join(f"{k}: {len(res_tr[k]['n'])}" for k in res_tr)
            fin = all(np.isfinite(x).all() for r in res_te.values() for x in r.values() if isinstance(x, np.ndarray))
            de1 = all((r["DE"] >= 1 - 1e-6).all() for r in res_te.values())
            print(f"  smoke PHX {split} seed {sd}: test kinds {{{kt}}} | train kinds {{{kr}}} | quantiles monotone {chk} | finite {fin} | DE >= 1 {de1}", flush=True)
        else:
            print(f"  PHX {split} seed {sd} done", flush=True)
    if not smoke:
        np.savez_compressed(jn.PARTS / f"PHX_{split}.npz", **store)
        (jn.PARTS / f"PHX_{split}_meta.json").write_text(json.dumps(s3.jsonable(meta)))


if __name__ == "__main__":
    stage = _ARGS[0] if _ARGS else ""
    if stage == "smoke":
        run("J4", True)
    elif stage == "run":
        run(_ARGS[1], False)
