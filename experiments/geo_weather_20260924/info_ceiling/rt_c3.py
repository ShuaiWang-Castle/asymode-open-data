"""J30 (notes/SCC_20261220_ZH.md, registered before running): C3 and its baselines at the real-time origin (rt_rows.py).
Stages
  gbm       LightGBM-L1 per lead (J-series settings, 400 rounds), event-chain-grouped five-fold OOF on the training years and the
            full-training model on the test years, both splits                   -> evidence_cache/rt_gbm.npz
  run SPLIT analog draws (100 nearest training rows in the standardized four-lead prediction space, same burden class, other folds
            for training rows), correlogram from training OOF randomized-PIT normal scores, aggregates of every kind in both
            periods, and per scenario seed the quantiles of the totals of IND, C3R, C3P and SEC (shrinkage empirical copula,
            kappa chosen on training 2-degree regions)        -> nfc_parts/RTX_{split}.npz, RTX_{split}_meta.json
  smoke     J4, the first 40 test and 120 training snapshot storms, seed 0: shapes and checks only (no readings)
Splits: J4 fit 2018-2022 / test 2023-2025; J11 fit 2018-2025 / test 2014-2017. The stored format matches scc_ext.py (PHX) so that
scc_ext_eval's calibration code applies unchanged; rt_eval.py computes the registered readings.
"""
from __future__ import annotations

import sys

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
if _ARGS and _ARGS[0] == "gbm":
    import lightgbm as lgb  # noqa: E402  (LightGBM before anything that may load another OpenMP runtime)

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from probe import ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panel_v1"))
CACHE = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "evidence_cache"
PARTS = ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "nfc_parts"
ROWS, GBM = CACHE / "rt_rows.parquet", CACHE / "rt_gbm.npz"
SEED, MDRAW, NMIN, K_AN, NFOLD = 20261213, 200, 5, 100, 5
WTS = np.array([3.0, 6.0, 9.0, 18.0, 12.0])
LEADS = (6, 12, 24, 48)
RC = [f"r{L}" for L in LEADS]
ARRC = ["a1", "a3", "a6", "a12", "a24"]
SPLITS = {"J4": ((2018, 2022), (2023, 2025)), "J11": ((2018, 2025), (2014, 2017))}
EDGES = np.r_[0, 10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300]
MID = 0.5 * (EDGES[:-1] + EDGES[1:])
EDGES_L = np.r_[300, 450, 600, 800, 1000]
QL = np.array([0.025, 0.05, 0.075, 0.10, 0.50, 0.75, 0.90, 0.925, 0.95, 0.975])
KS_SHAPE, KS_SCAT = (5, 10, 20), (10, 20)
KAPPAS = (1.0, 3.0, 10.0, 30.0)
SEC_KM = 600.0
SEEDS = tuple(range(10))
R_EARTH, RMAX = 6371.0, 20.0
METHODS = ("IND", "C3R", "C3P", "SEC")


def load():
    R = pd.read_parquet(ROWS); keep = np.isfinite(R[RC].to_numpy()).all(1)
    return R[keep].reset_index(drop=True), dict(rows_all=int(len(R)), rows_four_leads=int(keep.sum()))


def features(R):
    hr = (12.0 + R.lon.to_numpy() / 15.0) % 24.0; mo = R.month.to_numpy(float)
    return np.c_[np.log(R.n.to_numpy()), np.log(R.cust.to_numpy()), R.share.to_numpy(), np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
                 np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12), R.year.to_numpy(float), np.log1p(100 * R.g0.to_numpy()),
                 np.log1p(100 * R.g1.to_numpy()), np.log1p(100 * R.g2.to_numpy()), R[ARRC].fillna(-1.0).to_numpy(), R.mx72.to_numpy(),
                 R.dur.to_numpy(), np.log(R.snap_n.to_numpy()), np.log(R.snap_out.to_numpy())].astype(np.float64)


def masks(R, sp):
    (a, b), (c, d) = SPLITS[sp]; yr = R.year.to_numpy(); return (yr >= a) & (yr <= b), (yr >= c) & (yr <= d)


def folds_of(R, tr):
    ch = R.chain.to_numpy(); u = np.unique(ch[tr]); perm = np.random.default_rng(SEED + 301).permutation(len(u))
    fold_of = dict(zip(u[perm].tolist(), (np.arange(len(u)) % NFOLD).tolist())); f = np.full(len(R), -1)
    f[tr] = np.array([fold_of[c] for c in ch[tr].tolist()]); return f


def gbm():
    R, _ = load(); X = features(R); Y = np.clip(R[RC].to_numpy(), 0, RMAX); out = {}
    p = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=1.0,
             seed=SEED, deterministic=True, num_threads=2, verbose=-1)
    for sp in SPLITS:
        tr, te = masks(R, sp); fl = folds_of(R, tr); P = np.full(Y.shape, np.nan)
        for j in range(len(LEADS)):
            for f in range(NFOLD):
                fit, pr = tr & (fl != f), tr & (fl == f)
                P[pr, j] = lgb.train(p, lgb.Dataset(X[fit], Y[fit, j]), 400).predict(X[pr])
            P[te, j] = lgb.train(p, lgb.Dataset(X[tr], Y[tr, j]), 400).predict(X[te])
        out[f"{sp}_pred"] = np.clip(P, 0, RMAX); out[f"{sp}_fold"] = fl
        print(sp, "gbm done: train", int(tr.sum()), "test", int(te.sum()), flush=True)
    np.savez(GBM, **out); print("->", GBM, flush=True)


def xyz_of(lat, lon):
    la, lo = np.radians(lat), np.radians(lon); return R_EARTH * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def analogs(P4, ref, bcls, query, qfold, rfold):
    """[len(query), K_AN] reference rows nearest in the standardized four-lead predictions, same burden class, other folds."""
    mu, sd = P4[ref].mean(0), P4[ref].std(0); Z = (P4 - mu) / sd; A = np.full((len(query), K_AN), -1, np.int64)
    keys = np.c_[bcls[query], qfold[query]]
    for c, f in {tuple(k) for k in keys.tolist()}:
        qi = np.flatnonzero((keys[:, 0] == c) & (keys[:, 1] == f)); rr = np.flatnonzero(ref & (bcls == c) & ((rfold != f) if f >= 0 else True))
        assert len(rr) >= K_AN, f"class {c} fold {f}: {len(rr)} reference rows"
        _, ix = NearestNeighbors(n_neighbors=K_AN).fit(Z[rr]).kneighbors(Z[query[qi]]); A[qi] = rr[ix]
    assert (A >= 0).all()
    return A


def draws(A, rows_pos, sid, n, wobs, sd):
    """Workload draws [len(rows_pos), MDRAW]: analog trajectories scaled by the county's customers out; uniforms per snapshot storm."""
    X = np.empty((len(rows_pos), MDRAW))
    for s in np.unique(sid[rows_pos]):
        ii = np.flatnonzero(sid[rows_pos] == s); U = np.random.default_rng([SEED + sd, int(s), 11]).random((len(ii), MDRAW))
        idx = np.minimum((U * K_AN).astype(np.int64), K_AN - 1); X[ii] = n[rows_pos[ii], None] * wobs[A[ii][np.arange(len(ii))[:, None], idx]]
    return X


def corr_fit(num, cnt):
    """WLS fit of a exp(-d/l) + b with a + b <= 0.99 (amendment 1: rho(D) must be a valid correlation matrix), b = c (0.99 - a)."""
    corr = num / np.maximum(cnt, 1)
    p = least_squares(lambda p: np.sqrt(cnt) * (p[0] * np.exp(-MID / p[1]) + p[2] * (0.99 - p[0]) - corr), x0=[0.3, 60.0, 0.05],
                      bounds=([0, 1, 0], [0.99, 2000, 1])).x
    return np.array([p[0], p[1], p[2] * (0.99 - p[0])])


def pit_z(X, y, seed):
    rng = np.random.default_rng(seed); pit = (X < y[:, None]).mean(1) + (X == y[:, None]).mean(1) * rng.random(len(y))
    return ndtri(np.clip(pit, 0.5 / MDRAW, 1 - 0.5 / MDRAW)), pit


def correlogram(pos, z, xyz, ci, sid, fold):
    """Binned pair-weighted correlogram of normal scores within snapshot storms (<= 300 km), diagnostics, and the SEC pair records."""
    zm, zv = z.mean(), z.var(); nb = len(MID); ss = [s for s in np.unique(sid[pos]) if (sid[pos] == s).sum() >= 2]
    NUM, CNT = np.zeros((len(ss), nb)), np.zeros((len(ss), nb)); numL, cntL = np.zeros(len(EDGES_L) - 1), np.zeros(len(EDGES_L) - 1)
    pk, pp, pf = [], [], []
    for i, s in enumerate(ss):
        ii = np.flatnonzero(sid[pos] == s); zz = (z[ii] - zm); xx = xyz[pos[ii]]
        d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1); iu = np.triu_indices(len(ii), 1); pr = (zz[:, None] * zz[None, :])[iu] / zv; dd = d[iu]
        b = np.digitize(dd, EDGES) - 1; ok = (b >= 0) & (b < nb); NUM[i] = np.bincount(b[ok], pr[ok], minlength=nb); CNT[i] = np.bincount(b[ok], minlength=nb)
        bl = np.digitize(dd, EDGES_L) - 1; okl = (bl >= 0) & (bl < len(EDGES_L) - 1)
        numL += np.bincount(bl[okl], pr[okl], minlength=len(EDGES_L) - 1); cntL += np.bincount(bl[okl], minlength=len(EDGES_L) - 1)
        near = dd <= SEC_KM; c1, c2 = ci[pos[ii]][iu[0][near]], ci[pos[ii]][iu[1][near]]
        pk.append(np.minimum(c1, c2).astype(np.int64) * 10000 + np.maximum(c1, c2)); pp.append(pr[near]); pf.append(np.full(near.sum(), fold[pos[ii[0]]]))
    a, l, b_ = corr_fit(NUM.sum(0), CNT.sum(0)); rb = np.random.default_rng(SEED + 91); boot = []
    for _ in range(200):
        j = rb.integers(0, len(ss), len(ss)); boot.append(corr_fit(NUM[j].sum(0), CNT[j].sum(0)))
    boot = np.array(boot); w = 1.0 / np.maximum(CNT.sum(1), 1)[:, None]
    aw, lw, bw = corr_fit((NUM * w).sum(0) / np.maximum((CNT * w).sum(0), 1e-12) * CNT.sum(0), CNT.sum(0))
    cg = dict(a=float(a), l=float(l), b=float(b_), z_mean=float(zm), z_var=float(zv), corr=(NUM.sum(0) / np.maximum(CNT.sum(0), 1)).tolist(),
              pairs=CNT.sum(0).tolist(), boot_ci={k: [float(np.quantile(boot[:, j], .025)), float(np.quantile(boot[:, j], .975))] for j, k in enumerate("alb")},
              storm_weighted=dict(a=float(aw), l=float(lw), b=float(bw)), long_range=dict(edges=EDGES_L.tolist(), corr=(numL / np.maximum(cntL, 1)).tolist(),
              pairs=cntL.tolist()), storms=len(ss), rows=int(len(pos)))
    pk = np.concatenate(pk) if pk else np.zeros(0, np.int64); pp = np.concatenate(pp) if pp else np.zeros(0); pf = np.concatenate(pf) if pf else np.zeros(0, int)
    return cg, (pk, pp, pf)


def sec_tables(pairs):
    """Unique pair keys with total and per-fold sums and counts of normal-score products."""
    pk, pp, pf = pairs; keys, inv = np.unique(pk, return_inverse=True); K = len(keys)
    S, N = np.bincount(inv, pp, minlength=K), np.bincount(inv, minlength=K).astype(float)
    Sf, Nf = np.zeros((K, NFOLD)), np.zeros((K, NFOLD))
    for f in range(NFOLD):
        m = pf == f; Sf[:, f] = np.bincount(inv[m], pp[m], minlength=K); Nf[:, f] = np.bincount(inv[m], minlength=K)
    return dict(keys=keys, S=S, N=N, Sf=Sf, Nf=Nf)


def sec_matrix(T, cis, Cg, kappa, excl_fold):
    """Shrinkage empirical correlation over the storm's counties: (sum zz' + kappa rho(d)) / (n + kappa), PSD-projected, unit diagonal."""
    n = len(cis); iu = np.triu_indices(n, 1); c1, c2 = cis[iu[0]], cis[iu[1]]
    key = np.minimum(c1, c2).astype(np.int64) * 10000 + np.maximum(c1, c2); j = np.searchsorted(T["keys"], key); j = np.minimum(j, len(T["keys"]) - 1)
    hit = T["keys"][j] == key; S = np.where(hit, T["S"][j], 0.0); N = np.where(hit, T["N"][j], 0.0)
    if excl_fold >= 0:
        S = S - np.where(hit, T["Sf"][j, excl_fold], 0.0); N = N - np.where(hit, T["Nf"][j, excl_fold], 0.0)
    rho = Cg[iu]; val = (S + kappa * rho) / (N + kappa); M = np.eye(n); M[iu] = val; M[(iu[1], iu[0])] = val
    w, V = np.linalg.eigh(M); M = (V * np.clip(w, 1e-6, None)) @ V.T; dg = np.sqrt(np.diag(M)); return M / dg[:, None] / dg[None, :]


def take(Xs, S):
    return np.take_along_axis(Xs, np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1, kind="stable"), axis=1)


def groups(D, terr):
    """All aggregate kinds for one period's rows D (positions 0..len(D)-1): kind -> (members, snapshot-storm ids)."""
    sid = D.sid.to_numpy(); lat, lon = D.lat.to_numpy(), D.lon.to_numpy(); st = D.fips.str[:2].to_numpy(); G = {}

    def by_key(key):
        rid = pd.factorize(key)[0]; order = np.argsort(rid, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(rid[order])) + 1, len(order)]
        mem = [order[a:b] for a, b in zip(cut[:-1], cut[1:]) if b - a >= NMIN]; return mem, np.array([sid[m[0]] for m in mem], dtype=np.int64)
    G["cell2"] = by_key(pd.MultiIndex.from_arrays([sid, np.floor(lon / 2.0).astype(int), np.floor(lat / 2.0).astype(int)]))
    G["cell4"] = by_key(pd.MultiIndex.from_arrays([sid, np.floor(lon / 4.0).astype(int), np.floor(lat / 4.0).astype(int)]))
    G["storm"] = by_key(pd.Index(sid)); G["state"] = by_key(pd.MultiIndex.from_arrays([sid, st]))
    loc = {s: np.flatnonzero(sid == s) for s in np.unique(sid)}
    for K in KS_SHAPE:
        for kind in ("compact", "corridor"):
            mem, sto = [], []
            for s, ii in loc.items():
                if len(ii) < 3 * K:
                    continue
                rng = np.random.default_rng([SEED, 97, int(s), K]); seeds = rng.choice(len(ii), 2, replace=False); th = rng.uniform(0, np.pi, 2)
                la_, lo_ = np.radians(lat[ii]), np.radians(lon[ii])
                for j, c in enumerate(seeds):
                    x = R_EARTH * np.cos(la_[c]) * (lo_ - lo_[c]); y = R_EARTH * (la_ - la_[c])
                    if kind == "compact":
                        dd = np.hypot(x, y)
                    else:
                        a_ = x * np.cos(th[j]) + y * np.sin(th[j]); pe = -x * np.sin(th[j]) + y * np.cos(th[j]); dd = np.hypot(a_ / 6.0, pe)
                    mem.append(ii[np.argsort(dd, kind="stable")[:K]]); sto.append(s)
            G[f"{kind}{K}"] = (mem, np.array(sto, dtype=np.int64))
    for K in KS_SCAT:
        mem, sto = [], []
        for s, ii in loc.items():
            if len(ii) < 3 * K:
                continue
            rng = np.random.default_rng([SEED, 98, int(s), K])
            for _ in range(2):
                mem.append(np.sort(ii[rng.choice(len(ii), K, replace=False)])); sto.append(s)
        G[f"scattered{K}"] = (mem, np.array(sto, dtype=np.int64))
    tm = terr.groupby("GEOID")["us"].apply(list).to_dict(); mem, sto = [], []
    fp = D.fips.to_numpy()
    for s, ii in loc.items():
        bag = {}
        for i in ii:
            for us in tm.get(fp[i], []):
                bag.setdefault(us, []).append(i)
        seen = set()
        for us, m in bag.items():
            if len(m) >= NMIN:
                t = tuple(sorted(m))
                if t not in seen:
                    seen.add(t); mem.append(np.array(t)); sto.append(s)
    G["utility"] = (mem, np.array(sto, dtype=np.int64))
    return G


def territory_for(years):
    import statics_v1 as sv
    t = sv.territory(2017 if max(years) <= 2017 else 2023)
    st = t[[c for c in t.columns if c.strip() == "State"][0]].astype(str).str.upper()
    return pd.DataFrame(dict(GEOID=t.GEOID.astype(str).str.zfill(5), us=t.u.astype(str) + "|" + st))


def period_totals(D, Xw, y, n, xyz, ci, G, cg, sd, T=None, kappa=None, fold_of_storm=None, kinds_only=None, methods=METHODS):
    """Per kind: quantiles of the totals / T0 per method, y / T0, n, storm, DE (the correlogram's design effect)."""
    sid = D.sid.to_numpy(); loc = {s: np.flatnonzero(sid == s) for s in np.unique(sid)}; sig = Xw.std(1); kinds = kinds_only or list(G)
    need = sorted({int(s) for k in kinds for s in G[k][1]}); Xm = {m: (Xw if m == "IND" else np.zeros_like(Xw)) for m in methods}; Cst = {}
    for s in need:
        ii = loc[s]; nn = len(ii); Xs = np.sort(Xw[ii], axis=1); xx = xyz[ii]; d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1)
        xi = np.random.default_rng([SEED + sd, int(s), 81]).standard_normal((nn, MDRAW))
        C = cg["a"] * np.exp(-d / cg["l"]) + cg["b"]; np.fill_diagonal(C, 1.0); Cst[s] = C
        if "C3R" in methods:
            Xm["C3R"][ii] = take(Xs, np.linalg.cholesky(C + 1e-9 * np.eye(nn)) @ xi)
        if "C3P" in methods:
            pm = np.random.default_rng([SEED + sd, int(s), 83]).permutation(nn); dp = d[np.ix_(pm, pm)]
            Cp = cg["a"] * np.exp(-dp / cg["l"]) + cg["b"]; np.fill_diagonal(Cp, 1.0); Xm["C3P"][ii] = take(Xs, np.linalg.cholesky(Cp + 1e-9 * np.eye(nn)) @ xi)
        if "SEC" in methods:
            M = sec_matrix(T, ci[ii], C, kappa, fold_of_storm.get(s, -1) if fold_of_storm is not None else -1)
            Xm["SEC"][ii] = take(Xs, np.linalg.cholesky(M + 1e-9 * np.eye(nn)) @ xi)
    res = {}
    for kind in kinds:
        mem, sto = G[kind]
        if not len(mem):
            continue
        T0 = np.array([48.0 * n[m].sum() for m in mem]); Y = np.array([y[m].sum() for m in mem]) / T0; DE = np.empty(len(mem))
        for gi, m in enumerate(mem):
            ii = loc[sto[gi]]; p_ = np.searchsorted(ii, m); sm = sig[m]; den = (sm ** 2).sum()
            DE[gi] = float(sm @ Cst[sto[gi]][np.ix_(p_, p_)] @ sm / den) if den > 0 else 1.0
        r = dict(n=np.array([len(m) for m in mem]), storm=sto, y=Y, T0=T0, DE=DE, time=np.array([D.day.to_numpy()[loc[s_]].min() for s_ in sto]),
                 year=np.array([D.year.to_numpy()[loc[s_][0]] for s_ in sto]), chain=np.array([D.chain.to_numpy()[loc[s_][0]] for s_ in sto]))
        for m in methods:
            Tm = np.array([Xm[m][mm].sum(0) for mm in mem]) / T0[:, None]; r[f"q_{m}"] = np.quantile(Tm, QL, axis=1).T.astype(np.float32)
        res[kind] = r
    return res


def winkler(l_, h_, y, al):
    return (h_ - l_) + (2 / al) * np.clip(l_ - y, 0, None) + (2 / al) * np.clip(y - h_, 0, None)


def stretch_wk(r, m, al=0.10):
    """Mean Winkler of method m's totals after one pooled stretch factor fitted on the same aggregates (used to choose kappa)."""
    Q = r[f"q_{m}"].astype(float); y = r["y"]; md, l_, h_ = Q[:, 4], Q[:, 1], Q[:, 8]
    s = np.maximum((md - y) / np.maximum(md - l_, 1e-12), (y - md) / np.maximum(h_ - md, 1e-12)); k = int(np.ceil((len(s) + 1) * (1 - al)))
    f = np.sort(s)[min(k, len(s)) - 1]; return float(winkler(md - f * (md - l_), md + f * (h_ - md), y, al).mean())


def run(sp, smoke=False):
    R, cnt = load(); Z = np.load(GBM); P4 = Z[f"{sp}_pred"]; fold = Z[f"{sp}_fold"]; tr, te = masks(R, sp)
    wobs = WTS[0] + (np.clip(R[RC].to_numpy(), 0, RMAX) * WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    xyz = xyz_of(R.lat.to_numpy(), R.lon.to_numpy()); ci = R.ci.to_numpy(); sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy()
    trp, tep = np.flatnonzero(tr), np.flatnonzero(te)
    if smoke:
        trp = trp[np.isin(sid[trp], np.unique(sid[trp])[:120])]; tep = tep[np.isin(sid[tep], np.unique(sid[tep])[:40])]
    A_tr = analogs(P4, tr, bcls, trp, fold, fold); A_te = analogs(P4, tr, bcls, tep, np.full(len(R), -1), fold)
    X0 = draws(A_tr, trp, sid, n, wobs, 0); z, _ = pit_z(X0, y[trp], SEED + 9)
    cg, pairs = correlogram(trp, z, xyz, ci, sid, fold); T = sec_tables(pairs)
    print(f"J30 {sp}: correlogram a {cg['a']:.3f} l {cg['l']:.1f} b {cg['b']:.3f} | train rows {len(trp)} storms {cg['storms']} | SEC pairs {len(T['keys'])}", flush=True)
    Dtr, Dte = R.iloc[trp].reset_index(drop=True), R.iloc[tep].reset_index(drop=True)
    terr_tr, terr_te = territory_for(range(SPLITS[sp][0][0], SPLITS[sp][0][1] + 1)), territory_for(range(SPLITS[sp][1][0], SPLITS[sp][1][1] + 1))
    Gtr, Gte = groups(Dtr, terr_tr), groups(Dte, terr_te)
    fos = {int(s): int(fold[trp][Dtr.sid.to_numpy() == s][0]) for s in np.unique(Dtr.sid.to_numpy())}
    # kappa for SEC: training 2-degree regions, seed 0, pooled stretch factor, mean Winkler at alpha 0.10
    ksel = {}
    for kp in KAPPAS:
        r0 = period_totals(Dtr, X0, y[trp], n[trp], xyz[trp], ci[trp], Gtr, cg, 0, T, kp, fos, kinds_only=["cell2"], methods=("IND", "SEC"))
        ksel[kp] = stretch_wk(r0["cell2"], "SEC")
    kappa = min(ksel, key=ksel.get); print(f"J30 {sp}: SEC kappa {kappa} (training 2-degree Winkler {ksel})", flush=True)
    store, meta = {}, dict(split=sp, correlogram=cg, kappa=kappa, kappa_wk=ksel, counts=cnt, train_rows=int(len(trp)), test_rows=int(len(tep)),
                           groups_train={k: len(v[0]) for k, v in Gtr.items()}, groups_test={k: len(v[0]) for k, v in Gte.items()},
                           storms_test=int(len(np.unique(Dte.sid))), chains_test=int(len(np.unique(Dte.chain))))
    for sd in ((0,) if smoke else SEEDS):
        Xtr = X0 if sd == 0 else draws(A_tr, trp, sid, n, wobs, sd); Xte = draws(A_te, tep, sid, n, wobs, sd)
        for per, D_, X_, rows_, G_, fo in (("train", Dtr, Xtr, trp, Gtr, fos), ("test", Dte, Xte, tep, Gte, None)):
            res = period_totals(D_, X_, y[rows_], n[rows_], xyz[rows_], ci[rows_], G_, cg, sd, T, kappa, fo)
            for kind, r in res.items():
                for f_ in ("n", "storm", "y", "T0", "time", "year", "chain"):
                    store.setdefault(f"{per}|{kind}|{f_}", r[f_])
                store[f"{per}|{kind}|DE|s{sd}"] = r["DE"]
                for m in METHODS:
                    store[f"{per}|{kind}|q_{m}|s{sd}"] = r[f"q_{m}"]
        if sd == 0:
            pz, pit = pit_z(Xte, y[tep], SEED + 93); meta["test_pit_hist"] = (np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)).tolist()
            meta["test_z_moments"] = [float(pz.mean()), float(pz.var())]
            meta["county_cov_IND"] = {str(al): float(((np.quantile(Xte, al / 2, axis=1) <= y[tep]) & (y[tep] <= np.quantile(Xte, 1 - al / 2, axis=1))).mean())
                                      for al in (0.05, 0.10, 0.15, 0.20)}
            meta["test_refit"] = correlogram(tep, pz, xyz, ci, sid, np.zeros(len(R), int))[0]
        print(f"  J30 {sp} seed {sd} done", flush=True)
    tag = "_smoke" if smoke else ""
    np.savez_compressed(PARTS / f"RTX_{sp}{tag}.npz", **store)
    (PARTS / f"RTX_{sp}{tag}_meta.json").write_text(json.dumps(meta, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    if smoke:
        print("smoke shapes:", {k: v.shape for k, v in list(store.items())[:12]}, "| kinds test", meta["groups_test"], "| kinds train", meta["groups_train"], flush=True)
    print("->", PARTS / f"RTX_{sp}{tag}.npz", flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "gbm":
        gbm()
    elif _ARGS and _ARGS[0] == "smoke":
        run("J4", smoke=True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1])
    else:
        print(__doc__)
