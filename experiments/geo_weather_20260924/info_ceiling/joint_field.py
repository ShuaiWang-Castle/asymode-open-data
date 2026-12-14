"""J2 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): does an event restoration field close J1's shared-event gap, and does a
non-stationary amplitude (deep kernel) beat a stationary copula?

Same marginals as J1: out-of-fold LightGBM of sample I plus the cross-fitted, stratified residual pools. Each pool is sorted by
slowness (mean residual over the evaluation lags); a latent uniform per county and scenario picks the pool curve at that rank, so
all arms share the county marginals and differ only in the dependence across the counties of a storm:
  IND  independent latents (= J1)
  COP  Gaussian copula, corr = a exp(-d / ell), d = chordal distance (a, ell fitted on the training folds)
  FLD  event field, corr = s(z_i) s(z_j) exp(-d / ell), s = sigmoid(MLP(z)) from origin-time context; started at the COP fit,
       so COP is the special case s = sqrt(a)
Dependence parameters: pairwise Gaussian composite likelihood of within-storm normal scores of slowness (pairs <= 300 km), training
folds only. No forecasting model is trained. Torch only (cached LightGBM predictions are read, never fitted here).
  python joint_field.py smoke   first 300 storms, few steps: shapes and checks only, no readings
  python joint_field.py         -> results/v1/info_ceiling/joint_field.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from cohort_kernel import O12, OUT, PRE, SERIES, data  # noqa: E402
from joint_gap import B, BURDEN_EDGES, CELL, EVAL, MAIN_L, MDRAW, NMIN, SEED, cover, crps, spread_skill  # noqa: E402
from restoration_curves import GEOM, OUT_GBM, RES, U, folds  # noqa: E402

PAIR_KM, HIDDEN, WD, GAP_MAX = 300.0, 16, 1e-4, 0.03
STEPS = {"COP": 300, "FLD": 400}
LRS = {"COP": 0.05, "FLD": 0.01}
ARMS = ("IND", "COP", "FLD")
OUTJ = RES / "joint_field.json"


def rows(origin, smoke):
    D, g, Y, M, X, lags, age, wa, kept, ix = data(origin, False)
    if origin == 0:
        pred = np.load(OUT_GBM(False))[ix]; stock = D.peak.to_numpy(float); sfx = "d0"
    else:
        pred = np.load(OUT(O12, "GBM"))["pred"]; sfx = "d12"
        keep = pd.read_parquet(GEOM, columns=U)[U].notna().any(axis=1).to_numpy()
        stock = np.load(SERIES)["series"][keep][ix][:, PRE + O12].astype(float)
    assert pred.shape == Y.shape and np.isfinite(pred).all()
    fl = np.full(len(g), -1)
    for f, (_, te) in enumerate(folds(g)):
        fl[te] = f
    kn = D[f"k_n_{sfx}"].to_numpy(float)
    ctx = np.column_stack([D[f"g{r}_{sfx}"].to_numpy(float) for r in range(3)]
                          + [D.logpeak.to_numpy(float), D.logcust.to_numpy(float), np.nan_to_num(kn, nan=0.0), np.isnan(kn).astype(float)])
    la, lo = np.radians(D.lat.to_numpy(float)), np.radians(D.lon.to_numpy(float))
    xyz = 6371.0 * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    out = dict(g=g, Y=Y, pred=pred, lags=list(lags), fold=fl, stock=stock * np.exp(D.logcust.to_numpy(float)),
               bcls=np.digitize(D.b150.to_numpy(float), BURDEN_EDGES), ctx=ctx, xyz=xyz,
               cx=np.floor(D.lon.to_numpy(float) / CELL).astype(int), cy=np.floor(D.lat.to_numpy(float) / CELL).astype(int))
    assert np.isfinite(ctx).all() and np.isfinite(out["stock"]).all()
    if smoke:
        sel = np.isin(g, np.unique(g)[:300]); out = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in out.items()}
    return out


def strata(R):
    """Slowness, eligibility, each row's stratum under its own test fold, sorted pools per (fold, stratum), training normal scores."""
    Y, pred, fl, lags = R["Y"], R["pred"], R["fold"], R["lags"]
    jev = [lags.index(L) for L in EVAL]; j12 = lags.index(12)
    elig = np.isfinite(Y[:, jev]).all(1)
    slow = np.where(elig, np.nan_to_num(Y[:, jev] - pred[:, jev]).mean(1), np.nan)
    sid = np.full(len(Y), -1); pools = {}; zs = {}
    for f in np.unique(fl):
        tr, te = fl != f, fl == f
        q = np.quantile(pred[tr, j12], [1 / 3, 2 / 3]); st = R["bcls"] * 3 + np.digitize(pred[:, j12], q)
        sid[te] = st[te]
        for s in np.unique(st[te]):
            pool = np.flatnonzero(tr & elig & (st == s))
            if len(pool) == 0:
                pool = np.flatnonzero(tr & elig & (R["bcls"] == s // 3))
            pools[(f, s)] = pool[np.argsort(slow[pool], kind="stable")]
        z = np.full(len(Y), np.nan)                                   # normal scores of training rows, within fold-f strata
        for s in np.unique(st[tr & elig]):
            m = np.flatnonzero(tr & elig & (st == s)); r = np.argsort(np.argsort(slow[m], kind="stable"), kind="stable")
            z[m] = ndtri((r + 0.5) / len(m))
        zs[f] = z
    return slow, elig, sid, pools, zs


def pairs(R, rows_mask):
    """Within-storm pairs (i < j) among the masked rows with chordal distance <= PAIR_KM."""
    g, xyz = R["g"], R["xyz"]; idx = np.flatnonzero(rows_mask); order = idx[np.argsort(g[idx], kind="stable")]
    gs = g[order]; cut = np.r_[0, np.flatnonzero(np.diff(gs)) + 1, len(order)]
    PI, PJ, DD = [], [], []
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a < 2:
            continue
        m = order[a:b]; d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1)
        i, j = np.triu_indices(len(m), 1); k = d[i, j] <= PAIR_KM
        PI.append(m[i[k]]); PJ.append(m[j[k]]); DD.append(d[i, j][k])
    assert PI, "no within-storm pairs"
    return np.concatenate(PI), np.concatenate(PJ), np.concatenate(DD)


def fit(kind, z, pi, pj, dd, ctx, init, steps):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED); torch.set_num_threads(2)
    zi, zj, d = (torch.tensor(v, dtype=torch.float64) for v in (z[pi], z[pj], dd))
    lell = torch.tensor(np.log(init["ell"]), dtype=torch.float64, requires_grad=True)
    if kind == "COP":
        la = torch.tensor(np.log(init["a"] / (1 - init["a"])), dtype=torch.float64, requires_grad=True)
        params, groups = [la, lell], [{"params": [la, lell], "weight_decay": 0.0}]
        amp = lambda: torch.sigmoid(la)  # noqa: E731
        corr = lambda: amp() * torch.exp(-d / torch.exp(lell))  # noqa: E731
    else:
        net = nn.Sequential(nn.Linear(ctx.shape[1], HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1)).double()
        with torch.no_grad():
            net[2].weight.zero_(); net[2].bias.fill_(float(np.log(np.sqrt(init["a"]) / (1 - np.sqrt(init["a"])))))
        x = torch.tensor(ctx, dtype=torch.float64); ti, tj = torch.tensor(pi), torch.tensor(pj)
        groups = [{"params": list(net.parameters()), "weight_decay": WD}, {"params": [lell], "weight_decay": 0.0}]
        sfun = lambda: torch.sigmoid(net(x)).squeeze(-1)  # noqa: E731
        def corr():
            s = sfun(); return s[ti] * s[tj] * torch.exp(-d / torch.exp(lell))
    opt = torch.optim.AdamW(groups, lr=LRS[kind]); hist = []
    for t in range(steps):
        r = corr().clamp(-0.999, 0.999)
        nll = (0.5 * torch.log1p(-r ** 2) + (zi ** 2 - 2 * r * zi * zj + zj ** 2) / (2 * (1 - r ** 2))).mean()
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    with torch.no_grad():
        ell = float(torch.exp(lell))
        if kind == "COP":
            return dict(a=float(amp()), ell=ell, nll=hist), None
        return dict(ell=ell, nll=hist), sfun().numpy()


def latents(R, sid, pools, params, svec):
    """Pool indices [rows, MDRAW] per arm; one Cholesky per test storm, common standard normals across arms."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; n = len(g)
    DR = {a: np.full((n, MDRAW), -1, np.int32) for a in ARMS}; mineig = np.inf
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); assert (fl[m] == f).all()
        xi = np.random.default_rng([SEED, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW))
        K = np.exp(-np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1) / params[f]["COP"]["ell"]) if len(m) > 1 else None
        Kf = np.exp(-np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1) / params[f]["FLD"]["ell"]) if len(m) > 1 else None
        for a in ARMS:
            if a == "IND" or len(m) == 1:
                Z = xi
            else:
                sv = np.full(len(m), np.sqrt(params[f]["COP"]["a"])) if a == "COP" else svec[f][m]
                C = np.outer(sv, sv) * (K if a == "COP" else Kf); np.fill_diagonal(C, 1.0)
                if len(m) <= 400:
                    mineig = min(mineig, float(np.linalg.eigvalsh(C).min()))
                Z = np.linalg.cholesky(C + 1e-9 * np.eye(len(m))) @ xi
            Uu = ndtr(Z)
            for i_loc, i in enumerate(m):
                pool = pools[(f, sid[i])]
                DR[a][i] = pool[np.minimum((Uu[i_loc] * len(pool)).astype(np.int64), len(pool) - 1)]
    for a in ARMS:
        assert (DR[a] >= 0).all() and (fl[DR[a]] != fl[:, None]).all()
    return DR, mineig


def regions(R, v, rng):
    """Real regions (storm x cell, >= NMIN valid rows) and paired pseudo-regions from n distinct other storms (same for all arms)."""
    g = R["g"]; gv = g[v]
    key = pd.MultiIndex.from_arrays([gv, R["cx"][v], R["cy"][v]]); rid, uniq = pd.factorize(key)
    size = np.bincount(rid); kept = np.flatnonzero(size >= NMIN)
    members = [np.flatnonzero(rid == r) for r in kept]
    r_storm = np.array([uniq[r][0] for r in kept])
    cell_rows = {}
    for i, c in enumerate(zip(R["cx"][v], R["cy"][v])):
        cell_rows.setdefault(c, []).append(i)
    pseudo = []
    for k, r in enumerate(kept):
        c = (uniq[r][1], uniq[r][2]); cand = np.array([i for i in cell_rows[c] if gv[i] != r_storm[k]], int); n = size[r]
        if len(cand) == 0 or len(np.unique(gv[cand])) < n:
            pseudo.append(None); continue
        cand = cand[rng.permutation(len(cand))]; _, first = np.unique(gv[cand], return_index=True)
        pseudo.append(cand[first[rng.permutation(len(first))[:n]]])
    sv = np.unique(gv, return_inverse=True)[1]; ssz = np.bincount(sv); storms = [np.flatnonzero(sv == k) for k in np.flatnonzero(ssz >= NMIN)]
    return members, r_storm, pseudo, storms


def boot_ratio(a_num, a_den, b_num, b_den, rng):
    """a_num/a_den - b_num/b_den over per-storm sums, storm-cluster bootstrap."""
    pt = a_num.sum() / a_den.sum() - b_num.sum() / b_den.sum(); k = len(a_num); d = np.empty(B)
    for t in range(B):
        i = rng.integers(0, k, k); d[t] = a_num[i].sum() / a_den[i].sum() - b_num[i].sum() / b_den[i].sum()
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def boot_gain(x, y, rng):
    """1 - sum x / sum y over per-storm sums, storm-cluster bootstrap."""
    pt = 1 - x.sum() / y.sum(); k = len(x); d = np.empty(B)
    for t in range(B):
        i = rng.integers(0, k, k); d[t] = 1 - x[i].sum() / y[i].sum()
    return [float(pt), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def one_lag(R, DR, L, rng_seed):
    j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = np.flatnonzero(np.isfinite(obs)); y = obs[v]; st0 = R["stock"][v]
    members, r_storm, pseudo, storms = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    res, rc = {}, {}
    for a in ARMS:
        S = np.clip(R["pred"][v, j][:, None] + (R["Y"] - R["pred"])[DR[a][v], j], 0, 1.5) * R["stock"][v][:, None]
        c90, c50 = cover(S, y); mem = np.zeros(len(v), bool)
        for mm in members:
            mem[mm] = True
        TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members])
        T0 = np.array([st0[mm].sum() for mm in members])
        r90, r50 = cover(TS, TY); cr = crps(TS, TY); rcr = cr / np.maximum(T0, 1.0)
        PSm = [p for p in pseudo if p is not None]
        PS = np.array([S[p].sum(0) for p in PSm]); PY = np.array([y[p].sum() for p in PSm]); p90, p50 = cover(PS, PY)
        STS = np.array([S[mm].sum(0) for mm in storms]); STY = np.array([y[mm].sum() for mm in storms]); s90, s50 = cover(STS, STY)
        rc[a] = dict(rcrps=ps(rcr), acrps=ps(cr))
        res[a] = dict(
            coverage90=dict(county_members=float(c90[mem].mean()), region=float(r90.mean()), region_paired=float(r90[has_p].mean()),
                            pseudo=float(p90.mean()), storm=float(s90.mean())),
            coverage50=dict(county_members=float(c50[mem].mean()), region=float(r50.mean()), pseudo=float(p50.mean()), storm=float(s50.mean())),
            gap90_vs_pseudo=boot_ratio(ps(p90.astype(float), has_p), ps(np.ones(has_p.sum()), has_p),
                                       ps(r90[has_p].astype(float), has_p), ps(np.ones(has_p.sum()), has_p), np.random.default_rng(rng_seed + 1)),
            rcrps_region=float(rcr.mean()), acrps_region=float(cr.mean()), acrps_storm=float(crps(STS, STY).mean()),
            spread_skill=dict(region=spread_skill(TS, TY), storm=spread_skill(STS, STY)))
    gains = {}
    for x, y_ in (("FLD", "IND"), ("FLD", "COP"), ("COP", "IND")):
        gains[f"{x}_vs_{y_}"] = dict(rcrps=boot_gain(rc[x]["rcrps"], rc[y_]["rcrps"], np.random.default_rng(rng_seed + 2)),
                                     acrps=boot_gain(rc[x]["acrps"], rc[y_]["acrps"], np.random.default_rng(rng_seed + 2)))
    return dict(L=L, regions=len(members), pseudo_regions=int(has_p.sum()), storm_totals=len(storms), arms=res, gains=gains)


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J2)"}
    for origin in (0, 12):
        R = rows(origin, smoke); slow, elig, sid, pools, zs = strata(R)
        params, svec, s_test = {}, {}, np.full(len(R["g"]), np.nan)
        for f in np.unique(R["fold"]):
            tr = (R["fold"] != f) & elig
            pi, pj, dd = pairs(R, tr)
            mu, sd = R["ctx"][R["fold"] != f].mean(0), R["ctx"][R["fold"] != f].std(0); sd[sd < 1e-9] = 1.0
            ctx = (R["ctx"] - mu) / sd
            steps = {k: (30 if smoke else v) for k, v in STEPS.items()}
            cop, _ = fit("COP", zs[f], pi, pj, dd, ctx, dict(a=0.2, ell=100.0), steps["COP"])
            fld, sv = fit("FLD", zs[f], pi, pj, dd, ctx, cop, steps["FLD"])
            params[f] = {"COP": cop, "FLD": fld, "pairs": int(len(pi))}; svec[f] = sv
            s_test[R["fold"] == f] = sv[R["fold"] == f]
            print(f"origin {origin} fold {f}: pairs {len(pi)} | COP a {cop['a']:.3f} ell {cop['ell']:.0f} km nll {cop['nll']}"
                  f" | FLD ell {fld['ell']:.0f} km nll {fld['nll']}", flush=True)
        DR, mineig = latents(R, sid, pools, params, svec)
        print(f"origin {origin}: rows {len(R['g'])} | min eigenvalue (storms <= 400 rows) {mineig:.2e}", flush=True)
        if smoke:
            j = R["lags"].index(MAIN_L); v = np.isfinite(R["Y"][:, j])
            for a in ARMS:
                S = np.clip(R["pred"][v, j][:, None] + (R["Y"] - R["pred"])[DR[a][v], j], 0, 1.5)
                print(f"  smoke {a}: finite {bool(np.isfinite(S).all())} | pool draws differ from IND {float((DR[a] != DR['IND']).mean()):.2f}", flush=True)
            continue
        bc = R["bcls"]
        out[f"origin_{origin}"] = dict(
            fits={str(f): params[f] for f in params},
            s_by_burden_class={c: [float(np.quantile(s_test[bc == k], q)) for q in (.1, .5, .9)] for k, c in enumerate(("<0.5%", "0.5-5%", ">=5%"))},
            lags={f"L{L}": one_lag(R, DR, L, SEED + 100 * origin + L) for L in EVAL})
        m = out[f"origin_{origin}"]["lags"][f"L{MAIN_L}"]
        print(f"  L={MAIN_L}: gains {json.dumps(m['gains'])}", flush=True)
        print("  gap vs pseudo:", {a: m["arms"][a]["gap90_vs_pseudo"] for a in ARMS}, flush=True)
    if smoke:
        return
    m = {o: out[f"origin_{o}"]["lags"][f"L{MAIN_L}"] for o in (0, 12)}
    j2a = all(m[o]["gains"]["FLD_vs_IND"]["rcrps"][1] > 0 and m[o]["arms"]["FLD"]["gap90_vs_pseudo"][0] < GAP_MAX for o in (0, 12))
    j2b = all(m[o]["gains"]["FLD_vs_COP"]["rcrps"][1] > 0 for o in (0, 12))
    out["decision"] = {"J2a_joint_layer": bool(j2a), "J2b_nonstationary_amplitude": bool(j2b),
                       "next": ("register D1 with " + ("FLD" if j2b else "COP")) if j2a else "report to PI"}
    OUTJ.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
