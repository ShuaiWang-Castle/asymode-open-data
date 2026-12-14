"""J2r (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): dynamic dependence across the counties of a storm. Same rows, marginals,
regions, pseudo-regions, metrics and bootstrap as J2 (joint_field.py); only the map from latent field to pool curve changes.
  IND  independent latents (= J1, J2)
  COP  J2's stationary copula on the slowness rank (reproduces J2's numbers)
  DYN  two independent stationary fields per storm, corr a_k exp(-d / ell_k): Z1 picks one of K equal-count bins of the pool
       sorted by the early index (mean residual at 6 and 12 h); Z2 picks the position inside the bin, sorted by the late index
       (mean residual at 24 and 48 h). (U1, U2) is uniform on the unit square for each county, so every pool curve keeps its
       probability (bin sizes differ by at most one) and the marginals equal IND's; the draws are observed residual curves.
Field parameters: pairwise Gaussian composite likelihood (joint_field.fit, COP form) of within-storm normal scores of the early
index (field 1) and of the within-bin rank of the late index (field 2), training folds only. No forecasting model is trained.
  python joint_dyn.py smoke   first 300 storms, few steps: shapes and checks only, no readings
  python joint_dyn.py         -> results/v1/info_ceiling/joint_dyn.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr, ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_field import GAP_MAX, STEPS, boot_gain, boot_ratio, fit, pairs, regions, rows, strata  # noqa: E402
from joint_gap import EVAL, MAIN_L, MDRAW, SEED, cover, crps, spread_skill  # noqa: E402
from restoration_curves import RES  # noqa: E402

K_BINS, EARLY, LATE = 10, (6, 12), (24, 48)
ARMS = ("IND", "COP", "DYN")
OUTR = RES / "joint_dyn.json"
INIT = dict(a=0.2, ell=100.0)


def dyn_strata(R, elig):
    """Per (fold, stratum): pool split into equal-count bins by the early index, each bin sorted by the late index (flat array,
    offsets, sizes); training normal scores of the early index (field 1) and of the within-bin late rank (field 2)."""
    Y, pred, fl, lags = R["Y"], R["pred"], R["fold"], R["lags"]
    res = np.nan_to_num(Y - pred); j12 = lags.index(12)
    e = res[:, [lags.index(L) for L in EARLY]].mean(1); l = res[:, [lags.index(L) for L in LATE]].mean(1)

    def split(pool):
        pool = pool[np.argsort(e[pool], kind="stable")]; k = min(K_BINS, len(pool))
        parts = [b[np.argsort(l[b], kind="stable")] for b in np.array_split(pool, k)]
        sizes = np.array([len(b) for b in parts]); return np.concatenate(parts), np.r_[0, np.cumsum(sizes)[:-1]], sizes, parts

    bins, z1, z2 = {}, {}, {}
    for f in np.unique(fl):
        tr, te = fl != f, fl == f
        q = np.quantile(pred[tr, j12], [1 / 3, 2 / 3]); st = R["bcls"] * 3 + np.digitize(pred[:, j12], q)
        for s in np.unique(st[te]):
            pool = np.flatnonzero(tr & elig & (st == s))
            if len(pool) == 0:
                pool = np.flatnonzero(tr & elig & (R["bcls"] == s // 3))
            bins[(f, s)] = split(pool)[:3]
        a, b = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
        for s in np.unique(st[tr & elig]):
            m = np.flatnonzero(tr & elig & (st == s)); r = np.argsort(np.argsort(e[m], kind="stable"), kind="stable")
            a[m] = ndtri((r + 0.5) / len(m))
            for part in split(m)[3]:
                b[part] = ndtri((np.arange(len(part)) + 0.5) / len(part))
        z1[f], z2[f] = a, b
    return bins, z1, z2


def draws(R, sid, pools, bins, params):
    """Pool rows [rows, MDRAW] per arm; common standard normals across arms (field 2 has its own stream)."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; n = len(g)
    DR = {a: np.full((n, MDRAW), -1, np.int32) for a in ARMS}; mineig = [np.inf]
    for s in np.unique(g):
        m = np.flatnonzero(g == s); f = int(fl[m[0]]); assert (fl[m] == f).all()
        xi = np.random.default_rng([SEED, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW))
        xi2 = np.random.default_rng([SEED, int(s) % (2 ** 31), 2]).standard_normal((len(m), MDRAW))
        if len(m) > 1:
            d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1)

            def field(p, x):
                C = p["a"] * np.exp(-d / p["ell"]); np.fill_diagonal(C, 1.0)
                if len(m) <= 400:
                    mineig[0] = min(mineig[0], float(np.linalg.eigvalsh(C).min()))
                return np.linalg.cholesky(C + 1e-9 * np.eye(len(m))) @ x
            Zc, Z1, Z2 = field(params[f]["COP"], xi), field(params[f]["DYN_early"], xi), field(params[f]["DYN_late"], xi2)
        else:
            Zc, Z1, Z2 = xi, xi, xi2
        Ui, Uc, U1, U2 = ndtr(xi), ndtr(Zc), ndtr(Z1), ndtr(Z2)
        for k, i in enumerate(m):
            pool = pools[(f, sid[i])]; npl = len(pool)
            DR["IND"][i] = pool[np.minimum((Ui[k] * npl).astype(np.int64), npl - 1)]
            DR["COP"][i] = pool[np.minimum((Uc[k] * npl).astype(np.int64), npl - 1)]
            flat, off, size = bins[(f, sid[i])]
            b = np.minimum((U1[k] * len(size)).astype(np.int64), len(size) - 1)
            DR["DYN"][i] = flat[off[b] + np.minimum((U2[k] * size[b]).astype(np.int64), size[b] - 1)]
    for a in ARMS:
        assert (DR[a] >= 0).all() and (fl[DR[a]] != fl[:, None]).all()
    return DR, mineig[0]


def scenarios(origin, smoke):
    """Rows, pool draws per arm, fitted fields, min eigenvalue (also used by D1, joint_decision.py)."""
    R = rows(origin, smoke); slow, elig, sid, pools, zs = strata(R); bins, z1, z2 = dyn_strata(R, elig)
    params = {}; steps = 30 if smoke else STEPS["COP"]
    for f in np.unique(R["fold"]):
        pi, pj, dd = pairs(R, (R["fold"] != f) & elig)
        assert np.isfinite(zs[f][pi]).all() and np.isfinite(z1[f][pi]).all() and np.isfinite(z2[f][pj]).all()
        cop, _ = fit("COP", zs[f], pi, pj, dd, None, INIT, steps)
        early, _ = fit("COP", z1[f], pi, pj, dd, None, INIT, steps)
        late, _ = fit("COP", z2[f], pi, pj, dd, None, INIT, steps)
        params[f] = {"COP": cop, "DYN_early": early, "DYN_late": late, "pairs": int(len(pi))}
        if smoke:
            print(f"origin {origin} fold {f}: pairs {len(pi)} | fits finite"
                  f" {all(np.isfinite([p['a'], p['ell']]).all() for p in (cop, early, late))}", flush=True)
        else:
            print(f"origin {origin} fold {f}: pairs {len(pi)} | " + " | ".join(
                f"{k} a {params[f][k]['a']:.3f} ell {params[f][k]['ell']:.0f} km" for k in ("COP", "DYN_early", "DYN_late")), flush=True)
    DR, mineig = draws(R, sid, pools, bins, params)
    return R, DR, params, mineig, sid, pools


def profile(S, y, members, rng):
    """Same-region county pairs: observed correlation of PIT normal scores (PIT within the IND draws, which carry every arm's
    marginal) and each arm's implied correlation across scenarios (rank normal scores, random tie-breaking)."""
    I, J = [], []
    for mm in members:
        i, j = np.triu_indices(len(mm), 1); I.append(mm[i]); J.append(mm[j])
    I, J = np.concatenate(I), np.concatenate(J)
    lo, eq = (S["IND"] < y[:, None]).sum(1), (S["IND"] == y[:, None]).sum(1)
    zo = ndtri((lo + rng.random(len(y)) * (eq + 1)) / (MDRAW + 1))
    out = dict(pairs=int(len(I)), observed=float(np.corrcoef(zo[I], zo[J])[0, 1]))
    ref = ndtri((np.arange(MDRAW) + 0.5) / MDRAW); vz = float((ref ** 2).mean())
    for a, Sa in S.items():
        rk = np.argsort(np.lexsort((rng.random(Sa.shape), Sa), axis=1), axis=1); Z = ref[rk]
        out[a] = float(((Z[I] * Z[J]).mean(1) / vz).mean())
    return out


def one_lag(R, DR, L, rng_seed):
    j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = np.flatnonzero(np.isfinite(obs)); y = obs[v]; st0 = R["stock"][v]
    members, r_storm, pseudo, storms = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    res, rc, SS = {}, {}, {}
    mem = np.zeros(len(v), bool)
    for mm in members:
        mem[mm] = True
    for a in ARMS:
        S = np.clip(R["pred"][v, j][:, None] + (R["Y"] - R["pred"])[DR[a][v], j], 0, 1.5) * R["stock"][v][:, None]; SS[a] = S
        c90, c50 = cover(S, y)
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
    for x, y_ in (("DYN", "IND"), ("DYN", "COP"), ("COP", "IND")):
        gains[f"{x}_vs_{y_}"] = dict(rcrps=boot_gain(rc[x]["rcrps"], rc[y_]["rcrps"], np.random.default_rng(rng_seed + 2)),
                                     acrps=boot_gain(rc[x]["acrps"], rc[y_]["acrps"], np.random.default_rng(rng_seed + 2)))
    return dict(L=L, regions=len(members), pseudo_regions=int(has_p.sum()), storm_totals=len(storms), arms=res, gains=gains,
                pair_correlation=profile(SS, y, members, np.random.default_rng(rng_seed + 3)))


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J2r)", "k_bins": K_BINS}
    for origin in (0, 12):
        R, DR, params, mineig, sid, pools = scenarios(origin, smoke)
        print(f"origin {origin}: rows {len(R['g'])} | min eigenvalue (storms <= 400 rows) {mineig:.2e}", flush=True)
        if smoke:
            j = R["lags"].index(MAIN_L); v = np.isfinite(R["Y"][:, j]); dev = {}
            for a in ARMS:                                            # pool position of each draw: uniform if marginals hold
                u = np.full(DR[a].shape, np.nan)
                for (f, s), pool in pools.items():
                    rr = np.flatnonzero((R["fold"] == f) & (sid == s))
                    if len(rr):
                        inv = np.full(len(R["g"]), -1); inv[pool] = np.arange(len(pool)); u[rr] = inv[DR[a][rr]] / len(pool)
                assert np.isfinite(u).all() and (u >= 0).all()
                dev[a] = float(np.abs(np.histogram(u, bins=10, range=(0, 1))[0] / u.size - 0.1).max())
                S = np.clip(R["pred"][v, j][:, None] + (R["Y"] - R["pred"])[DR[a][v], j], 0, 1.5)
                print(f"  smoke {a}: finite {bool(np.isfinite(S).all())} | draws differ from IND {float((DR[a] != DR['IND']).mean()):.2f}"
                      f" | max decile deviation of pool position from uniform {dev[a]:.4f}", flush=True)
            r = one_lag(R, DR, MAIN_L, SEED)
            print("  smoke one_lag keys ok:", sorted(r["pair_correlation"]) == sorted(["pairs", "observed", *ARMS]), flush=True)
            continue
        out[f"origin_{origin}"] = dict(fits={str(f): params[f] for f in params},
                                       lags={f"L{L}": one_lag(R, DR, L, SEED + 100 * origin + L) for L in EVAL})
        m = out[f"origin_{origin}"]["lags"][f"L{MAIN_L}"]
        print(f"  L={MAIN_L}: gains {json.dumps({k: v['rcrps'] for k, v in m['gains'].items()})}", flush=True)
        print("  gap vs pseudo:", {a: m["arms"][a]["gap90_vs_pseudo"] for a in ARMS}, flush=True)
        for L in EVAL:
            print(f"  pair correlation L{L}:", out[f"origin_{origin}"]["lags"][f"L{L}"]["pair_correlation"], flush=True)
    if smoke:
        return
    m = {o: out[f"origin_{o}"]["lags"][f"L{MAIN_L}"] for o in (0, 12)}
    a_ = all(m[o]["gains"]["DYN_vs_IND"]["rcrps"][1] > 0 and m[o]["arms"]["DYN"]["gap90_vs_pseudo"][0] < GAP_MAX for o in (0, 12))
    b_ = all(m[o]["gains"]["DYN_vs_COP"]["rcrps"][1] > 0 for o in (0, 12))
    out["decision"] = {"J2ra_dynamic_layer": bool(a_), "J2rb_dynamic_beats_static": bool(b_),
                       "next": "run D1 with DYN" if a_ else "report to PI; move to the structural generator"}
    OUTR.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTR, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
