"""J7 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): is the derived time kernel enough? A free time kernel against the structural
template, and the joint layer on the regional workload (customer-hours over 48 h, the quantity D1 plans for), on J4's split
(marginals, pools and parameters from 2018-2022; readings on 2023-2025).
  FLEX  Cov(T_iL, T_jL') = K_ij A_LL' + delta_ij B_LL' + delta_ij delta_LL',  K_ij = exp(-d_ij / ell),  A, B free 4 x 4 PSD
        (21 parameters; nests STR with A = s_s G, B = s_c G, and SEP with G = 1). Same composite likelihood as STR, started at
        STR's fit.
Arms, all over the same county marginals (IND pool draws reordered lag by lag):
  IND    independent pool draws (J4)
  INDT   independent across counties, STR's per-county lag structure (D1''s IND)
  SEP    static template (J4)
  STR    structural template (J4; reproduction check)
  STR2   STR's fitted parameters in FLEX's generator (same random numbers as FLEX)
  FLEX   free time kernel
Metrics: regional rCRPS by lag (J4), and regional rCRPS of the workload (trapezoid on 0, 6, 12, 24, 48 h, as D1; relative to
48 h x customers), each with the 90% coverage gap against pseudo-regions. Two scenario seeds.
  python joint_flex.py smoke   smoke-mode predictions, few steps: shapes and checks only, no readings
  python joint_flex.py         -> results/v1/info_ceiling/joint_flex.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from joint_decision import TPTS, WTS  # noqa: E402
from joint_dyn import profile  # noqa: E402
from joint_field import boot_gain, boot_ratio, pairs, regions  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED, cover, crps  # noqa: E402
from joint_holdout import TEST, rows_h, strata_h  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "INDT", "SEP", "STR", "STR2", "FLEX")
SEEDS = (0, 1)
F_STEPS, F_LR = 600, 0.01
OUTJ7 = RES / "joint_flex.json"
COMP = (("FLEX", "STR2"), ("STR2", "STR"), ("STR", "INDT"), ("STR", "IND"), ("INDT", "IND"), ("STR", "SEP"), ("FLEX", "IND"))


def nll_terms(A, Bm, ell, zw, zi, zj, d, lib):
    """Pairwise Gaussian composite likelihood (same terms as joint_struct.fit_template) for K x A + I x B + I."""
    nl = A.shape[0]; iu = np.triu_indices(nl, 1)
    if lib is not np:
        import torch
        iu = tuple(torch.as_tensor(x) for x in iu)
    V = lib.diagonal(A + Bm) + 1.0; sq = lib.sqrt(V[:, None] * V[None, :])
    rw = ((A + Bm) / sq)[iu[0], iu[1]][None, :]
    rx = (A / sq)[None, :, :] * lib.exp(-d / ell)[:, None, None]

    def nll2(r, a, c):
        r = lib.clip(r, -0.999, 0.999)
        return 0.5 * lib.log1p(-r ** 2) + (a ** 2 - 2 * r * a * c + c ** 2) / (2 * (1 - r ** 2))
    tw = nll2(rw, zw[:, iu[0]], zw[:, iu[1]]); tx = nll2(rx, zi[:, :, None], zj[:, None, :])
    return (tw.sum() + tx.sum()) / (tw.numel() + tx.numel()) if lib is not np else float((tw.sum() + tx.sum()) / (tw.size + tx.size))


def str_mats(p):
    G = gmat_np(p["theta"]); return p["ss"] * G, p["sc"] * G


def fit_flex(z, pi, pj, dd, steps, init):
    """Free A, B (Cholesky with log-diagonal) and ell, started at STR's fitted values."""
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(2)
    nl = len(EVAL); w = np.flatnonzero(np.isfinite(z).all(1))
    zw, zi, zj, d = (torch.tensor(v, dtype=torch.float64) for v in (z[w], z[pi], z[pj], dd))
    A0, B0 = str_mats(init); til = np.tril_indices(nl); dg = til[0] == til[1]

    def pack(M):
        v = np.linalg.cholesky(M + 1e-10 * np.eye(nl))[til].copy(); v[dg] = np.log(v[dg]); return v
    pa = torch.tensor(pack(A0), requires_grad=True); pb = torch.tensor(pack(B0), requires_grad=True)
    pe = torch.tensor(np.log(init["ell"]), dtype=torch.float64, requires_grad=True)
    t0, t1, dgt = torch.tensor(til[0]), torch.tensor(til[1]), torch.tensor(dg)

    class TL:
        diagonal, sqrt, exp, log1p = staticmethod(torch.diagonal), staticmethod(torch.sqrt), staticmethod(torch.exp), staticmethod(torch.log1p)

        @staticmethod
        def clip(x, a, b):
            return x.clamp(a, b)

    def mats():
        LA = torch.zeros(nl, nl, dtype=torch.float64).index_put((t0, t1), torch.where(dgt, torch.exp(pa), pa))
        LB = torch.zeros(nl, nl, dtype=torch.float64).index_put((t0, t1), torch.where(dgt, torch.exp(pb), pb))
        return LA @ LA.T, LB @ LB.T
    opt = torch.optim.Adam([pa, pb, pe], lr=F_LR); hist = []
    for t in range(steps):
        A, Bm = mats(); nll = nll_terms(A, Bm, torch.exp(pe), zw, zi, zj, d, TL)
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    with torch.no_grad():
        A, Bm = mats()
    return dict(A=A.numpy().tolist(), B=Bm.numpy().tolist(), ell=float(torch.exp(pe).detach()), nll=hist)


def train_nll(A, Bm, ell, z, pi, pj, dd):
    w = np.flatnonzero(np.isfinite(z).all(1))
    return nll_terms(np.asarray(A), np.asarray(Bm), ell, z[w], z[pi], z[pj], dd, np)


def generate(R, st, pools, params, seed):
    """Residual draws [test rows, MDRAW, lags] per arm for the test storms (IND pool draws; template arms reorder them)."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te)); nl = len(jev)
    E = {a: np.empty((len(te), MDRAW, nl), np.float32) for a in ARMS}; base = SEED + seed
    ps_, pt_, pf = params["SEP"], params["STR"], params["FLEX"]
    LgS = np.linalg.cholesky(gmat_np(pt_["theta"]) + 1e-12 * np.eye(nl))
    A2, B2 = str_mats(pt_); mats = {"STR2": (A2, B2, pt_["ell"]), "FLEX": (np.array(pf["A"]), np.array(pf["B"]), pf["ell"])}
    chol = {a: (np.linalg.cholesky(M[0] + 1e-10 * np.eye(nl)), np.linalg.cholesky(M[1] + 1e-10 * np.eye(nl)), M[2]) for a, M in mats.items()}
    for s in np.unique(g[te]):
        m = np.flatnonzero(g == s); assert (fl[m] == TEST).all(); p_ = pos[m]
        xi = np.random.default_rng([base, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)); Uu = ndtr(xi)
        dr = np.empty((len(m), MDRAW), np.int64)
        for k, i in enumerate(m):
            pool = pools[st[i]]; dr[k] = pool[np.minimum((Uu[k] * len(pool)).astype(np.int64), len(pool) - 1)]
        assert (fl[dr] < TEST).all()
        E["IND"][p_] = rj[dr]; srt = np.sort(rj[dr], axis=1)
        rs = np.random.default_rng([base, int(s) % (2 ** 31), 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
        X1, X2 = (np.random.default_rng([base, int(s) % (2 ** 31), k_]).standard_normal((len(m), MDRAW, nl)) for k_ in (9, 11))
        d = np.linalg.norm(xyz[m][:, None, :] - xyz[m][None, :, :], axis=-1); eye = np.eye(len(m)); S = {}
        Lsp = np.linalg.cholesky(ps_["ss"] * np.exp(-d / ps_["ell"]) + (ps_["sc"] + 1e-9) * eye)
        S["SEP"] = np.repeat((Lsp @ Xi[:, :, 0])[:, :, None], nl, axis=2)
        Lsp = np.linalg.cholesky(pt_["ss"] * np.exp(-d / pt_["ell"]) + (pt_["sc"] + 1e-9) * eye)
        S["STR"] = np.einsum("ij,jmk,lk->iml", Lsp, Xi, LgS)
        S["INDT"] = np.sqrt(pt_["ss"] + pt_["sc"]) * np.einsum("imk,lk->iml", X2, LgS)
        for a, (LA, LB, ell) in chol.items():
            Kc = np.linalg.cholesky(np.exp(-d / ell) + 1e-9 * eye)
            S[a] = np.einsum("ij,jmk,lk->iml", Kc, X1, LA) + np.einsum("imk,lk->iml", X2, LB)
        for a, Sa in S.items():
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(Sa + Nu, axis=1), axis=1), axis=1)
    return E, te, pos


def score(R, v, y, Sfun, st0, rng_seed, extra):
    """Regional rCRPS, 90% coverage gap vs pseudo-regions and the gains in COMP, for row set v with observed y and scenarios Sfun(arm)."""
    members, r_storm, pseudo, _ = regions(R, v, np.random.default_rng(rng_seed))
    has_p = np.array([p is not None for p in pseudo]); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
    ps = lambda vals, mask=None: np.bincount(bi[mask] if mask is not None else bi, vals, minlength=len(bs))  # noqa: E731
    TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
    PSm = [p for p in pseudo if p is not None]; PY = np.array([y[p].sum() for p in PSm])
    res, rc, SS = {}, {}, {}
    for a in ARMS:
        S = Sfun(a); SS[a] = S
        TS = np.array([S[mm].sum(0) for mm in members]); r90, _ = cover(TS, TY); rcr = crps(TS, TY) / np.maximum(T0, 1.0)
        p90, _ = cover(np.array([S[p].sum(0) for p in PSm]), PY); rc[a] = ps(rcr)
        res[a] = dict(coverage90_region=float(r90.mean()), rcrps_region=float(rcr.mean()),
                      gap90_vs_pseudo=boot_ratio(ps(p90.astype(float), has_p), ps(np.ones(has_p.sum()), has_p),
                                                 ps(r90[has_p].astype(float), has_p), ps(np.ones(has_p.sum()), has_p), np.random.default_rng(rng_seed + 1)))
    out = dict(regions=len(members), storms=len(bs), arms=res,
               gains={f"{x}_vs_{y_}": boot_gain(rc[x], rc[y_], np.random.default_rng(rng_seed + 2)) for x, y_ in COMP})
    if extra:
        out["pair_correlation"] = profile(SS, y, members, np.random.default_rng(rng_seed + 3))
    return out


def one_lag(R, E, pos, te, L, rng_seed, extra=False):
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]
    v = te[np.isfinite(obs[te])]; pv = pos[v]; stv = R["stock"][v]
    Sf = lambda a: np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]  # noqa: E731
    return dict(L=L, **score(R, v, obs[v], Sf, stv, rng_seed, extra))


def one_work(R, E, pos, te, rng_seed):
    """Regional workload: customer-hours over 48 h (trapezoid on 0, 6, 12, 24, 48 h), rows with all four lags observed."""
    assert tuple(TPTS) == tuple(EVAL)
    J = [R["lags"].index(L) for L in TPTS]; stock = R["stock"]; obs = R["Y"][:, J] * stock[:, None]
    v = te[np.isfinite(obs[te]).all(1)]; pv = pos[v]; stv = stock[v]
    y = WTS[0] * stv + (obs[v] * np.array(WTS[1:])).sum(1)

    def Sf(a):
        acc = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
        for k, (w, j) in enumerate(zip(WTS[1:], J)):
            acc = acc + w * np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
        return acc
    return score(R, v, y, Sf, 48.0 * stv, rng_seed, False)


def kernel_summary(p_str, p_flex):
    """Implied same-county lag correlations and the 60 km pair correlation by lag, STR vs FLEX."""
    out = {}
    for a, (A, Bm, ell) in (("STR", (*str_mats(p_str), p_str["ell"])), ("FLEX", (np.array(p_flex["A"]), np.array(p_flex["B"]), p_flex["ell"]))):
        V = np.diag(A + Bm) + 1.0; sq = np.sqrt(np.outer(V, V))
        out[a] = dict(same_county=((A + Bm) / sq).round(3).tolist(), pair_at_60km=(np.diag(A) / V * np.exp(-60.0 / ell)).round(3).tolist(),
                      shared_diag=np.diag(A).round(3).tolist(), county_diag=np.diag(Bm).round(3).tolist(), ell=round(float(ell), 1))
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J7)", "train_years": "2018-2022", "test_years": "2023-2025"}
    for origin in (0, 12):
        R = rows_h(origin, smoke); elig, st, pools, zs, zl = strata_h(R); tr = (R["fold"] < TEST) & elig
        pi, pj, dd = pairs(R, tr)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        tsteps, fsteps = (30, 40) if smoke else (T_STEPS, F_STEPS)
        params = {"SEP": fit_template("SEP", zl, pi, pj, dd, tsteps), "STR": fit_template("STR", zl, pi, pj, dd, tsteps)}
        params["FLEX"] = fit_flex(zl, pi, pj, dd, fsteps, params["STR"])
        nl_str = train_nll(*str_mats(params["STR"]), params["STR"]["ell"], zl, pi, pj, dd)
        nl_flex = train_nll(params["FLEX"]["A"], params["FLEX"]["B"], params["FLEX"]["ell"], zl, pi, pj, dd)
        if smoke:
            print(f"origin {origin}: FLEX finite {np.isfinite(np.array(params['FLEX']['A'])).all() and np.isfinite(np.array(params['FLEX']['B'])).all()}"
                  f" | FLEX training nll <= STR's {nl_flex <= nl_str + 1e-9}", flush=True)
        else:
            print(f"origin {origin}: STR " + json.dumps({k_: round(v, 4) for k_, v in params["STR"].items() if k_ != "nll"})
                  + f" | training nll STR {nl_str:.6f} FLEX {nl_flex:.6f} | kernels " + json.dumps(kernel_summary(params["STR"], params["FLEX"])), flush=True)
        res_o = dict(fits=params, training_nll={"STR": nl_str, "FLEX": nl_flex}, kernels=kernel_summary(params["STR"], params["FLEX"]), seeds={})
        for sd in SEEDS:
            E, te, pos = generate(R, st, pools, params, sd)
            if smoke:
                ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ARMS[1:])
                r, w = one_lag(R, E, pos, te, 48, SEED, extra=True), one_work(R, E, pos, te, SEED + 7)
                print(f"  smoke seed {sd}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | template arms keep IND's draws {ok}"
                      f" | FLEX differs from STR2 {float((E['FLEX'] != E['STR2']).mean()):.2f} | keys {sorted(r)} {sorted(w)}", flush=True)
                break
            lags = {f"L{L}": one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=(sd == 0)) for L in EVAL}
            work = one_work(R, E, pos, te, SEED + 100 * origin + 7)
            res_o["seeds"][str(sd)] = dict(lags=lags, workload=work)
            pick = ("FLEX_vs_STR2", "STR_vs_INDT")
            print(f"  seed {sd}: L48 " + json.dumps({k_: [round(100 * x, 2) for x in lags["L48"]["gains"][k_]] for k_ in pick})
                  + " | workload " + json.dumps({k_: [round(100 * x, 2) for x in work["gains"][k_]] for k_ in pick}), flush=True)
            del E
        if not smoke:
            out[f"origin_{origin}"] = res_o
        del R
    if smoke:
        return
    S_ = lambda o, sd, met: out[f"origin_{o}"]["seeds"][str(sd)]["lags"]["L48"] if met == "L48" else out[f"origin_{o}"]["seeds"][str(sd)]["workload"]  # noqa: E731
    flex_beats = {f"origin_{o}_{met}": bool(all(S_(o, sd, met)["gains"]["FLEX_vs_STR2"][1] > 0 for sd in SEEDS)) for o in (0, 12) for met in ("L48", "workload")}
    flex_loses = {f"origin_{o}_{met}": bool(all(S_(o, sd, met)["gains"]["FLEX_vs_STR2"][2] < 0 for sd in SEEDS)) for o in (0, 12) for met in ("L48", "workload")}
    j7b = all(S_(o, sd, "workload")["gains"]["STR_vs_INDT"][1] > 0 for o in (0, 12) for sd in SEEDS)
    out["decision"] = {"J7a_free_kernel_beats_derived": flex_beats, "J7a_free_kernel_worse": flex_loses,
                       "J7a_derived_kernel_sufficient": bool(not any(flex_beats.values())), "J7b_joint_layer_improves_regional_workload": bool(j7b)}
    OUTJ7.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ7, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
