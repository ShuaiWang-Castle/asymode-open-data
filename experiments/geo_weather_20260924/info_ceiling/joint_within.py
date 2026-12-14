"""J8 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): which half of the time kernel should be free? Decomposes J7 on J4's split
(marginals, pools and parameters from 2018-2022; readings on 2023-2025, which J4-J7 and D1' have already read: a development
diagnostic, not a confirmation).
  STRW  Cov(T_iL, T_jL') = s_s K_ij G_LL'(theta) + delta_ij B_LL' + delta_ij delta_LL',  K_ij = exp(-d_ij / ell),  B free 4 x 4 PSD
        (13 parameters): Proposition 16's between-county part, a free within-county part. Nested in FLEX (free A) and nesting STR
        (B = s_c G). Same composite likelihood, started at STR's fit.
Arms, all over the same county marginals (IND pool draws reordered lag by lag):
  IND    independent pool draws (whole residual trajectories; J4)
  INDT   independent across counties, STR's per-county lag law (J7)
  INDW   independent across counties, STRW's per-county lag law
  STR    structural template (J4; reproduction check)
  STR2   STR's parameters in FLEX's generator          } same random numbers
  STRW   derived between-county part, free within-county part  }
  FLEX   free between- and within-county parts (J7; reproduction check)  }
Metrics as J7: regional rCRPS by lag and of the 48 h workload, 90% coverage gap against pseudo-regions. Two scenario seeds.
  python joint_within.py smoke   smoke-mode predictions, few steps: shapes and checks only, no readings
  python joint_within.py         -> results/v1/info_ceiling/joint_within.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.special import ndtr

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_holdout import TEST, rows_h, strata_h  # noqa: E402
from joint_struct import PAIR_CAP, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

ARMS = ("IND", "INDT", "INDW", "STR", "STR2", "STRW", "FLEX")
SEEDS = (0, 1)
OUTJ8 = RES / "joint_within.json"
COMP = (("STRW", "FLEX"), ("STRW", "STR2"), ("STRW", "IND"), ("STRW", "INDW"), ("INDW", "IND"), ("INDT", "IND"),
        ("STR", "IND"), ("FLEX", "STR2"), ("FLEX", "IND"))
# J7's scorer reads its module's ARMS and COMP at call time; J8 scores its own arms and comparisons with the same code.
jf.ARMS, jf.COMP = ARMS, COMP


class TL:
    import torch
    diagonal, sqrt, exp, log1p = staticmethod(torch.diagonal), staticmethod(torch.sqrt), staticmethod(torch.exp), staticmethod(torch.log1p)

    @staticmethod
    def clip(x, a, b):
        return x.clamp(a, b)


def fit_strw(z, pi, pj, dd, steps, init):
    """s_s, theta, ell (log scale) and B (Cholesky with log-diagonal), started at STR's fit; FLEX's optimizer settings."""
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(2)
    nl = len(EVAL); w = np.flatnonzero(np.isfinite(z).all(1))
    zw, zi, zj, d = (torch.tensor(v, dtype=torch.float64) for v in (z[w], z[pi], z[pj], dd))
    til = np.tril_indices(nl); dg = til[0] == til[1]
    v = np.linalg.cholesky(init["sc"] * gmat_np(init["theta"]) + 1e-10 * np.eye(nl))[til].copy(); v[dg] = np.log(v[dg])
    pb = torch.tensor(v, requires_grad=True)
    pk = {k: torch.tensor(np.log(init[k]), dtype=torch.float64, requires_grad=True) for k in ("ss", "theta", "ell")}
    t0, t1, dgt = torch.tensor(til[0]), torch.tensor(til[1]), torch.tensor(dg)
    Lg = torch.tensor(EVAL, dtype=torch.float64); lo, hi = torch.minimum(Lg[:, None], Lg[None, :]), torch.maximum(Lg[:, None], Lg[None, :])

    def mats():
        th = torch.exp(pk["theta"])
        G = 2 * th * lo - 2 * th ** 2 * (1 - torch.exp(-lo / th)) + th ** 2 * (1 - torch.exp(-lo / th)) * (1 - torch.exp(-(hi - lo) / th))
        LB = torch.zeros(nl, nl, dtype=torch.float64).index_put((t0, t1), torch.where(dgt, torch.exp(pb), pb))
        return torch.exp(pk["ss"]) * G / G[-1, -1], LB @ LB.T
    opt = torch.optim.Adam([pb, *pk.values()], lr=jf.F_LR); hist = []
    for t in range(steps):
        A, Bm = mats(); nll = jf.nll_terms(A, Bm, torch.exp(pk["ell"]), zw, zi, zj, d, TL)
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    with torch.no_grad():
        A, Bm = mats()
    return dict(A=A.numpy().tolist(), B=Bm.numpy().tolist(), ell=float(torch.exp(pk["ell"]).detach()),
                ss=float(torch.exp(pk["ss"]).detach()), theta=float(torch.exp(pk["theta"]).detach()), nll=hist)


def generate(R, st, pools, params, seed):
    """As J7's generator (same random numbers for IND, INDT, STR, STR2, FLEX), plus INDW and STRW."""
    g, fl, xyz = R["g"], R["fold"], R["xyz"]; jev = [R["lags"].index(L) for L in EVAL]; rj = (R["Y"] - R["pred"])[:, jev]
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te)); nl = len(jev)
    E = {a: np.empty((len(te), MDRAW, nl), np.float32) for a in ARMS}; base = SEED + seed
    pt_, pf, pw = params["STR"], params["FLEX"], params["STRW"]
    LgS = np.linalg.cholesky(gmat_np(pt_["theta"]) + 1e-12 * np.eye(nl)); A2, B2 = jf.str_mats(pt_)
    mats = {"STR2": (A2, B2, pt_["ell"]), "STRW": (np.array(pw["A"]), np.array(pw["B"]), pw["ell"]),
            "FLEX": (np.array(pf["A"]), np.array(pf["B"]), pf["ell"])}
    chol = {a: (np.linalg.cholesky(M[0] + 1e-10 * np.eye(nl)), np.linalg.cholesky(M[1] + 1e-10 * np.eye(nl)), M[2]) for a, M in mats.items()}
    LW = np.linalg.cholesky(mats["STRW"][0] + mats["STRW"][1] + 1e-10 * np.eye(nl))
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
        Lsp = np.linalg.cholesky(pt_["ss"] * np.exp(-d / pt_["ell"]) + (pt_["sc"] + 1e-9) * eye)
        S["STR"] = np.einsum("ij,jmk,lk->iml", Lsp, Xi, LgS)
        S["INDT"] = np.sqrt(pt_["ss"] + pt_["sc"]) * np.einsum("imk,lk->iml", X2, LgS)
        S["INDW"] = np.einsum("imk,lk->iml", X2, LW)
        for a, (LA, LB, ell) in chol.items():
            Kc = np.linalg.cholesky(np.exp(-d / ell) + 1e-9 * eye)
            S[a] = np.einsum("ij,jmk,lk->iml", Kc, X1, LA) + np.einsum("imk,lk->iml", X2, LB)
        for a, Sa in S.items():
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(Sa + Nu, axis=1), axis=1), axis=1)
    return E, te, pos


def kernel_summary(params):
    out = {}
    for a, (A, Bm, ell) in (("STR", (*jf.str_mats(params["STR"]), params["STR"]["ell"])),
                            ("STRW", (np.array(params["STRW"]["A"]), np.array(params["STRW"]["B"]), params["STRW"]["ell"])),
                            ("FLEX", (np.array(params["FLEX"]["A"]), np.array(params["FLEX"]["B"]), params["FLEX"]["ell"]))):
        V = np.diag(A + Bm) + 1.0; sq = np.sqrt(np.outer(V, V))
        out[a] = dict(same_county=((A + Bm) / sq).round(3).tolist(), pair_at_60km=(np.diag(A) / V * np.exp(-60.0 / ell)).round(3).tolist(),
                      shared_diag=np.diag(A).round(3).tolist(), county_diag=np.diag(Bm).round(3).tolist(), ell=round(float(ell), 1))
    return out


def main(smoke=False):
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J8)", "train_years": "2018-2022", "test_years": "2023-2025",
           "status": "development diagnostic (test years read before)"}
    for origin in (0, 12):
        R = rows_h(origin, smoke); elig, st, pools, zs, zl = strata_h(R); tr = (R["fold"] < TEST) & elig
        pi, pj, dd = pairs(R, tr)
        if len(pi) > PAIR_CAP:
            kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
        tsteps, fsteps = (30, 40) if smoke else (T_STEPS, jf.F_STEPS)
        params = {"STR": fit_template("STR", zl, pi, pj, dd, tsteps)}
        params["FLEX"] = jf.fit_flex(zl, pi, pj, dd, fsteps, params["STR"])
        params["STRW"] = fit_strw(zl, pi, pj, dd, fsteps, params["STR"])
        nll = {"STR": jf.train_nll(*jf.str_mats(params["STR"]), params["STR"]["ell"], zl, pi, pj, dd)}
        for a in ("STRW", "FLEX"):
            nll[a] = jf.train_nll(params[a]["A"], params[a]["B"], params[a]["ell"], zl, pi, pj, dd)
        if smoke:
            print(f"origin {origin}: STRW finite {np.isfinite(np.array(params['STRW']['A'])).all() and np.isfinite(np.array(params['STRW']['B'])).all()}"
                  f" | STRW training nll <= STR's {nll['STRW'] <= nll['STR'] + 1e-9}", flush=True)
        else:
            print(f"origin {origin}: training nll " + json.dumps({k_: round(v, 6) for k_, v in nll.items()}) + " | STRW "
                  + json.dumps({k_: round(params['STRW'][k_], 4) for k_ in ('ss', 'theta', 'ell')}) + " | kernels " + json.dumps(kernel_summary(params)), flush=True)
        res_o = dict(fits=params, training_nll=nll, kernels=kernel_summary(params), seeds={})
        for sd in SEEDS:
            E, te, pos = generate(R, st, pools, params, sd)
            if smoke:
                ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ARMS[1:])
                r, w = jf.one_lag(R, E, pos, te, 48, SEED, extra=True), jf.one_work(R, E, pos, te, SEED + 7)
                print(f"  smoke seed {sd}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | template arms keep IND's draws {ok}"
                      f" | STRW differs from FLEX {float((E['STRW'] != E['FLEX']).mean()):.2f} | gains keys {sorted(r['gains']) == sorted(w['gains'])}"
                      f" {len(r['gains'])}", flush=True)
                break
            lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=(sd == 0)) for L in EVAL}
            work = jf.one_work(R, E, pos, te, SEED + 100 * origin + 7)
            res_o["seeds"][str(sd)] = dict(lags=lags, workload=work)
            pick = ("STRW_vs_FLEX", "STRW_vs_STR2", "STRW_vs_IND")
            print(f"  seed {sd}: L48 " + json.dumps({k_: [round(100 * x, 2) for x in lags["L48"]["gains"][k_]] for k_ in pick})
                  + " | workload " + json.dumps({k_: [round(100 * x, 2) for x in work["gains"][k_]] for k_ in pick}), flush=True)
            del E
        if not smoke:
            out[f"origin_{origin}"] = res_o
        del R
    if smoke:
        return

    def S_(o, sd, met):
        s_ = out[f"origin_{o}"]["seeds"][str(sd)]
        return s_["workload"] if met == "workload" else s_["lags"][met]
    G_ = lambda o, sd, met, k: S_(o, sd, met)["gains"][k]  # noqa: E731
    a1 = all(G_(0, sd, "L48", "STRW_vs_FLEX")[1] > 0 for sd in SEEDS)
    a2 = not any(G_(o, sd, met, "STRW_vs_FLEX")[2] < 0 for o in (0, 12) for sd in SEEDS for met in ("L24", "L48", "workload"))
    b_ = all(G_(0, sd, "workload", "STRW_vs_STR2")[1] > 0 and G_(0, sd, "workload", "STRW_vs_FLEX")[2] > 0 for sd in SEEDS)
    c_ = all(G_(o, sd, "workload", "STRW_vs_IND")[1] > 0 for o in (0, 12) for sd in SEEDS)
    out["decision"] = {"J8a_derived_between_county_beats_free_at_peak_48h": bool(a1), "J8a_never_worse_than_free": bool(a2),
                       "J8a_pass": bool(a1 and a2), "J8b_within_county_part_explains_J7_workload_gain": bool(b_),
                       "J8c_joint_layer_improves_workload_vs_whole_trajectories": bool(c_)}
    OUTJ8.write_text(json.dumps(out, indent=1))
    print("decision", out["decision"], "->", OUTJ8, flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
