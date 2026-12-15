"""Exploratory, training period only (J4 split: storms 2018-22; fold 4 plays the test; NSC and both aggregate parameters are estimated on
folds 0-3 only). TX8: a storm-wide floor phi in NSC's distance kernel and a storm-level scale mixture of its shared block improve storm
totals, but the pairwise composite likelihood (pairs <= 300 km) hardly identifies phi (fitted 0.029). Here both are estimated from
aggregate moments of the training regions (storm x 2-degree cell, >= 5 counties), with NSC's other parameters frozen:
  phi: the mean over same-storm pairs of regions in different cells of u_r u_r' / sqrt(v_r v_r') equals the mean implied correlation
       of the two sums (u = regional sum of the normal scores, workload-weighted over the four leads; v its implied variance)
  nu:  the excess kurtosis of the standardized regional sums equals 3 Var(omega) mean(s_r^2), s_r = shared share of Var(u_r), for
       omega ~ InvGamma(nu / 2, nu / 2 - 1) (mean 1; Var = 1 / (nu / 2 - 2))
Arms on fold 4: IND, NSC, NSCG (phi by moments), NSCGSM (phi and nu by moments); factor-form draws sharing all normal draws.
Regional and storm-total (storms with >= 2 regions) CRPS and coverage at 48 h and on the workload, both scenario seeds; peak and +12 h."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
import joint_flex as jf
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from joint_decision import WTS
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs, regions
from joint_gap import MDRAW, SEED
from joint_struct import PAIR_CAP
sys.path.insert(0, str(Path(__file__).resolve().parent))
import agg_lib as al  # noqa: E402
torch.set_num_threads(2)
LWT = np.array(WTS[1:], float)


def pieces(model, X, R, m):
    """Correlation pieces of the rows m: R_E (shared block with the exponential kernel), R_1 (shared block, kernel 1), R_own (own + nugget)."""
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); E = np.exp(-dist / float(torch.exp(model.lell)))
    n, K = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(4 * n, K), w.reshape(4 * n, K); one = np.ones((4, 4))
    S0 = Ab @ Ab.T; own = (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1)); d = 1.0 / np.sqrt(np.diag(S0) + np.diag(own))
    D = np.outer(d, d)
    return S0 * np.kron(E, one) * D, S0 * D, own * D


def estimate(model, X, R, rw, zl):
    members, r_storm, _, _ = regions(R, rw, np.random.default_rng(0)); grid = np.linspace(0.0, 0.5, 101)
    num, den = {k_: np.zeros_like(grid) for k_ in ("w", "48")}, {k_: np.zeros_like(grid) for k_ in ("w", "48")}; kz, s2 = [], []; npairs = 0
    for s in np.unique(r_storm):
        ks = np.flatnonzero(r_storm == s)
        for x in range(len(ks)):
            m1 = rw[members[ks[x]]]
            for y in range(x + 1, len(ks)):
                m2 = rw[members[ks[y]]]; m = np.r_[m1, m2]; n1 = len(m1); RE, R1, RO = pieces(model, X, R, m); z = zl[m].reshape(-1); npairs += 1
                q = lambda A, a_, b_: float(a_ @ A @ b_)  # noqa: E731
                for k_, e in (("w", np.tile(LWT, len(m))), ("48", np.tile(np.array([0.0, 0.0, 0.0, 1.0]), len(m)))):
                    e1, e2 = e.copy(), e.copy(); e1[4 * n1:] = 0; e2[:4 * n1] = 0
                    v1 = (1 - grid) * q(RE, e1, e1) + grid * q(R1, e1, e1) + q(RO, e1, e1); v2 = (1 - grid) * q(RE, e2, e2) + grid * q(R1, e2, e2) + q(RO, e2, e2)
                    c = (1 - grid) * q(RE, e1, e2) + grid * q(R1, e1, e2); num[k_] += (e1 @ z) * (e2 @ z) / np.sqrt(v1 * v2); den[k_] += c / np.sqrt(v1 * v2)
    ph = {k_: (float(grid[np.argmin(np.abs(num[k_] - den[k_]))]) if (num[k_] - den[k_])[0] > 0 else 0.0) for k_ in ("w", "48")}; phi = ph["w"]
    for mm in members:
        m = rw[mm]; RE, R1, RO = pieces(model, X, R, m); e = np.tile(LWT, len(m)); sh = (1 - phi) * (e @ RE @ e) + phi * (e @ R1 @ e); v = sh + e @ RO @ e
        kz.append(float(e @ zl[m].reshape(-1)) / np.sqrt(v)); s2.append((sh / v) ** 2)
    kz = np.array(kz); exk = float(np.mean(kz ** 4) / np.mean(kz ** 2) ** 2 - 3.0); var_om = max(exk, 1e-6) / (3 * float(np.mean(s2)))
    nu = float(2 * (2 + 1 / var_om))
    return ph, nu, dict(region_pairs=npairs, excess_kurtosis=exk, mean_s2=float(np.mean(s2)), regions=len(members),
                        obs_minus_implied_at_0={k_: float((num[k_] - den[k_])[0] / max(npairs, 1)) for k_ in ("w", "48")})


for o in (0, 12):
    R, b = rows_b("J4", o, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
    elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, _ = jn.stored("J4", o); cf = json.loads((jn.PARTS / f"J13_J4_o{o}.json").read_text())["selection"]["NSC"]["configs"]
    i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
    nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd.astype(np.float32), cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
    ph, nu, info = estimate(nsc, X, R, rw, zl); phi = ph["w"]
    nscg = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); nscg.load_state_dict(nsc.state_dict()); nscg = al.add_floor(nscg, max(phi, 1e-6)); nscg.eval()
    nscg48 = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); nscg48.load_state_dict(nsc.state_dict()); nscg48 = al.add_floor(nscg48, max(ph["48"], 1e-6)); nscg48.eval()
    print(f"origin {o}: NSC ell {nsc.globals_()['ell']:.0f} km | moment phi (workload) {phi:.3f}, (48 h) {ph['48']:.3f} | moment nu {nu:.1f} | {json.dumps(info)}", flush=True)
    te = np.flatnonzero(fl == jh.TEST); ARMS = ("IND", "NSC", "NSCG", "NSCG48", "SM", "NSCGSM"); jf.ARMS = ARMS
    jf.COMP = (("NSCG", "NSC"), ("NSCG48", "NSC"), ("SM", "NSC"), ("NSCGSM", "NSC"), ("NSC", "IND"))
    for sd in (0, 1):
        E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); base = SEED + sd; E = {"IND": E["IND"]}
        for a in ARMS[1:]:
            E[a] = np.empty_like(E["IND"])
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = [base, int(s) % (2 ** 31), 7]
            for a, (mdl, nu_a) in (("NSC", (nsc, np.inf)), ("NSCG", (nscg, np.inf)), ("NSCG48", (nscg48, np.inf)), ("SM", (nsc, nu)), ("NSCGSM", (nscg, nu))):
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(al.draws(mdl, X, R, m, key, nu_a), axis=1), axis=1), axis=1)
        for L in (48, "w"):
            r = jf.one_lag(R, E, pos, te, L, SEED + L) if L != "w" else jf.one_work(R, E, pos, te, SEED + 7)
            ids, T = al.storm_totals(R, E, pos, te, L, SEED + (L if L != "w" else 7), ARMS)
            g = {f"{a}_vs_NSC": [round(100 * x, 2) for x in boot_gain(T[a][:, 0], T["NSC"][:, 0], np.random.default_rng(SEED + 9))] for a in ("NSCG", "NSCG48", "SM", "NSCGSM")}
            print(f"  origin {o} seed {sd} {L}: regions {r['regions']} | regional gains " + json.dumps({c: [round(100 * x, 2) for x in v_] for c, v_ in r["gains"].items()})
                  + f" | storm totals ({len(ids)} storms) coverage " + json.dumps({a: round(float(T[a][:, 1].mean()), 3) for a in ARMS}) + " gains " + json.dumps(g), flush=True)
