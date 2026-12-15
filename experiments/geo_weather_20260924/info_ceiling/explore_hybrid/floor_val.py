"""Exploratory, training period only (J4 split: storms 2018-22; fold 4 plays the test, everything fitted on folds 0-3, as ot_val.py).
TX7: regions of one storm in different 2-degree cells are more correlated than NSC's exponential kernel implies (peak 48 h: 0.070
against 0.027), and NSC-standardized regional sums have heavier tails than Gaussian. Candidates, both one global parameter:
  NSCG   NSC with a storm-wide floor in the distance kernel, k(d) = (1 - phi) exp(-d / ell) + phi (a second, storm-wide scale of crew
         sharing); phi fitted by the pairwise composite likelihood on the training pairs with NSC's other parameters frozen
  SM / NSCG-SM   the shared block scaled by sqrt(omega) per storm and draw, omega ~ InvGamma(nu / 2, nu / 2 - 1) (mean 1), nu = 6
All arms reorder IND's draws (factor-form sampling sharing every normal draw). Metrics: regional (storm x cell) CRPS and coverage at
48 h and on the workload, and storm totals (all counties of the regions of storms with >= 2 regions) at 48 h and on the workload;
both scenario seeds; also the fitted phi and the composite NLL of the training pairs farther than 150 km."""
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
from joint_decision import TPTS, WTS
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs, regions
from joint_gap import EVAL, MDRAW, SEED, cover, crps
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
NU = 6.0
ARMS = ("IND", "NSC", "NSCG", "SM", "NSCGSM")


def add_floor(model, phi0=0.02):
    model.lphi = torch.nn.Parameter(torch.tensor(float(np.log(phi0 / (1 - phi0)))))
    ell = model.lell

    def kap(dist):
        p = torch.sigmoid(model.lphi)
        return (1 - p) * torch.exp(-dist / torch.exp(ell)) + p
    model.kap = kap
    return model


def fit_floor(model, X, zt, rw, pi, pj, d, steps=300, lr=0.05):
    """Composite likelihood in phi only (all other parameters frozen), on random 20% subsets of the cross-county terms."""
    for p_ in model.parameters():
        p_.requires_grad_(False)
    model.lphi.requires_grad_(True); opt = torch.optim.Adam([model.lphi], lr=lr); rng = np.random.default_rng([SEED, 31])
    for t in range(steps):
        bp = rng.choice(len(pi), max(1, int(0.2 * len(pi))), replace=False)
        _, tx = jn.terms(model, X, zt, rw[:0], pi[bp], pj[bp], d[bp]); loss = tx.mean(); opt.zero_grad(); loss.backward(); opt.step()
    return float(torch.sigmoid(model.lphi))


def draws(model, X, R, m, key, scale_mix):
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
    n, K = a.shape[0], a.shape[2]; rng = np.random.default_rng(key); Lk = np.linalg.cholesky(kap + 1e-9 * np.eye(n))
    xi = np.einsum("ij,jkm->ikm", Lk, rng.standard_normal((n, K, MDRAW))); eta = rng.standard_normal((n, K, MDRAW)); eps = rng.standard_normal((n, 4, MDRAW))
    shared = np.einsum("ilk,ikm->ilm", a, xi); own = np.einsum("ilk,ikm->ilm", w, eta) + np.sqrt(psi)[:, :, None] * eps
    om = (NU / 2 - 1) / np.maximum(np.random.default_rng([*key, 77]).gamma(NU / 2, 1.0, MDRAW), 1e-12) if scale_mix else np.ones(MDRAW)
    return (np.sqrt(om)[None, None, :] * shared + own).transpose(0, 2, 1)


def storm_totals(R, E, pos, te, L, seed):
    """Per-storm CRPS / total stock and 90% coverage of the storm total over the counties of its regions (storms with >= 2 regions)."""
    if L == "w":
        J = [R["lags"].index(x) for x in TPTS]; obs = R["Y"][:, J] * R["stock"][:, None]; v = te[np.isfinite(obs[te]).all(1)]
        y = WTS[0] * R["stock"][v] + (obs[v] * np.array(WTS[1:])).sum(1); st0 = 48.0 * R["stock"][v]
    else:
        J = [R["lags"].index(L)]; obs = R["Y"][:, J[0]] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]; st0 = R["stock"][v]
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(seed)); out = {a: [] for a in ARMS}; ids = []
    for s in np.unique(r_storm):
        ks = np.flatnonzero(r_storm == s)
        if len(ks) < 2:
            continue
        rows = np.concatenate([members[k] for k in ks]); ids.append(s); pv = pos[v[rows]]; stv = R["stock"][v[rows]]
        for a in ARMS:
            if L == "w":
                S = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
                for k, (wt, j) in enumerate(zip(WTS[1:], J)):
                    S = S + wt * np.clip(R["pred"][v[rows], j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            else:
                k = EVAL.index(L); S = np.clip(R["pred"][v[rows], J[0]][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            T = S.sum(0)[None, :]; Y = np.array([y[rows].sum()])
            out[a].append((float(crps(T, Y)[0] / max(st0[rows].sum(), 1.0)), float(cover(T, Y)[0][0])))
    return ids, {a: np.array(v_) for a, v_ in out.items()}


R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
if len(pi) > PAIR_CAP:
    kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
dd = dd.astype(np.float32)
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd, cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
nscg = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); nscg.load_state_dict(nsc.state_dict()); nscg = add_floor(nscg); nscg.eval()
far = dd > 150.0
with torch.no_grad():
    nll_far0 = float(jn.terms(nscg, X, zt, rw[:0], pi[far], pj[far], dd[far])[1].mean())
phi = fit_floor(nscg, X, zt, rw, pi, pj, dd)
with torch.no_grad():
    nll_far1 = float(jn.terms(nscg, X, zt, rw[:0], pi[far], pj[far], dd[far])[1].mean()); nll_all0 = float(jn.terms(nsc, X, zt, rw[:0], pi, pj, dd)[1].mean()); nll_all1 = float(jn.terms(nscg, X, zt, rw[:0], pi, pj, dd)[1].mean())
print(f"NSC ell {nsc.globals_()['ell']:.0f} km | fitted phi {phi:.4f} | training cross-county NLL: all pairs {nll_all0:.5f} -> {nll_all1:.5f}; pairs > 150 km ({int(far.sum())}) "
      f"{nll_far0:.5f} (phi 0.02) -> {nll_far1:.5f}", flush=True)
te = np.flatnonzero(fl == jh.TEST); jf.ARMS = ARMS; jf.COMP = (("NSCG", "NSC"), ("SM", "NSC"), ("NSCGSM", "NSC"), ("NSCGSM", "NSCG"), ("NSC", "IND"))
for sd in (0, 1):
    E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); base = SEED + sd; E = {"IND": E["IND"]}
    for a in ARMS[1:]:
        E[a] = np.empty_like(E["IND"])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = [base, int(s) % (2 ** 31), 7]
        for a, (mdl, smx) in (("NSC", (nsc, False)), ("NSCG", (nscg, False)), ("SM", (nsc, True)), ("NSCGSM", (nscg, True))):
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(draws(mdl, X, R, m, key, smx), axis=1), axis=1), axis=1)
    print(f"seed {sd}:", flush=True)
    for L in (48, "w"):
        r = jf.one_lag(R, E, pos, te, L, SEED + L) if L != "w" else jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  regions {L}: {r['regions']} regions, {r['storms']} storms | " + " | ".join(f"{a} cov {r['arms'][a]['coverage90_region']:.3f}" for a in ARMS)
              + " | gains " + json.dumps({c: [round(100 * x, 2) for x in g] for c, g in r["gains"].items()}), flush=True)
        ids, T = storm_totals(R, E, pos, te, L, SEED + (L if L != "w" else 7))
        g = {f"{a}_vs_NSC": [round(100 * x, 2) for x in boot_gain(T[a][:, 0], T["NSC"][:, 0], np.random.default_rng(SEED + 9))] for a in ("NSCG", "SM", "NSCGSM")}
        g["NSC_vs_IND"] = [round(100 * x, 2) for x in boot_gain(T["NSC"][:, 0], T["IND"][:, 0], np.random.default_rng(SEED + 9))]
        print(f"  storm totals {L}: {len(ids)} storms | coverage " + json.dumps({a: round(float(T[a][:, 1].mean()), 3) for a in ARMS}) + " | gains " + json.dumps(g), flush=True)
