"""J13 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): a theory-structured neural copula against the unstructured learned copula on
both held-out periods. AsymODE has two flows, and each leaves its own shared signature on the forecast errors of a storm's counties:
  restoration  shared crews -> an accumulating clock (Proposition 16; integrated OU kernel G_theta) plus, under congestion, a shared
               random slope whose amplitude follows the regional burden (Corollary 16.1; kernel L L' / 48^2)
  damage       new outages after the origin driven by a spatially correlated hazard error eps_i: their stock at lead L is
               nu_i d_0 eps_i (e^{-L/tau_r} - e^{-L/tau_d}) / (1/tau_d - 1/tau_r) when the hazard decays at rate 1/tau_d after the
               origin and outages are restored at rate 1/tau_r -> a transient shared term with a hump profile h(L)
Normal-score covariance of counties i, j of one storm (k_ij = exp(-d_ij / ell); h normalized to peak 1):
    Cov(Z_iL, Z_jL') = k_ij [s_i s_j G(L,L') + e_i e_j L L'/48^2 + u_i u_j h(L) h(L')] + delta_ij [c_i^2 G(L,L') + v_i^2 h(L) h(L') + delta_LL' psi_iL]
(shared clock s, congestion slope e and damage transient u; the county's own clock c, own damage transient v and nugget psi)
Arms (rows, marginals, pools, regions, random numbers, bootstrap of J4 / J11 / M1 / J12):
  IND, STR       J4 / J11 (stored fits)
  STRB           J12 (J6's fit on 2018-2022; refitted on sample I for the 2014-2017 split)
  NFC            M1's selected unstructured learned copula (free 4 x K loadings per county), retrained as in J12
  NSC            the structured neural copula: amplitudes s, e, u, c, v, psi = exp(base + MLP(x_i)) of the same 17 county features as
                 NFC; G_theta, L L', h(L) and k_ij carry the lead-time and distance structure (globals theta, ell, tau_d, tau_r);
                 starts at STR (e = u = v = 0.1); grid weight decay {0, 1e-3}; M1's selection protocol (fold 4 early stopping, refit)
  NSCK           NSC without the damage flow (u = v = 0)
  STRBD          the theory-only template with the damage flow: STRB + (su k_ij + sv delta_ij) h(L) h(L') (ten constants), fitted like J6
                 (pairwise composite likelihood, J6's start values, 300 full-batch steps) on the J13 training pairs
  python joint_nsc.py smoke        few storms, few steps: shapes and checks only, no readings
  python joint_nsc.py run J4 0     one split x origin -> nfc_parts/J13_J4_o0.json
  python joint_nsc.py collect      -> results/v1/info_ceiling/joint_nsc.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
from joint_endog import B_INIT, fit_endog  # noqa: E402
from joint_endog_nfc import OUTB, rows_b  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_struct import PAIR_CAP, T_LR, T_STEPS, fit_template, gmat_np  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTJ = RES / "joint_nsc.json"
ARMS = ("IND", "STR", "STRB", "NFC", "NSC", "NSCK", "STRBD")
COMP = (("NSC", "NFC"), ("NSC", "NSCK"), ("STRBD", "STRB"), ("NSC", "STR"), ("NSC", "STRB"), ("NSCK", "NFC"), ("STRBD", "NFC"),
        ("NSC", "IND"), ("NFC", "STR"), ("STRB", "STR"), ("STR", "IND"), ("NFC", "IND"))
GRIDS = {"NSC": [dict(damage=True, wd=wd) for wd in (0.0, 1e-3)], "NSCK": [dict(damage=False, wd=wd) for wd in (0.0, 1e-3)]}
SPLITS, ORIGINS, SEEDS, MARGIN, MARGIN_W = ("J4", "J11"), (0, 12), (0, 1), -0.0025, -0.005
TD0, DL0, U0 = 4.0, 26.0, 0.1                  # damage start: hazard decay 4 h, restoration 30 h; shared damage amplitude 0.1


def hump_np(td, tr):
    L = np.array(EVAL, float); ls = np.log(tr / td) * td * tr / (tr - td)
    return (np.exp(-L / tr) - np.exp(-L / td)) / (np.exp(-ls / tr) - np.exp(-ls / td))


def bases_t(th, td, tr):
    """Torch: chol(G_theta), L/48 and the normalized damage hump at the evaluation lags."""
    import torch
    th, td, tr = th.double(), td.double(), tr.double()
    L = torch.tensor(EVAL, dtype=torch.float64); lo, hi = torch.minimum(L[:, None], L[None, :]), torch.maximum(L[:, None], L[None, :])
    G = 2 * th * lo - 2 * th ** 2 * (1 - torch.exp(-lo / th)) + th ** 2 * (1 - torch.exp(-lo / th)) * (1 - torch.exp(-(hi - lo) / th))
    G = G / G[-1, -1]; Lg = torch.linalg.cholesky(G + 1e-10 * torch.eye(len(EVAL), dtype=torch.float64))
    ls = torch.log(tr / td) * td * tr / (tr - td)
    h = (torch.exp(-L / tr) - torch.exp(-L / td)) / (torch.exp(-ls / tr) - torch.exp(-ls / td))
    return Lg, L / L[-1], h


def make_nsc(d, cfg, p0):
    """Structured neural copula with NFC's interface (forward -> a, w, psi; kap; MLP parameters named body / head)."""
    import torch

    class NSC(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kernel, self.damage = True, cfg["damage"]
            f = lambda v: torch.nn.Parameter(torch.tensor(np.asarray(v, float), dtype=torch.float32))  # noqa: E731
            self.lth, self.lell, self.ltd, self.ldl = f(np.log(p0["theta"])), f(np.log(p0["ell"])), f(np.log(TD0)), f(np.log(DL0))
            self.base = f([0.5 * np.log(p0["ss"]), np.log(U0), np.log(U0), 0.5 * np.log(p0["sc"]), np.log(U0), 0.0, 0.0, 0.0, 0.0])
            self.body = torch.nn.Sequential(torch.nn.Linear(d, jn.HIDDEN), torch.nn.SiLU(), torch.nn.Linear(jn.HIDDEN, jn.HIDDEN), torch.nn.SiLU())
            self.head = torch.nn.Linear(jn.HIDDEN, 9)
            torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)

        def amps(self, x):
            o = self.base + self.head(self.body(x)); s, e, u, c, v = (torch.exp(o[:, k]) for k in range(5))
            return s, e, (u if self.damage else u * 0.0), c, (v if self.damage else v * 0.0), torch.exp(o[:, 5:])

        def forward(self, x):
            td = torch.exp(self.ltd); Lg, hv, h = (v.float() for v in bases_t(torch.exp(self.lth), td, td + torch.exp(self.ldl)))
            s, e, u, c, v, psi = self.amps(x); n = x.shape[0]
            a = torch.cat([s[:, None, None] * Lg[None], (e[:, None] * hv[None])[:, :, None], (u[:, None] * h[None])[:, :, None]], dim=2)
            w = torch.cat([c[:, None, None] * Lg[None], (v[:, None] * h[None])[:, :, None], torch.zeros(n, len(EVAL), 1)], dim=2)
            return a, w, psi

        def kap(self, dist):
            return torch.exp(-dist / torch.exp(self.lell))

        def globals_(self):
            f = lambda v: float(torch.exp(v.detach()))  # noqa: E731
            return dict(theta=f(self.lth), ell=f(self.lell), tau_d=f(self.ltd), tau_r=f(self.ltd) + f(self.ldl))
    torch.manual_seed(SEED)
    return NSC()


def fit_endog_d(z, b, pi, pj, dd, steps):
    """J6's composite likelihood with the damage flow (su k_ij + sv delta_ij) h(L) h(L') added (ten constants; J6's start, steps, rate)."""
    import torch
    torch.manual_seed(SEED); torch.set_num_threads(2)
    w = np.flatnonzero(np.isfinite(z).all(1))
    zw, zi, zj, bw, bi, bj, d = (torch.tensor(v, dtype=torch.float64) for v in (z[w], z[pi], z[pj], b[w], b[pi], b[pj], dd))
    init = dict(B_INIT, su=U0 ** 2, sv=U0 ** 2, td=TD0, dl=DL0)
    p = {k: torch.tensor(np.log(v), dtype=torch.float64, requires_grad=True) for k, v in init.items()}
    iu = torch.triu_indices(len(EVAL), len(EVAL), 1); opt = torch.optim.Adam(list(p.values()), lr=T_LR); hist = []
    hv = torch.tensor(EVAL, dtype=torch.float64) / EVAL[-1]; Hm = hv[:, None] * hv[None, :]

    def nll2(r, a, c):
        r = r.clamp(-0.999, 0.999)
        return 0.5 * torch.log1p(-r ** 2) + (a ** 2 - 2 * r * a * c + c ** 2) / (2 * (1 - r ** 2))
    for t in range(steps):
        ss, se, sc, ell, th, bh, su, sv, td, dl = (torch.exp(p[k]) for k in ("ss", "se", "sc", "ell", "theta", "bh", "su", "sv", "td", "dl"))
        Lg, _, h = bases_t(th, td, td + dl); G = Lg @ Lg.T; Hd = h[:, None] * h[None, :]; dG, dH, dD = (torch.diagonal(M) for M in (G, Hm, Hd))
        gw, gi, gj = bw / (bw + bh), bi / (bi + bh), bj / (bj + bh)
        Vw, Vi, Vj = ((ss + sc) * dG[None, :] + se * gg[:, None] * dH[None, :] + (su + sv) * dD[None, :] + 1.0 for gg in (gw, gi, gj))
        cw = (ss + sc) * G[iu[0], iu[1]][None, :] + se * gw[:, None] * Hm[iu[0], iu[1]][None, :] + (su + sv) * Hd[iu[0], iu[1]][None, :]
        tw = nll2(cw / torch.sqrt(Vw[:, iu[0]] * Vw[:, iu[1]]), zw[:, iu[0]], zw[:, iu[1]])
        K = torch.exp(-d / ell)
        cx = (ss * K)[:, None, None] * G[None] + (se * torch.sqrt(gi * gj + 1e-12) * K)[:, None, None] * Hm[None] + (su * K)[:, None, None] * Hd[None]
        tx = nll2(cx / torch.sqrt(Vi[:, :, None] * Vj[:, None, :]), zi[:, :, None], zj[:, None, :])
        nll = (tw.sum() + tx.sum()) / (tw.numel() + tx.numel())
        opt.zero_grad(); nll.backward(); opt.step()
        if t in (0, steps - 1):
            hist.append(nll.item())
    out = {k: float(torch.exp(v.detach())) for k, v in p.items()}; out["tau_r"] = out["td"] + out["dl"]; out["nll"] = hist
    return out


def by_class13(R, E, pos, te, L, rng_seed):
    """Regions by median burden class (>= 30 regions): the J13 comparisons and the pair-correlation profile (descriptive; as J12)."""
    from joint_dyn import profile
    from joint_field import boot_gain, regions
    from joint_gap import crps
    k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]; pv = pos[v]
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(rng_seed)); st0 = R["stock"][v]
    SS = {a: np.clip(R["pred"][v, j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * st0[:, None] for a in jf.ARMS}
    TY = np.array([y[mm].sum() for mm in members]); T0 = np.array([st0[mm].sum() for mm in members])
    per = {a: crps(np.array([SS[a][mm].sum(0) for mm in members]), TY) / np.maximum(T0, 1.0) for a in SS}
    cls = np.array([int(np.median(R["bcls"][v[mm]])) for mm in members]); out = {}
    for c in range(3):
        mk = cls == c
        if mk.sum() < 30:
            continue
        bsc = np.unique(r_storm[mk]); bic = np.searchsorted(bsc, r_storm[mk]); agg = lambda a: np.bincount(bic, per[a][mk], minlength=len(bsc))  # noqa: E731
        out[str(c)] = dict(regions=int(mk.sum()), **{f"{a}_vs_{b_}": boot_gain(agg(a), agg(b_), np.random.default_rng(rng_seed + 4))
                                                      for a, b_ in (("NSC", "NFC"), ("NSC", "STRB"), ("NSC", "NSCK"), ("STRBD", "STRB"), ("NFC", "STR"))},
                           pair_correlation=profile(SS, y, [members[q] for q in np.flatnonzero(mk)], np.random.default_rng(rng_seed + 5)))
    return out


def amp_summary(model, X, R, rows_):
    """Mean amplitudes by burden class on the given rows (descriptive)."""
    import torch
    with torch.no_grad():
        s, e, u, c, v, psi = (t.double().numpy() for t in model.amps(X[torch.as_tensor(rows_)]))
    cl = np.clip(R["bcls"][rows_], 0, 2)
    return {str(k): dict(rows=int((cl == k).sum()), s=float(s[cl == k].mean()), e=float(e[cl == k].mean()), u=float(u[cl == k].mean()),
                         c=float(c[cl == k].mean()), v=float(v[cl == k].mean()), psi=psi[cl == k].mean(0).round(4).tolist()) for k in range(3) if (cl == k).sum() > 0}


def run(split, origin, smoke):
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, origin, smoke); TEST = jh.TEST; fl = R["fold"]
    elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, gains_ref = jn.stored(split, origin)
    X = torch.as_tensor(jn.features(R, tr)); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); d32 = dd.astype(np.float32); vr, vp = fl[rw] == jn.VAL_FOLD, fl[pi] == jn.VAL_FOLD
    tr_set, va_set, full = (rw[~vr], pi[~vp], pj[~vp], d32[~vp]), (rw[vr], pi[vp], pj[vp], d32[vp]), (rw, pi, pj, d32)
    z03 = zl.copy(); z03[fl == jn.VAL_FOLD] = np.nan
    str03 = fit_template("STR", z03, tr_set[1], tr_set[2], tr_set[3].astype(np.float64), 30 if smoke else T_STEPS)
    str_val = jn.mean_nll(jn.make_model(X.shape[1], dict(kernel=True), jn.start(dict(init="STR"), str03, 0)), X, zt, *va_set)
    # STRB as J12, STRBD fitted on the J13 training pairs
    if split == "J4":
        pB = json.load(open(RES / "joint_endog.json"))[f"origin_{origin}"]["fits"]["STRB"]
    else:
        pB = fit_endog(zl, b, pi, pj, dd, 30 if smoke else T_STEPS)
    pD = fit_endog_d(zl, b, pi, pj, dd, 30 if smoke else T_STEPS)
    # NFC as M1 / J12
    models, sel = {}, {}
    m1 = None if smoke else json.loads((jn.PARTS / f"{split}_o{origin}.json").read_text())
    if smoke:
        i_, cfg, steps = 0, jn.GRIDS["NFC"][0], 5
    else:
        cf = m1["selection"]["NFC"]["configs"]; i_ = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg, steps = cf[i_]["cfg"], cf[i_]["best_step"]
    mdl = jn.make_model(X.shape[1], cfg, jn.start(cfg, fits["STR"], i_)); jn.train(mdl, X, zt, *full, cfg, steps, val=None, seed=100 + i_); models["NFC"] = mdl
    # NSC, NSCK: M1's selection protocol
    for arm, grid in GRIDS.items():
        sel[arm] = []
        for c, cfg in enumerate(grid[:1] if smoke else grid):
            h = jn.train(make_nsc(X.shape[1], cfg, str03), X, zt, *tr_set, cfg, 30 if smoke else jn.STEPS_MAX, val=va_set, seed=c)
            sel[arm].append(dict(cfg=cfg, **h)); print(f"  {split} origin {origin} {arm} {cfg}: stopped at {h['best_step']} val {h['best_val']:.5f}", flush=True)
        bi_ = min(range(len(sel[arm])), key=lambda i: sel[arm][i]["best_val"]); cfg = sel[arm][bi_]["cfg"]
        mdl = make_nsc(X.shape[1], cfg, fits["STR"])
        jn.train(mdl, X, zt, *full, cfg, 10 if smoke else sel[arm][bi_]["best_step"], val=None, seed=100 + bi_); models[arm] = mdl
    te_rows = np.flatnonzero(fl == TEST)
    j12 = None if smoke else {str(sd): {f"L{L}": json.loads(OUTB.read_text())[f"{split}_origin_{origin}"]["seeds"][str(sd)]["lags"][f"L{L}"]["gains"]["STRB_vs_STR"]
                                       for L in EVAL} for sd in SEEDS}
    out = dict(split=split, origin=origin, str_val_nll=float(str_val), STRB_fit=pB, STRBD_fit=pD, seeds={},
               selection={a: dict(chosen=min(s, key=lambda r: r["best_val"])["cfg"], chosen_val_nll=min(r["best_val"] for r in s),
                                  configs=[dict(cfg=r["cfg"], best_val=r["best_val"], best_step=r["best_step"], curve=r["curve"]) for r in s])
                          for a, s in sel.items()},
               globals={a: models[a].globals_() for a in GRIDS}, amplitudes_test={a: amp_summary(models[a], X, R, te_rows) for a in GRIDS},
               hump_STRBD=hump_np(pD["td"], pD["tau_r"]).round(4).tolist())
    if smoke:
        m0 = make_nsc(X.shape[1], dict(damage=False, wd=0.0), fits["STR"])
        with torch.no_grad():
            m0.base[1] = float(np.log(1e-6))
        out["init_identity"] = abs(jn.mean_nll(m0, X, zt, *full) - jn.str_form_nll(fits["STR"], np.nan_to_num(zl), *full))
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; jf.ARMS, jf.COMP = ARMS, COMP; nl = len(EVAL); hv = np.array(EVAL, float) / EVAL[-1]
    hD = hump_np(pD["td"], pD["tau_r"])
    for sd in SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in ("STRB", "STRBD", *models):
            E[a] = np.empty_like(E["IND"])
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            rs = np.random.default_rng([base, key, 3]); Xi, Nu = rs.standard_normal((len(m), MDRAW, nl)), rs.standard_normal((len(m), MDRAW, nl))
            d = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1)
            Xs = np.random.default_rng([base, key, 7]).standard_normal((len(m), MDRAW))
            ru = np.random.default_rng([base, key, 9]); Xu, Xv = ru.standard_normal((len(m), MDRAW)), ru.standard_normal((len(m), MDRAW))
            for a, p in (("STRB", pB), ("STRBD", pD)):
                K = np.exp(-d / p["ell"])
                S = np.einsum("ij,jmk,lk->iml", np.linalg.cholesky(p["ss"] * K + (p["sc"] + 1e-9) * np.eye(len(m))), Xi,
                              np.linalg.cholesky(gmat_np(p["theta"]) + 1e-12 * np.eye(nl)))
                gg = np.sqrt(b[m] / (b[m] + p["bh"])); Le = np.linalg.cholesky(p["se"] * np.outer(gg, gg) * K + 1e-9 * np.eye(len(m)))
                S = S + (Le @ Xs)[:, :, None] * hv[None, None, :]
                if a == "STRBD":
                    S = S + ((np.linalg.cholesky(p["su"] * K + 1e-9 * np.eye(len(m))) @ Xu) + np.sqrt(p["sv"]) * Xv)[:, :, None] * hD[None, None, :]
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(S + Nu, axis=1), axis=1), axis=1)
            for a, mdl in models.items():
                lat = jn.latents(mdl, X, R, m, [base, key, 7])
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
        if smoke:
            ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("STRB", "STRBD", *models))
            r = jf.one_lag(R, E, pos, te, 48, SEED, extra=True); w = jf.one_work(R, E, pos, te, SEED + 7)
            print(f"  smoke {split} origin {origin}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | arms keep IND's draws {ok}"
                  f" | NSC at STR (e = u = 0) objective = STR objective, |diff| {out['init_identity']:.1e} | STRBD fit finite "
                  f"{np.isfinite([v for k, v in pD.items() if k != 'nll']).all()} | hump {np.round(hD, 3).tolist()} | keys {sorted(r)} {sorted(w)}", flush=True)
            return out
        lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=True) for L in EVAL}
        G = lambda L, c: lags[f"L{L}"]["gains"][c]  # noqa: E731
        rep = max(abs(x - y) for L in EVAL for x, y in zip(G(L, "STR_vs_IND"), gains_ref[str(sd)][f"L{L}"]))
        out["seeds"][str(sd)] = dict(lags=lags, workload=jf.one_work(R, E, pos, te, SEED + 100 * origin + 7),
                                     by_burden_class_L24=by_class13(R, E, pos, te, 24, SEED + 100 * origin + 24),
                                     by_burden_class_L48=by_class13(R, E, pos, te, 48, SEED + 100 * origin + 48), reproduces_STR_vs_IND=rep,
                                     reproduces_J12_STRB_vs_STR=max(abs(x - y) for L in EVAL for x, y in zip(G(L, "STRB_vs_STR"), j12[str(sd)][f"L{L}"])))
        print(f"  {split} origin {origin} seed {sd}: reproduces {rep:.1e} | " + " | ".join(
            f"L{L} " + json.dumps({c: [round(100 * x, 2) for x in G(L, c)] for c in ("NSC_vs_NFC", "NSC_vs_NSCK", "STRBD_vs_STRB")}) for L in EVAL)
            + " | work " + json.dumps({c: [round(100 * x, 2) for x in out["seeds"][str(sd)]["workload"]["gains"][c]] for c in ("NSC_vs_NFC", "NSC_vs_NSCK")}), flush=True)
        del E
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J13_{split}_o{origin}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J13)", "arms": ARMS, "grids": GRIDS, "margins": dict(lags=MARGIN, workload=MARGIN_W)}
    for s in SPLITS:
        for o in ORIGINS:
            out[f"{s}_origin_{o}"] = json.loads((jn.PARTS / f"J13_{s}_o{o}.json").read_text())
    SD = [str(x) for x in SEEDS]
    G_ = lambda s, o, sd, L, c: out[f"{s}_origin_{o}"]["seeds"][sd]["lags"][f"L{L}"]["gains"][c]  # noqa: E731
    W_ = lambda s, o, sd, c: out[f"{s}_origin_{o}"]["seeds"][sd]["workload"]["gains"][c]  # noqa: E731
    out["decision"] = {
        "reproduces_STR_vs_IND": bool(max(out[f"{s}_origin_{o}"]["seeds"][sd]["reproduces_STR_vs_IND"] for s in SPLITS for o in ORIGINS for sd in SD) < 1e-12),
        "J13a_NSC_noninferior_to_NFC_peak": {s: bool(all(G_(s, 0, sd, L, "NSC_vs_NFC")[1] > MARGIN for sd in SD for L in (24, 48))
                                                     and all(W_(s, 0, sd, "NSC_vs_NFC")[1] > MARGIN_W for sd in SD)) for s in SPLITS},
        "J13b_damage_term_informative_peak_24h": {s: bool(all(G_(s, 0, sd, 24, "NSC_vs_NSCK")[1] > 0 for sd in SD)) for s in SPLITS},
        "J13c_theory_damage_term_informative_peak_24h": {s: bool(all(G_(s, 0, sd, 24, "STRBD_vs_STRB")[1] > 0 for sd in SD)) for s in SPLITS},
        "J13d_NSC_noninferior_to_STR_plus12_48h": {s: bool(all(G_(s, 12, sd, 48, "NSC_vs_STR")[1] > MARGIN for sd in SD)) for s in SPLITS}}
    OUTJ.write_text(json.dumps(out, indent=1))
    print("decision", json.dumps(out["decision"]), "->", OUTJ, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            for org in ORIGINS:
                run(sp, org, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
