"""Exploratory (TX29; J28's training years only, 2014-17 and 2023-25; training fold 4 as pseudo-test, as TX27; no 2018-22 row is read).
TX28: in every fit so far the NSC kernel range drifts to 1.5-3 times the template's likelihood range (peak: J4 132 vs 92 km, J11 228 vs
88 km, J28 266 vs 89 km; +12 h: 230-233 vs 108-110 km). On J28's training pairs NSC then under-states the short-range correlation
(workload 0.18 vs 0.30 at 25-50 km) and over-states it beyond 100 km (0.05 vs 0.03 at 200-300 km), while the template's range (89 km)
matches the empirical decay (75-85 km). NSCF = NSC with the kernel range fixed at the template's likelihood estimate on the same
training rows (two-stage: the template first, then the network's amplitudes); all else as NSC (J28's chosen configuration, steps on
fold 3 from folds 0-2, refit on folds 0-3). Fold-4 readings: composite NLL, pair correlation by distance, and with the analog margin
(K = 100, analogs from folds 0-3) the regional CRPS (normalized and cost-weighted), coverage by region size and the pre-positioning LP
(pooled and per-storm regret), two scenario seeds."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
import joint_an as jan
import joint_atc_diag as jd
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
import joint_p2 as jp
from cal_lib import test_scores
from joint_decision import C_STAGE, PRIMARY, WTS, realized, solve
from joint_decision import boot_gain as boot_seed
from joint_field import boot_gain, pairs, regions
from joint_gap import EVAL, MDRAW, SEED, cover, crps
from joint_struct import PAIR_CAP, T_STEPS, fit_template
torch.set_num_threads(2)
R = jp.rows_p2(False); YR = np.load(jp.OUTG(False))["year"].astype(int); f0 = R["fold"].copy(); fl = f0.copy()
fl[f0 == jh.TEST] = 99; fl[f0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
assert not np.isin(YR[fl <= jh.TEST], np.arange(2018, 2023)).any()
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST; te = np.flatnonzero(te_mask)
zl4 = test_scores(R, zl, st, tr, te_mask & elig); ztr = np.where(tr[:, None], zl4, np.nan)
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)
A4, P4, Y4 = jan.analog_sets(R)


def pset(mask, cap_seed):
    rw_ = np.flatnonzero(mask & np.isfinite(zl4).all(1)); pi_, pj_, dd_ = pairs(R, mask)
    if len(pi_) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, cap_seed]).choice(len(pi_), PAIR_CAP, replace=False)); pi_, pj_, dd_ = pi_[kk], pj_[kk], dd_[kk]
    ok = np.isfinite(zl4[pi_]).all(1) & np.isfinite(zl4[pj_]).all(1)
    return rw_, pi_[ok], pj_[ok], dd_[ok].astype(np.float32)


P_in, P_v3, P_all, P_te = pset(tr & (fl < 3), 99), pset(tr & (fl == 3), 98), pset(tr, 99), pset(te_mask & elig, 97)
STRf = fit_template("STR", ztr, P_all[1], P_all[2], P_all[3].astype(np.float64), T_STEPS)
print(f"rows: training {tr.sum()} | pseudo-test {len(te)} | STR on folds 0-3: " + ", ".join(f"{k} {v:.3f}" for k, v in STRf.items() if k != "nll"), flush=True)
Kf = json.loads((jn.PARTS / "J28_fitk.json").read_text()); s_ = Kf["selection"]["NSC"]; i_n = s_["chosen"]; cfg = s_["configs"][i_n]["cfg"]


def mk(fixed):
    m = js.make_nsc(X.shape[1], cfg, STRf)
    if fixed:
        m.lell.requires_grad_(False)
    return m


models, info = {}, {}
for nm, fixed in (("NSC", False), ("NSCF", True)):
    h = jn.train(mk(fixed), X, zt, *P_in, cfg, jn.STEPS_MAX, val=P_v3, seed=100 + i_n)
    m = mk(fixed); jn.train(m, X, zt, *P_all, cfg, max(h["best_step"], 1), val=None, seed=100 + i_n); m.eval(); models[nm] = m
    info[nm] = dict(fold3_nll=h["best_val"], step=h["best_step"], fold4_nll=jn.mean_nll(m, X, zt, *P_te), globals=m.globals_())
    print(f"{nm}: fold-3 NLL {h['best_val']:.5f} at step {h['best_step']} | fold-4 NLL {info[nm]['fold4_nll']:.5f} | globals "
          + ", ".join(f"{k} {v:.2f}" for k, v in info[nm]["globals"].items()), flush=True)

# pair correlation on fold-4 pairs by distance: observed vs implied (48 h and workload)
pi, pj, dd = pairs(R, te_mask & elig); ok = np.isfinite(zl4[pi]).all(1) & np.isfinite(zl4[pj]).all(1); pi, pj, dd = pi[ok], pj[ok], dd[ok]
wl_ = np.array(WTS[1:], float); k48 = EVAL.index(48); imp = {}
with torch.no_grad():
    for nm, mdl in models.items():
        A_, W_, PS = (t_.double().numpy() for t_ in mdl(X)); kp = mdl.kap(torch.as_tensor(dd)).double().numpy()
        V = (A_ ** 2).sum(-1) + (W_ ** 2).sum(-1) + PS; Aw = np.einsum("l,nlk->nk", wl_, A_); Ww = np.einsum("l,nlk->nk", wl_, W_)
        Vw = (Aw ** 2).sum(-1) + (Ww ** 2).sum(-1) + (PS * wl_ ** 2).sum(-1)
        imp[nm] = (kp * (A_[pi, k48] * A_[pj, k48]).sum(-1) / np.sqrt(V[pi, k48] * V[pj, k48]), kp * (Aw[pi] * Aw[pj]).sum(-1) / np.sqrt(Vw[pi] * Vw[pj]))
zw = (zl4 * wl_).sum(1); okr = np.flatnonzero(te_mask & elig & np.isfinite(zl4).all(1))
obs48 = zl4[pi, k48] * zl4[pj, k48]; obsw = zw[pi] * zw[pj] / np.mean(zw[okr] ** 2); pc = []
print("fold-4 pair correlation (48 h: observed / NSC / NSCF | workload: observed / NSC / NSCF)", flush=True)
for a_, b_ in ((0, 50), (50, 100), (100, 150), (150, 200), (200, 300)):
    k = (dd >= a_) & (dd < b_)
    pc.append(dict(dist=f"{a_}-{b_}", pairs=int(k.sum()), obs48=float(obs48[k].mean()), obsw=float(obsw[k].mean()),
                   **{f"{nm}48": float(imp[nm][0][k].mean()) for nm in models}, **{f"{nm}w": float(imp[nm][1][k].mean()) for nm in models}))
    print(f"    {a_:>3}-{b_:<3} km: {k.sum():6d} pairs | {pc[-1]['obs48']:.3f} / {pc[-1]['NSC48']:.3f} / {pc[-1]['NSCF48']:.3f} | "
          f"{pc[-1]['obsw']:.3f} / {pc[-1]['NSCw']:.3f} / {pc[-1]['NSCFw']:.3f}", flush=True)

pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te)); storms_te = np.unique(R["g"][te]); BINS = (5, 10, 15, 30, 10 ** 9); p, t = PRIMARY
out = dict(info=info, STR=STRf, pair_corr=pc)
f = lambda g: f"{100 * g[0]:+.2f} [{100 * g[1]:+.2f}, {100 * g[2]:+.2f}]"  # noqa: E731
for sd in (0, 1):
    EAN = jan.an_draws(R, A4, P4, Y4, te, pos, sd, storms_te); E = {"AN-IND": EAN, "AN-NSC": np.zeros_like(EAN), "AN-NSCF": np.zeros_like(EAN)}
    for s in storms_te:
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; sa = np.sort(EAN[p_], axis=1)
        for nm, mdl in models.items():
            rk = np.argsort(np.argsort(jn.latents(mdl, X, R, m, [SEED + sd, int(s) % (2 ** 31), 7]), axis=1), axis=1); E[f"AN-{nm}"][p_] = np.take_along_axis(sa, rk, axis=1)
    res = {}
    for L in (24, 48, "w"):
        rs = SEED + (7 if L == "w" else L); v, y, Sf, st0 = jd.target(R, E, pos, te, L)
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(rs)); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
        TY = np.array([y[mm].sum() for mm in members]); T0 = np.maximum(np.array([st0[mm].sum() for mm in members]), 1.0); n = np.array([len(mm) for mm in members])
        SS = {a: Sf(a) for a in E}; TS = {a: np.array([SS[a][mm].sum(0) for mm in members]) for a in E}; del SS
        TC, _, _ = jd.calibrate({"AN-IND": TS["AN-IND"]}, TY, r_storm, members, [SEED, 21, sd]); TS["AN-CONF"] = TC["AN-INDC"]
        cr = {a: crps(T, TY) for a, T in TS.items()}; rcn = {a: np.bincount(bi, c / T0, minlength=len(bs)) for a, c in cr.items()}
        rcw = {a: np.bincount(bi, c, minlength=len(bs)) for a, c in cr.items()}; cov = {a: cover(T, TY)[0] for a, T in TS.items()}; nb = np.digitize(n, BINS[1:-1])
        CMPS = (("AN-NSCF", "AN-NSC"), ("AN-NSC", "AN-IND"), ("AN-NSCF", "AN-IND"), ("AN-NSCF", "AN-CONF"))
        e = dict(regions=len(members), storms=len(bs),
                 gain_norm={f"{x}_vs_{y_}": boot_gain(rcn[x], rcn[y_], np.random.default_rng(rs + 2)) for x, y_ in CMPS},
                 gain_cost={f"{x}_vs_{y_}": boot_gain(rcw[x], rcw[y_], np.random.default_rng(rs + 3)) for x, y_ in CMPS},
                 coverage={a: float(c.mean()) for a, c in cov.items()},
                 coverage_by_size={(f"{BINS[q]}+" if q == len(BINS) - 2 else f"{BINS[q]}-{BINS[q + 1] - 1}"): dict(regions=int((nb == q).sum()), cost_share=float(TY[nb == q].sum() / TY.sum()),
                                   **{a: float(c[nb == q].mean()) for a, c in cov.items()}) for q in range(len(BINS) - 1) if (nb == q).any()})
        if L == "w":
            storms = sorted(set(r_storm.tolist())); reg = {s: np.flatnonzero(r_storm == s) for s in storms}; orc = np.array([C_STAGE * TY[reg[s]].sum() for s in storms])
            absr = {a: np.array([realized(solve(T[reg[s]], p, t), TY[reg[s]], p, t) for s in storms]) - orc for a, T in TS.items()}
            e["pooled_regret"] = {a: float(r.sum() / orc.sum()) for a, r in absr.items()}; e["mean_relative_regret"] = {a: float((r / orc).mean()) for a, r in absr.items()}
            e["pooled_gain"] = {f"{x}_vs_{y_}": boot_seed(absr[x], absr[y_], SEED + 31) for x, y_ in CMPS}
            e["relative_gain"] = {f"{x}_vs_{y_}": boot_seed(absr[x] / orc, absr[y_] / orc, SEED + 105) for x, y_ in CMPS}
        res[str(L)] = e
        print(f"seed {sd} | {L} ({len(members)} regions, {len(bs)} storms): coverage " + " ".join(f"{a} {c:.3f}" for a, c in e["coverage"].items())
              + "\n    normalized " + " | ".join(f"{c} {f(g)}" for c, g in e["gain_norm"].items())
              + "\n    cost-weighted " + " | ".join(f"{c} {f(g)}" for c, g in e["gain_cost"].items())
              + "\n    by size " + " ; ".join(f"{k_} ({d_['regions']} reg, cost {d_['cost_share']:.2f}): IND {d_['AN-IND']:.2f} NSC {d_['AN-NSC']:.2f} NSCF {d_['AN-NSCF']:.2f} CONF {d_['AN-CONF']:.2f}"
                                       for k_, d_ in e["coverage_by_size"].items())
              + ("" if L != "w" else "\n    pooled regret " + " ".join(f"{a} {x:.3f}" for a, x in e["pooled_regret"].items()) + " | per-storm " + " ".join(f"{a} {x:.3f}" for a, x in e["mean_relative_regret"].items())
                 + "\n    pooled gains " + " | ".join(f"{c} {f(g)}" for c, g in e["pooled_gain"].items()) + "\n    per-storm gains " + " | ".join(f"{c} {f(g)}" for c, g in e["relative_gain"].items())), flush=True)
    out[str(sd)] = res
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / "tx29_range_fix.json").write_text(json.dumps(out, indent=1, default=float))
