"""Exploratory, training period of the 2023-25 split only (TX27; 2018-2022 storms, fold 4 as pseudo-test, as TX19-TX23; no held-out
row). TX26: within storms the observed pair correlation of the normal scores falls off faster than NSC's single exponential kernel
(fitted range 40-80 km against NSC's 100-125 km) and keeps a floor of 0.01-0.06 out to 300 km, so NSC under-states both short-range
and long-range sharing, and its regional totals are too narrow in the largest regions (TX25). Mechanism: crews are shared at two
levels, local depots and the utility / mutual-aid pool. NSC2 = NSC with a two-scale kernel
    kappa(d) = (1 - w) exp(-d / ell_1) + w exp(-d / ell_2)            (start ell_1 = 60 km, ell_2 = 600 km, w = 0.2; all learned)
Both models: J13's chosen configuration, steps chosen on fold 3 with folds 0-2, refitted on folds 0-3. Fold-4 readings: composite NLL,
pair correlation by distance (observed vs implied), and with the analog margin (K = 100, analogs from folds 0-3) regional coverage by
region size, regional CRPS (per-region normalized and cost-weighted) and the pre-positioning LP (pooled and per-storm regret)."""
import json
import sys
import types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.special import ndtr
from sklearn.neighbors import NearestNeighbors
import joint_atc_diag as jd
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from cal_lib import test_scores
from joint_decision import C_STAGE, PRIMARY, TPTS, WTS, realized, solve
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs, regions
from joint_gap import EVAL, MDRAW, SEED, cover, crps
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
K = 100
R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
jev = [R["lags"].index(L) for L in EVAL]; P4 = R["pred"][:, jev]; Y4 = R["Y"][:, jev]; te = np.flatnonzero(te_mask); trrows = np.flatnonzero(tr)
zl4 = test_scores(R, zl, st, tr, te_mask & elig)
mu_, sd_ = P4[tr].mean(0), P4[tr].std(0); ZP = (P4 - mu_) / sd_; A4 = np.full((len(R["g"]), K), -1, np.int64)
for c in np.unique(R["bcls"][te]):
    q = te[R["bcls"][te] == c]; ref = trrows[R["bcls"][trrows] == c]; _, ix = NearestNeighbors(n_neighbors=K).fit(ZP[ref]).kneighbors(ZP[q]); A4[q] = ref[ix]
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)


def make_nsc2(d, cfg_, p0):
    m = js.make_nsc(d, cfg_, p0)
    m.lell = torch.nn.Parameter(torch.tensor(np.log(60.0), dtype=torch.float32))
    m.lell2 = torch.nn.Parameter(torch.tensor(np.log(600.0), dtype=torch.float32)); m.lw2 = torch.nn.Parameter(torch.tensor(np.log(0.2 / 0.8), dtype=torch.float32))

    def kap(self, dist):
        w = torch.sigmoid(self.lw2)
        return (1 - w) * torch.exp(-dist / torch.exp(self.lell)) + w * torch.exp(-dist / torch.exp(self.lell2))
    m.kap = types.MethodType(kap, m)
    return m


def pset(mask, cap_seed):
    rw_ = np.flatnonzero(mask & np.isfinite(zl4).all(1)); pi_, pj_, dd_ = pairs(R, mask)
    if len(pi_) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, cap_seed]).choice(len(pi_), PAIR_CAP, replace=False)); pi_, pj_, dd_ = pi_[kk], pj_[kk], dd_[kk]
    ok = np.isfinite(zl4[pi_]).all(1) & np.isfinite(zl4[pj_]).all(1)
    return rw_, pi_[ok], pj_[ok], dd_[ok].astype(np.float32)


P_in, P_v3, P_all, P_te = pset(tr & (fl < 3), 99), pset(tr & (fl == 3), 98), pset(tr, 99), pset(te_mask & elig, 97)
models, info = {}, {}
for nm, mk in (("NSC", lambda: js.make_nsc(X.shape[1], cfg, fits["STR"])), ("NSC2", lambda: make_nsc2(X.shape[1], cfg, fits["STR"]))):
    h = jn.train(mk(), X, zt, *P_in, cfg, jn.STEPS_MAX, val=P_v3, seed=100 + i_n)
    m = mk(); jn.train(m, X, zt, *P_all, cfg, max(h["best_step"], 1), val=None, seed=100 + i_n); m.eval(); models[nm] = m
    ker = {k: float(torch.exp(getattr(m, k).detach())) for k in ("lell", "lell2") if hasattr(m, k)}
    if hasattr(m, "lw2"):
        ker["w2"] = float(torch.sigmoid(m.lw2.detach()))
    info[nm] = dict(fold3_nll=h["best_val"], step=h["best_step"], fold4_nll=jn.mean_nll(m, X, zt, *P_te), kernel=ker)
    print(f"{nm}: fold-3 NLL {h['best_val']:.5f} at step {h['best_step']} | fold-4 NLL {info[nm]['fold4_nll']:.5f} | kernel {ker}", flush=True)

# pair correlation on fold-4 pairs by distance: observed vs implied
pi, pj, dd = pairs(R, te_mask & elig); ok = np.isfinite(zl4[pi]).all(1) & np.isfinite(zl4[pj]).all(1); pi, pj, dd = pi[ok], pj[ok], dd[ok]
w_ = np.array(WTS[1:]); k48 = EVAL.index(48); imp = {nm: (np.full(len(pi), np.nan), np.full(len(pi), np.nan)) for nm in models}
order = np.argsort(R["g"][pi], kind="stable"); cuts = np.flatnonzero(np.diff(R["g"][pi][order])) + 1
with torch.no_grad():
    for blk in np.split(order, cuts):
        m_ = np.unique(np.r_[pi[blk], pj[blk]]); ix = {r: i for i, r in enumerate(m_)}; ii = np.array([ix[r] for r in pi[blk]]); jj = np.array([ix[r] for r in pj[blk]])
        dist = np.linalg.norm(R["xyz"][m_][:, None, :] - R["xyz"][m_][None, :, :], axis=-1)
        for nm, mdl in models.items():
            a, wl, psi = (t_.double().numpy() for t_ in mdl(X[torch.as_tensor(m_)])); kap = mdl.kap(torch.as_tensor(dist)).double().numpy(); n_, K_ = a.shape[0], a.shape[2]
            C = (a.reshape(4 * n_, K_) @ a.reshape(4 * n_, K_).T) * np.kron(kap, np.ones((4, 4))) + (wl.reshape(4 * n_, K_) @ wl.reshape(4 * n_, K_).T) * np.kron(np.eye(n_), np.ones((4, 4))) + np.diag(psi.reshape(-1))
            s_ = np.sqrt(np.diag(C)); imp[nm][0][blk] = (C / np.outer(s_, s_))[4 * ii + k48, 4 * jj + k48]
            Wm = np.kron(np.eye(n_), w_[None, :]); Cw = Wm @ C @ Wm.T; sw = np.sqrt(np.diag(Cw)); imp[nm][1][blk] = (Cw / np.outer(sw, sw))[ii, jj]
zw = (zl4[:, :] * w_).sum(1); obs48 = zl4[pi, k48] * zl4[pj, k48]; obsw = zw[pi] * zw[pj] / np.mean(zw[np.flatnonzero(te_mask & elig & np.isfinite(zl4).all(1))] ** 2)
print("pair correlation on fold-4 pairs (48 h: observed / NSC / NSC2 | workload: observed / NSC / NSC2)", flush=True)
for a_, b_ in ((0, 50), (50, 100), (100, 150), (150, 200), (200, 300)):
    k = (dd >= a_) & (dd < b_)
    print(f"    {a_:>3}-{b_:<3} km: {k.sum():6d} pairs | {obs48[k].mean():.3f} / {np.nanmean(imp['NSC'][0][k]):.3f} / {np.nanmean(imp['NSC2'][0][k]):.3f} | "
          f"{obsw[k].mean():.3f} / {np.nanmean(imp['NSC'][1][k]):.3f} / {np.nanmean(imp['NSC2'][1][k]):.3f}", flush=True)

pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te)); BINS = (5, 10, 15, 30, 10 ** 9); p, t = PRIMARY; out = dict(info=info)
for sd in (0, 1):
    E = {a: np.empty((len(te), MDRAW, 4), np.float32) for a in ("AN-IND", "AN-NSC", "AN-NSC2")}
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]
        U = ndtr(np.random.default_rng([SEED + sd, int(s) % (2 ** 31)]).standard_normal((len(m), MDRAW)))
        j = A4[m][np.arange(len(m))[:, None], np.minimum((U * K).astype(np.int64), K - 1)]; Yj = Y4[j]
        Ean = np.where(Yj <= 0, -P4[m][:, None, :] - 1e-3, Yj - P4[m][:, None, :]).astype(np.float32); E["AN-IND"][p_] = Ean; srt = np.sort(Ean, axis=1)
        for nm, mdl in models.items():
            rk = np.argsort(np.argsort(jn.latents(mdl, X, R, m, [SEED + sd, int(s) % (2 ** 31), 7]), axis=1), axis=1); E[f"AN-{nm}"][p_] = np.take_along_axis(srt, rk, axis=1)
    res = {}
    for L in (24, 48, "w"):
        rs = SEED + (7 if L == "w" else L); v, y, Sf, st0 = jd.target(R, E, pos, te, L)
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(rs)); bs = np.unique(r_storm); bi = np.searchsorted(bs, r_storm)
        TY = np.array([y[mm].sum() for mm in members]); T0 = np.maximum(np.array([st0[mm].sum() for mm in members]), 1.0); n = np.array([len(mm) for mm in members])
        TS = {}
        for a in E:
            S = Sf(a); TS[a] = np.array([S[mm].sum(0) for mm in members])
        TC, _, _ = jd.calibrate({"AN-IND": TS["AN-IND"]}, TY, r_storm, members, [SEED, 21, sd]); TS["AN-CONF"] = TC["AN-INDC"]
        cr = {a: crps(T, TY) for a, T in TS.items()}; rcn = {a: np.bincount(bi, c / T0, minlength=len(bs)) for a, c in cr.items()}; rcw = {a: np.bincount(bi, c, minlength=len(bs)) for a, c in cr.items()}
        cov = {a: cover(T, TY)[0] for a, T in TS.items()}; nb = np.digitize(n, BINS[1:-1])
        e = dict(regions=len(members), storms=len(bs),
                 gain_norm={f"{x}_vs_{y_}": boot_gain(rcn[x], rcn[y_], np.random.default_rng(rs + 2)) for x, y_ in (("AN-NSC2", "AN-NSC"), ("AN-NSC", "AN-IND"), ("AN-NSC2", "AN-IND"))},
                 gain_cost={f"{x}_vs_{y_}": boot_gain(rcw[x], rcw[y_], np.random.default_rng(rs + 3)) for x, y_ in (("AN-NSC2", "AN-NSC"), ("AN-NSC", "AN-IND"), ("AN-NSC2", "AN-IND"), ("AN-NSC2", "AN-CONF"))},
                 coverage_by_size={f"{BINS[q]}+" if q == len(BINS) - 2 else f"{BINS[q]}-{BINS[q + 1] - 1}": dict(regions=int((nb == q).sum()), cost_share=float(TY[nb == q].sum() / TY.sum()),
                                   **{a: float(c[nb == q].mean()) for a, c in cov.items()}) for q in range(len(BINS) - 1) if (nb == q).any()})
        if L == "w":
            storms = sorted(set(r_storm.tolist())); reg = {s: np.flatnonzero(r_storm == s) for s in storms}; orc = np.array([C_STAGE * TY[reg[s]].sum() for s in storms])
            absr = {a: np.array([realized(solve(T[reg[s]], p, t), TY[reg[s]], p, t) for s in storms]) - orc for a, T in TS.items()}
            e["pooled_regret"] = {a: float(r.sum() / orc.sum()) for a, r in absr.items()}; e["mean_relative_regret"] = {a: float((r / orc).mean()) for a, r in absr.items()}
            e["pooled_gain"] = {f"{x}_vs_{y_}": boot_gain(absr[x], absr[y_], SEED + 31) for x, y_ in (("AN-NSC2", "AN-NSC"), ("AN-NSC", "AN-IND"), ("AN-NSC2", "AN-IND"), ("AN-NSC2", "AN-CONF"))}
        res[str(L)] = e
        f = lambda g: f"{100 * g[0]:+.2f} [{100 * g[1]:+.2f}, {100 * g[2]:+.2f}]"  # noqa: E731
        print(f"seed {sd} | {L} ({len(members)} regions, {len(bs)} storms): normalized " + " | ".join(f"{c} {f(g)}" for c, g in e["gain_norm"].items())
              + "\n    cost-weighted " + " | ".join(f"{c} {f(g)}" for c, g in e["gain_cost"].items())
              + "\n    coverage by size " + " ; ".join(f"{k_} ({d_['regions']} reg, cost {d_['cost_share']:.2f}): IND {d_['AN-IND']:.2f} NSC {d_['AN-NSC']:.2f} NSC2 {d_['AN-NSC2']:.2f} CONF {d_['AN-CONF']:.2f}"
                                                  for k_, d_ in e["coverage_by_size"].items())
              + ("" if L != "w" else "\n    pooled regret " + " ".join(f"{a}:{x:.3f}" for a, x in e["pooled_regret"].items()) + " | per-storm " + " ".join(f"{a}:{x:.3f}" for a, x in e["mean_relative_regret"].items())
                 + " | pooled gains " + " | ".join(f"{c} {f(g)}" for c, g in e["pooled_gain"].items())), flush=True)
    out[str(sd)] = res
(Path(__file__).resolve().parents[2] / "results" / "v1" / "info_ceiling" / "tx27_two_scale.json").write_text(json.dumps(out, indent=1, default=float))
