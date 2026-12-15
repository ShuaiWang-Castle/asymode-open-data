"""Exploratory, training period only (TX16; rows, folds, protocol and draws as TX15 cal_mix.py). TX14/TX15: calendar-clock variants fit
the pairs better but leave the regional workload unchanged and the regional 48 h CRPS about 1% worse; on fold 4 every arm's regional
90% intervals cover only 0.69 (48 h) / 0.76 (workload). Which side do the regional misses fall on, and are the county marginals the
cause? (i) regional and county PIT tails (below 0.05 = faster than the scenarios, above 0.95 = slower) for IND and NSC at 24 h, 48 h
and on the workload, both scenario seeds; (ii) tail asymmetry of the dependence on the training pairs (same storm, within 150 km,
origins less than 6 h apart): P(z_j > q | z_i > q) against P(z_j < -q | z_i < -q), equal under any Gaussian copula."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import torch
import joint_holdout as jh
import joint_nfc as jn
from cal_lib import cov_full, draw, make, test_scores, train_t
from cohort_kernel import data
from joint_decision import TPTS, WTS
from joint_endog_nfc import rows_b
from joint_field import pairs, regions
from joint_gap import EVAL, MDRAW, SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
D = data(0, False)[0]
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zl4 = test_scores(R, zl, st, tr, te_mask & elig); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)

# (ii) tail asymmetry on the training pairs
pi, pj, dd = pairs(R, tr); ok = np.isfinite(zl[pi]).all(1) & np.isfinite(zl[pj]).all(1) & (dd < 150) & (np.abs(tabs[pj] - tabs[pi]) < 6)
pi, pj = pi[ok], pj[ok]; gs = R["g"][pi]; us = np.unique(gs); rng = np.random.default_rng(SEED + 5)
boot = [np.flatnonzero(np.isin(gs, us[rng.integers(0, len(us), len(us))])) for _ in range(0)]
print(f"(ii) training pairs within 150 km, origins < 6 h apart: {len(pi)} in {len(us)} storms (positive score = slower than predicted)", flush=True)
for k, L in enumerate(EVAL):
    zi, zj = zl[pi, k], zl[pj, k]; cells = []
    for q in (0.0, 0.67, 1.28):
        up = ((zi > q) & (zj > q)).sum() / max((zi > q).sum(), 1); lo = ((zi < -q) & (zj < -q)).sum() / max((zi < -q).sum(), 1)
        a = pd.DataFrame(dict(g=gs, u=(zi > q) & (zj > q), ui=zi > q, l=(zi < -q) & (zj < -q), li=zi < -q)).groupby("g").sum()
        bs = []
        for _ in range(300):
            s_ = a.iloc[rng.integers(0, len(a), len(a))].sum(); bs.append(s_.u / max(s_.ui, 1) - s_.l / max(s_.li, 1))
        cells.append(f"q {q}: slow {up:.3f} / fast {lo:.3f} (diff {up - lo:+.3f} [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}])")
    print(f"  {L} h: corr {np.corrcoef(zi, zj)[0, 1]:.3f} | " + " | ".join(cells), flush=True)

# (i) PIT tails on fold 4
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
nsc = make("NSC", X.shape[1], cfg, fits["STR"]); rw = np.flatnonzero(tr & np.isfinite(zl4).all(1)); qi, qj, qd = pairs(R, tr)
if len(qi) > PAIR_CAP:
    kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(qi), PAIR_CAP, replace=False)); qi, qj, qd = qi[kk], qj[kk], qd[kk]
qok = np.isfinite(zl4[qi]).all(1) & np.isfinite(zl4[qj]).all(1); qi, qj, qd = qi[qok], qj[qok], qd[qok]
train_t(nsc, X, zt, rw, qi, qj, qd.astype(np.float32), (tabs[qj] - tabs[qi]).astype(np.float32), cfg, 100, val=None, seed=100 + i_n); nsc.eval()
te = np.flatnonzero(fl == jh.TEST)


def pit(S, y):
    return (S < y[:, None]).mean(1) + 0.5 * (S == y[:, None]).mean(1)


for sd in (0, 1):
    E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); E = {"IND": E["IND"], "NSC": np.empty_like(E["IND"])}
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1)
        E["NSC"][p_] = np.take_along_axis(srt, np.argsort(np.argsort(draw(cov_full(nsc, X, R, m, tabs), [SEED + sd, int(s) % (2 ** 31), 7]), axis=1), axis=1), axis=1)
    for L in (24, 48, "w"):
        if L == "w":
            J = [R["lags"].index(x) for x in TPTS]; obs = R["Y"][:, J] * R["stock"][:, None]; v = te[np.isfinite(obs[te]).all(1)]
            y = WTS[0] * R["stock"][v] + (obs[v] * np.array(WTS[1:])).sum(1)
            Sf = lambda a: WTS[0] * R["stock"][v][:, None] + sum(w * np.clip(R["pred"][v, j][:, None] + E[a][pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]  # noqa: E731
                                                                for k, (w, j) in enumerate(zip(WTS[1:], J)))
        else:
            k = EVAL.index(L); j = R["lags"].index(L); obs = R["Y"][:, j] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]
            Sf = lambda a: np.clip(R["pred"][v, j][:, None] + E[a][pos[v], :, k].astype(np.float64), 0, 1.5) * R["stock"][v][:, None]  # noqa: E731
        members, r_storm, _, _ = regions(R, v, np.random.default_rng(SEED + (L if L != "w" else 7)))
        inreg = np.unique(np.concatenate(members)); pc = pit(Sf("IND")[inreg], y[inreg])
        line = [f"county PIT (region members, n {len(inreg)}): <0.05 {np.mean(pc < 0.05):.3f} >0.95 {np.mean(pc > 0.95):.3f} | median PIT {np.median(pc):.3f}"]
        for a in ("IND", "NSC"):
            S = Sf(a); TS = np.array([S[mm].sum(0) for mm in members]); TY = np.array([y[mm].sum() for mm in members]); pr = pit(TS, TY)
            nst = len(np.unique(r_storm[(pr < 0.05) | (pr > 0.95)]))
            line.append(f"{a} regional PIT (n {len(pr)}): <0.05 {np.mean(pr < 0.05):.3f} >0.95 {np.mean(pr > 0.95):.3f} (misses in {nst} storms)")
        print(f"seed {sd} | {L}: " + " | ".join(line), flush=True)
