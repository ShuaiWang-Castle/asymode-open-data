"""Post hoc PH34 (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict).
Marginal calibration by period and storm size: mean and variance of seed-0 county normal scores z and coverage of county 90%
intervals (|z| < 1.645), training out-of-fold rows against test rows, by the number of counties in the storm (<10, 10-49, >=50),
both origins and periods. z is computed exactly as in rt_ph33.py (training z: the correlogram's input; test z: against test draws).
Also a rough comparison for the >=50 class: implied DE (PH33) / var(test z in storms of >=50 counties) next to the test-refit DE (PH33).
  python rt_ph34.py [hindcast|daily] [J4|J11]   -> results/v1/info_ceiling/rt_ph34_{origin}_{split}.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.special import ndtri

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_ph3 as P3  # noqa: E402

E = P3.E
Z90 = 1.6448536269514722


def summarize(z, storm):
    ok = np.isfinite(z); z, storm = z[ok], storm[ok]
    _, inv, cnt = np.unique(storm, return_inverse=True, return_counts=True); size = cnt[inv]
    out = {}
    for name, m in (("all", np.ones(len(z), bool)), ("lt10", size < 10), ("10to49", (size >= 10) & (size < 50)), ("ge50", size >= 50)):
        zz = z[m]
        out[name] = dict(n=int(m.sum()), storms=int(len(np.unique(storm[m]))), mean=float(zz.mean()) if len(zz) else None,
                         var=float(zz.var()) if len(zz) else None, cov90=float((np.abs(zz) < Z90).mean()) if len(zz) else None)
    return out


def z_hindcast(sp):
    import scc
    import scc_ext as SX
    R, _ = SX.rows_b(sp, 0, False); stock = R["stock"]; J = [R["lags"].index(x) for x in SX.EVAL]
    fl = R["fold"]; Y4 = R["Y"][:, J]; TEST = SX.jh.TEST; g = R["g"]
    trc = np.flatnonzero((fl < TEST) & np.isfinite(Y4).all(1))
    A = scc.analog_sets(R, trc, fl < TEST, fold_excl=True); Arow = np.full((len(g), scc.K_AN), -1); Arow[trc] = A
    obs = scc.WTS[0] + (Y4 * np.array(scc.WTS[1:])).sum(1); rng = np.random.default_rng(SX.SEED + 9); zrows, zval = [], []
    for s in np.unique(g[trc]):
        rs_ = trc[g[trc] == s]; ks = scc.wfrac(Y4[scc.ind_draws(Arow[rs_], s, 0, len(rs_))]); y = obs[rs_]
        pit = (ks < y[:, None]).mean(1) + (ks == y[:, None]).mean(1) * rng.random(len(rs_))
        zrows.append(rs_); zval.append(ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW)))
    zr = np.concatenate(zrows); ztr = np.full(len(g), np.nan); ztr[zr] = np.concatenate(zval)
    A2, P4, Y4a = SX.jan.analog_sets(R)
    te = np.flatnonzero(fl == TEST); pos = np.full(len(g), -1); pos[te] = np.arange(len(te))
    use = np.unique(g[te]); te_u = te[np.isin(g[te], use)]; obs4 = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs4[te_u]).all(1)]
    yv = SX.WTS[0] * stock[v] + (obs4[v] * np.array(SX.WTS[1:])).sum(1)
    E0 = SX.jan.an_draws(R, A2, P4, Y4a, te, pos, 0, use); Xte = SX.wl_from(R, v, stock[v], E0[pos[v]], J)
    r2 = np.random.default_rng(SX.SEED + 93); pit = (Xte < yv[:, None]).mean(1) + (Xte == yv[:, None]).mean(1) * r2.random(len(yv))
    zte = np.full(len(g), np.nan); zte[v] = ndtri(np.clip(pit, 0.5 / SX.MDRAW, 1 - 0.5 / SX.MDRAW))
    return ztr, zte, np.asarray(g)


def z_daily(sp):
    import rt_c3 as RC
    R, _ = RC.load(); Zg = np.load(RC.GBM); P4 = Zg[f"{sp}_pred"]; fold = Zg[f"{sp}_fold"]; tr, te = RC.masks(R, sp)
    wobs = RC.WTS[0] + (np.clip(R[RC.RC].to_numpy(), 0, RC.RMAX) * RC.WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy(); trp, tep = np.flatnonzero(tr), np.flatnonzero(te)
    A_tr = RC.analogs(P4, tr, bcls, trp, fold, fold); A_te = RC.analogs(P4, tr, bcls, tep, np.full(len(R), -1), fold)
    X0 = RC.draws(A_tr, trp, sid, n, wobs, 0); z, _ = RC.pit_z(X0, y[trp], RC.SEED + 9)
    Xte = RC.draws(A_te, tep, sid, n, wobs, 0); zt_, _ = RC.pit_z(Xte, y[tep], RC.SEED + 93)
    ztr = np.full(len(R), np.nan); ztr[trp] = z; zte = np.full(len(R), np.nan); zte[tep] = zt_
    return ztr, zte, sid


def main():
    origin, sp = _ARGS[0], _ARGS[1]; t0 = time.time()
    ztr, zte, storm = z_hindcast(sp) if origin == "hindcast" else z_daily(sp)
    out = dict(design="notes/SCC_20261220_ZH.md PH34 (registered 2026-12-20 before running)", origin=origin, split=sp,
               train=summarize(ztr, storm), test=summarize(zte, storm))
    p33 = json.loads((E.RES / f"rt_ph33_{origin}_{sp}.json").read_text())
    imp = p33["variants"]["_implied_DE_per_class"][3]; orc = p33["decomposition"][3]["DE_orc"]; vte = out["test"]["ge50"]["var"]
    out["ge50_rough"] = dict(implied_DE=imp, test_var_z_ge50_storms=vte, implied_over_var=(imp / vte) if vte else None, test_refit_DE=orc,
                             modelled_DE_train=p33["decomposition"][3]["DE_train"])
    path = E.RES / f"rt_ph34_{origin}_{sp}.json"; path.write_text(json.dumps(out))
    print(origin, sp, f"done {time.time() - t0:.0f}s ->", path.name, flush=True)


if __name__ == "__main__":
    main()
