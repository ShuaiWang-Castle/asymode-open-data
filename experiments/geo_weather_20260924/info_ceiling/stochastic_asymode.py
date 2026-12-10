"""B0: AsymODE as the mean of a discrete failure-and-repair process (notes/STOCHASTIC_ASYMODE_SCOPE_20261209_ZH.md).
N_t = N_{t-1} - Binomial(N_{t-1}, r_t) + Poisson(u_t (1 - p_{t-1}) / s_i), p_t = min(s_i N_t, 1), s_i = cbar / customers_i.
Host rates u, r from v1_host_s0 (held-out). Counties independent (no storm field)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import kstest

from geo_evidence import fold_of_unit
from probe import FEAT, RES, load_static
from score_dose import collect

CBARS, M = (250, 500, 1000, 2000, 4000), 200
BINS = ((.01, .05), (.05, .10), (.10, .25), (.25, 1.01))


def simulate(u, r, y0, s, rng, kl=None, kb=None):
    """u, r [n, T]; y0, s [n] -> realisations [n, M, T]. B0r: repair probability r / ((1 + kl r p)(1 + kb_t)), kl [n], kb [n, T]."""
    n, T = u.shape
    lam0 = y0[:, None] / s[:, None]
    N = np.floor(lam0) + (rng.random((n, M)) < (lam0 - np.floor(lam0)))
    p = np.minimum(s[:, None] * N, 1.0); out = np.empty((n, M, T), np.float32)
    for t in range(T):
        rr = r[:, t:t + 1] if kl is None else r[:, t:t + 1] / ((1 + kl[:, None] * r[:, t:t + 1] * p) * (1 + kb[:, t:t + 1]))
        N = N - rng.binomial(N.astype(np.int64), np.clip(rr, 0, 1)) + rng.poisson(np.clip(u[:, t:t + 1] * (1 - p) / s[:, None], 0, 1e6))
        p = np.minimum(s[:, None] * N, 1.0); out[:, :, t] = p
    return out


def crps_ens(E, y):
    """E [n, M, T], y [n, T] -> CRPS [n, T]."""
    Es = np.sort(E, axis=1); Mn = E.shape[1]; j = np.arange(1, Mn + 1)[None, :, None]
    return np.abs(E - y[:, None, :]).mean(1) - ((2 * j - Mn - 1) * Es).sum(1) / Mn ** 2


def width_halflife(tr, mask):
    """tr [..., T] -> area/peak (h) and hours from peak to half of the peak excess; excess over the trajectory minimum."""
    x = np.where(mask, tr, np.nan); base = np.nanmin(x, -1, keepdims=True); ex = np.clip(x - base, 0, None)
    pk = np.nanmax(ex, -1); area = np.nansum(ex, -1); k = np.nanargmax(np.where(np.isnan(ex), -1, ex), -1)
    T = tr.shape[-1]; tt = np.arange(T)
    after = (tt >= k[..., None]) & (ex <= 0.5 * pk[..., None])
    hl = np.where(after.any(-1), np.argmax(after, -1) - k, np.nan)
    return np.where(pk > 0, area / np.where(pk > 0, pk, 1), np.nan), hl, np.nanmax(x, -1)


def main() -> None:
    import argparse
    from probe import ROOT, RUNS
    ap = argparse.ArgumentParser(); ap.add_argument("--burden", default=None, choices=["oracle"]); a = ap.parse_args()
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, sysv, peak = s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(y); cust = z["cust"].astype(float); y0 = z["y0"].astype(float); fold = fold_of_unit(n)
    P, U, R, _, _ = collect("v1_host_s0", n)
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}
    rng = np.random.default_rng(20261212)
    KL = KB = None
    if a.burden == "oracle":                     # B0r: observed ring burden (hour before each step) x RKF kappas of the unit's fold
        zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
        assert np.array_equal(zb["fips"].astype(str), z["fips"].astype(str))
        rings = zb["rings"][:, c0 - 1:c0 - 1 + 144, :].astype(float)                     # [n, 144, 3]
        kap = {k: json.loads((RUNS / "v1r48_rkf_s0" / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)}
        KL = np.array([kap[f]["rest_kappa_l"] for f in fold]); kbv = np.array([kap[f]["rest_kappa_b"] for f in fold])
        KB = np.einsum("ntk,nk->nt", np.nan_to_num(rings), kbv)
    crps = {c: np.zeros(n) for c in CBARS}; crps_h = (m * np.abs(P - y)).sum(1)
    rows, wid = [], {c: [] for c in CBARS}
    for q in systems:
        ii = idx[q]; mm = m[ii] > 0
        Dobs = (cust[ii][:, None] * y[ii] * m[ii]).sum(0) / cust[ii].sum()
        row = dict(system=q, regime=reg[ii[0]], fold=int(fold[ii[0]]), CH_obs=float(Dobs.sum()))
        for c in CBARS:
            sz = np.minimum(c / cust[ii], 1.0)
            E = simulate(U[ii], R[ii], y0[ii], sz, rng) if KL is None else simulate(U[ii], R[ii], y0[ii], sz, rng, KL[ii], KB[ii])
            crps[c][ii] = (m[ii] * crps_ens(E, y[ii])).sum(1)
            Ds = (cust[ii][:, None, None] * E * m[ii][:, None, :]).sum(0) / cust[ii].sum(); CH = Ds.sum(1)
            row[f"c{c}_pit"] = float(np.mean(CH < Dobs.sum()) + rng.uniform() * np.mean(CH == Dobs.sum()))
            for lev in (.5, .8, .95):
                lo_, hi_ = np.quantile(CH, [(1 - lev) / 2, (1 + lev) / 2]); row[f"c{c}_cov{int(lev * 100)}"] = bool(lo_ <= Dobs.sum() <= hi_)
            wd, hl, pk = width_halflife(E[:, :40], np.broadcast_to(mm[:, None, :], E[:, :40].shape))
            wid[c].append(np.stack([pk.ravel(), wd.ravel(), hl.ravel()], 1))
        rows.append(row)
    RG = pd.DataFrame(rows)
    # cross-fitted choice of cbar by county CRPS
    chosen, crps_f = {}, np.zeros(n)
    for k in range(1, 6):
        tr = fold != k
        tot = {c: float((w[tr] * crps[c][tr]).sum()) for c in CBARS}
        chosen[k] = min(tot, key=tot.get); crps_f[fold == k] = crps[chosen[k]][fold == k]
    by_reg = {}
    for q in systems:
        by_reg.setdefault(reg[idx[q][0]], []).append(q)
    draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
    gs = pd.DataFrame(dict(system=sysv, a=w * crps_f, b=w * crps_h)).groupby("system")[["a", "b"]].sum()
    pt = float(gs.a.sum() / gs.b.sum() - 1); bs = [float(gs.a.reindex(d).sum() / gs.b.reindex(d).sum() - 1) for d in draws]
    out = dict(chosen_cbar_by_fold=chosen, county_crps_vs_host=[pt, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
               county_crps_vs_host_by_cbar={c: float((w * crps[c]).sum() / (w * crps_h).sum() - 1) for c in CBARS}, width={}, storm_CH={})
    cat = np.where(peak >= .10, "severe", np.where(peak >= .02, "moderate", "quiet"))
    out["county_crps_by_category_vs_host"] = {c_: float((w * crps_f)[cat == c_].sum() / (w * crps_h)[cat == c_].sum() - 1) for c_ in ("quiet", "moderate", "severe")}
    for c in CBARS:
        A = np.concatenate(wid[c]); res = {}
        for lo, hi in BINS:
            f = (A[:, 0] >= lo) & (A[:, 0] < hi)
            res[f"{lo:.2f}-{hi:.2f}"] = dict(realisations=int(f.sum()), width_h=float(np.nanmedian(A[f, 1])) if f.any() else None, halflife_h=float(np.nanmedian(A[f, 2])) if f.any() else None)
        out["width"][c] = res
        out["storm_CH"][c] = dict(cov50=float(RG[f"c{c}_cov50"].mean()), cov80=float(RG[f"c{c}_cov80"].mean()), cov95=float(RG[f"c{c}_cov95"].mean()),
                                  pit_ks=float(kstest(RG[f"c{c}_pit"], "uniform").statistic), mean_pit=float(RG[f"c{c}_pit"].mean()))
    (RES / ("stochastic_asymode_b0.json" if a.burden is None else "stochastic_asymode_b0r.json")).write_text(json.dumps(out, indent=1, default=str) + "\n")
    print("chosen cbar by fold", chosen, "| county CRPS vs host (cross-fitted)", f"{100 * pt:+.1f}% [{100 * out['county_crps_vs_host'][1]:+.1f}, {100 * out['county_crps_vs_host'][2]:+.1f}]")
    print("county CRPS vs host by cbar", {c: f"{100 * v:+.1f}%" for c, v in out["county_crps_vs_host_by_cbar"].items()}, "| by category", {k_: f"{100 * v:+.1f}%" for k_, v in out["county_crps_by_category_vs_host"].items()})
    for c in CBARS:
        print(f"cbar {c}: width/half-life by simulated peak", {b: (f"{x['width_h']:.1f}h/{x['halflife_h']:.0f}h n{x['realisations']}" if x["width_h"] is not None else "-") for b, x in out["width"][c].items()},
              "| storm CH cov50/80/95", f"{out['storm_CH'][c]['cov50']:.2f}/{out['storm_CH'][c]['cov80']:.2f}/{out['storm_CH'][c]['cov95']:.2f}", f"mean PIT {out['storm_CH'][c]['mean_pit']:.2f}")


if __name__ == "__main__":
    main()
