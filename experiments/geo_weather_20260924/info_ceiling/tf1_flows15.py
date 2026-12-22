"""Two-flow check 1 (notes/TWO_FLOW_VALIDATION_SCOPE_20261221_ZH.md): the damage and restoration flows of trained models
against the up and down moves of the 15-minute outage records, public panel D, +48 h origin, first 48 h.

Visible flows of an hour are the 15-minute increments split by sign, weighted 1-2-3-4-3-2-1 (over 4) so that visible damage
minus visible restoration equals the change of the hourly mean stock exactly. Moves that cancel inside 15 minutes stay
invisible, so both are lower bounds of the true flows.

usage: python tf1_flows15.py smoke | run
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from post_onset import boot_setup, ratio_ci
from probe import RES, ROOT, load_static

RUNS = ROOT / "runs" / "geo_weather_20260924"
D, H = 48, 48
TRI = np.array([1, 2, 3, 4, 3, 2, 1]) / 4.0
MSE3 = [f"v1r48_rkf_s{s}" for s in (0, 1, 2)]
ARMS = MSE3 + ["v1r48_rkuf_s2", "v1r48_rkpf_s1", "v1r48_rkpf_s2", "v1r48_hostf_s0", "v1r48_hostf_s1", "v1r48_hostf_s2",
               "v1r48_rkm_s0", "v1r48_rkm_s1", "v1r48_rkm_s2"]


def load(t0, t1):
    """All rows of the slots, with an empty count kept as missing (the panel's rule: no row = 0, an empty row = no report)."""
    parts = [pd.read_parquet(ROOT / "data" / "interim" / f"eaglei_outages_{yy}.parquet", columns=["fips", "ts", "customers_out"],
                             filters=[("ts", ">=", t0), ("ts", "<", t1)]) for yy in sorted({t0.year, (t1 - pd.Timedelta(minutes=1)).year})]
    df = pd.concat(parts, ignore_index=True); df = df[(df.ts >= t0) & (df.ts < t1)].copy()
    df["fips"] = df.fips.astype(str).str.zfill(5)
    return df


def deglitch(c):
    """A slot below half of both neighbours is a dropped map read: replaced by the mean of the two."""
    lo = np.minimum(c[:-2], c[2:]); bad = np.flatnonzero(c[1:-1] < .5 * lo) + 1
    c = c.copy(); c[bad] = .5 * (c[bad - 1] + c[bad + 1])
    return c, len(bad)


def visible(c):
    """[4 (H + 1)] slots -> hourly mean stock [H + 1], visible damage and restoration [H]."""
    h = c.reshape(-1, 4).mean(1); d = np.diff(c)                     # d[j] = c[j + 1] - c[j]
    A, R = np.zeros(H), np.zeros(H)
    for t in range(1, H + 1):                                        # increments (t - 1, 2) .. (t, 4)
        w = d[4 * (t - 1): 4 * (t - 1) + 7]
        A[t - 1] = TRI @ np.maximum(w, 0); R[t - 1] = TRI @ np.maximum(-w, 0)
    return h, A, R


def build(limit=None):
    z = np.load(ROOT / "data" / "interim" / "panel_v1" / "features_v1D.npz", allow_pickle=False)
    fips, sysv, cust = z["fips"].astype(str), z["system"].astype(str), z["cust"].astype(float)
    origin = pd.to_datetime(z["origin"].astype(str)); y, obs = z["y_full"].astype(float), z["obs_full"].astype(bool)
    n = len(fips); out = {k: np.full((n, H), np.nan) for k in ("A", "R", "Araw", "Rraw", "h")}
    h0 = np.full(n, np.nan); glitch = np.zeros(n, int); gap = np.zeros(n, int)
    for q in np.unique(sysv)[:limit]:
        ii = np.where(sysv == q)[0]; o = origin[ii[0]] + pd.Timedelta(hours=D)
        t0, t1 = o - pd.Timedelta(hours=1), o + pd.Timedelta(hours=H); nq = 4 * (H + 1)
        df = load(t0, t1); qi = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        v = df.customers_out.to_numpy(float); valid = np.bincount(qi[v > 0], minlength=nq)[:nq] >= 5   # collection ran (panel rule)
        keep = df.fips.isin(set(fips[ii])).to_numpy()
        g = pd.DataFrame({"f": df.fips.to_numpy()[keep], "q": qi[keep], "v": v[keep]}).set_index(["f", "q"]).v
        have = set(g.index.get_level_values(0))
        for i in ii:
            s = np.zeros(nq)
            if fips[i] in have:
                x = g.loc[fips[i]]; s[x.index.to_numpy()] = x.to_numpy()
            s[~valid] = np.nan; good = np.isfinite(s); gap[i] = int((~good).sum())
            if gap[i] > nq // 4:
                continue
            last = np.maximum.accumulate(np.where(good, np.arange(nq), -1)); last[last < 0] = np.flatnonzero(good)[0]   # a missing report holds the last one
            s = s[last] / max(cust[i], 1.0)
            c, glitch[i] = deglitch(s)
            hh, out["A"][i], out["R"][i] = visible(c); hr, out["Araw"][i], out["Rraw"][i] = visible(s)
            out["h"][i] = hr[1:]; h0[i] = hr[0]
            assert np.abs((out["Araw"][i] - out["Rraw"][i]) - np.diff(hr)).max() < 1e-9 and np.abs((out["A"][i] - out["R"][i]) - np.diff(hh)).max() < 1e-9
    return dict(out, h0=h0, glitch=glitch, gap=gap, y=y[:, 72 + D:72 + D + H], obs=obs[:, 72 + D:72 + D + H], y0=y[:, 71 + D], ok0=obs[:, 71 + D])


def model(label, n):
    """Held-out P and damage rate -> damage flow, restoration flow and the net-change split of the same path."""
    P, u = np.full((n, H), np.nan), np.full((n, H), np.nan)
    for k in range(1, 6):
        z = np.load(RUNS / label / f"fold{k:02d}" / "outer.npz"); P[z["idx"]] = z["P"][:, :H]; u[z["idx"]] = z["u"][:, :H]
    return P, u


def flows(P, u, y0):
    prev = np.concatenate([y0[:, None], P[:, :-1]], 1); dam = u * (1 - prev); res = prev + dam - P; dp = P - prev
    return dam, res, np.maximum(dp, 0), np.maximum(-dp, 0)


def main(stage):
    s = load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str); n = len(w)
    T = build(2 if stage == "smoke" else None)
    y0 = np.where(T["ok0"], T["y0"], np.nan)
    done = np.isfinite(T["A"]).all(1)
    dif = np.abs(T["h"] - T["y"])[done & T["obs"].all(1) & (T["gap"] == 0)]
    print(f"units with 15-min series {done.sum()}, with a missing report {(T['gap'][done] > 0).sum()}; no missing report: hourly mean vs panel stock: max diff {np.nanmax(dif):.2e}, share above 1e-6 {np.mean(dif > 1e-6):.4f}", flush=True)
    M = {}
    for lab in ARMS[:1] if stage == "smoke" else ARMS:
        P, u = model(lab, n); dam, res, up, dn = flows(P, u, np.nan_to_num(y0)); M[lab] = (dam, res, up, dn, P)
        ok = np.isfinite(P).all(1)
        print(lab, "held-out units", ok.sum(), "min restoration flow", f"{np.nanmin(res):.2e}", flush=True)
    if stage == "smoke":
        print("smoke done: identities hold, no reading printed"); return
    out_ = done & (T["obs"].sum(1) >= 40) & (np.nan_to_num(y0) >= .01) & np.isfinite(M[ARMS[0]][4]).all(1)
    keys, g, counts = boot_setup(reg, fam)
    SA, SR, SAr, SRr = T["A"].sum(1), T["R"].sum(1), T["Araw"].sum(1), T["Rraw"].sum(1)
    e = {lab: dict(D=np.abs(m[0].sum(1) - SA), F=np.abs(m[1].sum(1) - SR), nD=np.abs(m[2].sum(1) - SA), nF=np.abs(m[3].sum(1) - SR),
                   hD=np.abs(m[0] - T["A"]).mean(1), hF=np.abs(m[1] - T["R"]).mean(1), nhD=np.abs(m[2] - T["A"]).mean(1), nhF=np.abs(m[3] - T["R"]).mean(1),
                   rD=np.abs(m[0].sum(1) - SAr), rF=np.abs(m[1].sum(1) - SRr), nrD=np.abs(m[2].sum(1) - SAr), nrF=np.abs(m[3].sum(1) - SRr))
         for lab, m in M.items()}
    avg = lambda labs, k: np.mean([e[l][k] for l in labs], 0)  # noqa: E731
    gain = lambda a, b, sub=out_: ratio_ci(np.nan_to_num(a), np.nan_to_num(b), sub, w, keys, g, counts)  # noqa: E731
    R = dict(n_units=int(out_.sum()), n_families=len(set(zip(reg[out_], fam[out_]))), glitch_share=float((T["glitch"][out_] > 0).mean()))
    R["a_primary"] = {f: gain(avg(MSE3, f), avg(MSE3, "n" + f)) for f in ("D", "F")}
    R["a_pass"] = bool(all(v[1] > 0 for v in R["a_primary"].values()))
    R["a_per_seed"] = {l: {f: gain(e[l][f], e[l]["n" + f]) for f in ("D", "F")} for l in MSE3}
    both = lambda labs: avg(labs, "D") + avg(labs, "F")  # noqa: E731
    R["b_restoration_vs_damage_side_s2"] = {**{f: gain(e["v1r48_rkf_s2"][f], e["v1r48_rkuf_s2"][f]) for f in ("D", "F")}, "both": gain(both(["v1r48_rkf_s2"]), both(["v1r48_rkuf_s2"]))}
    R["c_real_vs_permuted_burden_s12"] = {**{f: gain(avg(MSE3[1:], f), avg(["v1r48_rkpf_s1", "v1r48_rkpf_s2"], f)) for f in ("D", "F")},
                                         "both": gain(both(MSE3[1:]), both(["v1r48_rkpf_s1", "v1r48_rkpf_s2"]))}
    # d: one restoration rate from net declines of the training folds only
    rho = np.full(n, np.nan); yy = np.concatenate([np.nan_to_num(y0)[:, None], T["y"]], 1)
    for k in range(1, 6):
        idx = np.load(RUNS / MSE3[0] / f"fold{k:02d}" / "outer.npz")["idx"]; tr = np.ones(n, bool); tr[idx] = False
        a, b = yy[tr, :-1], yy[tr, 1:]; sel = np.isfinite(a) & np.isfinite(b) & (a >= .01) & (b < a); rho[idx] = np.median(((a - b) / np.where(a > 0, a, 1))[sel])
    cst = {}
    for l in MSE3:
        P = M[l][4]; prev = np.concatenate([np.nan_to_num(y0)[:, None], P[:, :-1]], 1); f_ = np.maximum(rho[:, None] * prev, prev - P); a_ = P - prev + f_
        cst[l] = (np.abs(a_.sum(1) - SA), np.abs(f_.sum(1) - SR))
    R["d_vs_constant_rate"] = {f: gain(avg(MSE3, f), np.mean([cst[l][j] for l in MSE3], 0)) for j, f in enumerate(("D", "F"))}; R["d_rho"] = float(np.nanmedian(rho))
    # descriptive
    wt = lambda v, sub: float(np.average(v[sub], weights=w[sub]))  # noqa: E731
    R["totals"] = {"visible": dict(D=wt(SA, out_), F=wt(SR, out_)), **{l: dict(D=wt(m[0].sum(1), out_), F=wt(m[1].sum(1), out_), netD=wt(m[2].sum(1), out_), netF=wt(m[3].sum(1), out_)) for l, m in M.items()}}
    R["hourly_mae_gain"] = {f: gain(avg(MSE3, "h" + f), avg(MSE3, "nh" + f)) for f in ("D", "F")}
    R["raw_series_gain"] = {f: gain(avg(MSE3, "r" + f), avg(MSE3, "nr" + f)) for f in ("D", "F")}
    med = [f"v1r48_rkm_s{q}" for q in (0, 1, 2)]; R["median_trained_gain"] = {f: gain(avg(med, f), avg(med, "n" + f)) for f in ("D", "F")}
    R["mean_error"] = {l: {k: wt(v, out_) for k, v in e[l].items() if k in ("D", "F", "nD", "nF")} for l in e}
    churn = np.minimum(T["A"], T["R"]).sum(1); mch = np.mean([np.minimum(M[l][0], M[l][1]).sum(1) for l in MSE3], 0); lev = np.mean([M[l][4].sum(1) for l in MSE3], 0)
    rk = lambda a, b: float(pd.Series(a[out_]).corr(pd.Series(b[out_]), method="spearman"))  # noqa: E731
    R["spearman_overlap"] = dict(model_vs_visible=rk(mch, churn), stock_vs_visible=rk(lev, churn))
    R["overlap_totals"] = dict(model=wt(mch, out_), visible=wt(churn, out_))
    R["by_regime"] = {r: {**{f: gain(avg(MSE3, f), avg(MSE3, "n" + f), out_ & (reg == r)) for f in ("D", "F")}, "n": int((out_ & (reg == r)).sum())} for r in sorted(set(reg[out_]))}
    un = np.ones(n); R["unweighted"] = {f: ratio_ci(avg(MSE3, f), avg(MSE3, "n" + f), out_, un, keys, g, counts) for f in ("D", "F")}
    (RES / "tf1_flows15.json").write_text(json.dumps(R, indent=1) + "\n")
    f3 = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    print("units", R["n_units"], "families", R["n_families"], "with a dropped read", round(R["glitch_share"], 3))
    for k in ("a_primary", "b_restoration_vs_damage_side_s2", "c_real_vs_permuted_burden_s12", "d_vs_constant_rate", "hourly_mae_gain", "raw_series_gain", "median_trained_gain", "unweighted"):
        print(k, {f: f3(v) for f, v in R[k].items()})
    print("PASS" if R["a_pass"] else "FAIL", json.dumps(R["totals"]["visible"]), json.dumps({l: R["totals"][l] for l in MSE3}))
    print(R["spearman_overlap"], R["overlap_totals"], "rho", R["d_rho"]); print({r: {f: f3(v[f]) for f in ("D", "F")} | {"n": v["n"]} for r, v in R["by_regime"].items()})


if __name__ == "__main__":
    main(sys.argv[1])
