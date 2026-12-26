"""Data mining (exploratory, UKPN development years only): customers switched back before the job ends also wait for field staff. What does that change?

  wait     time to restoration by the load of the area (open jobs of the storm-hit type / usual), for customers switched back before the job ends and for
           those who wait for the repair; slope on log load within area, equipment and hour of the day, errors by area-week
  replay   the closed-loop replay of dm_levers.py (pools) with three readings of the switching step: as recorded (only the repair step gains from crews),
           with its own measured slowdown, or in proportion to the repair
  line     hours out per customer = tau (1 + rise x size) over area-storms (loaded hours joined over gaps of a day), size = faults / usual open faults or
           peak load; the crew value read off it, area-storms resampled

usage: python dm_switch.py

Corrected on 2026-12-26: setup() had stripped the leading zeros of the equipment codes, which merged 01 (63% weather faults) with 1 (1%), 03 with 3 and 09 with 9;
that added 5,000 faults to the storm-hit equipment and made the usual backlog of one area 2 and not 1, against the unit of the speed curve. The registered
tests (tf3_blind.py, uk_edge.py) and the curves (dm_crews.py) had always used the codes as they stand.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

from dm_levers import replay
from probe import RES
from tf2_ukpn import AGE_MAX, DEV, LOAD, WEATHER, grid, load

BINS = [0, 2, 5, 10, 30, 100, 1e4]; MS = (1.25, 1.5, 2.0)


def setup():
    j, wx = load(DEV); G = grid(j, wx); T = G["T"] + 24 * 40; area = G["area"][G["a"]]; st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); sh = ((st.e - st.s).dt.total_seconds() / 3600).to_numpy(); sn = st.n.to_numpy(float); wea = j.cause.isin(WEATHER).to_numpy(); mei = j.mei.astype(str)
    r = pd.Series(wea).groupby(mei.to_numpy()).mean(); nj = mei.value_counts(); hit = mei.isin([k for k in r.index if r[k] >= .15 and nj[k] >= 200]).to_numpy(); P = []
    for a in np.unique(area):
        q = np.flatnonzero((area == a) & hit); s, e = G["hs"][q], np.minimum(G["he"][q], G["hs"][q] + 24 * 30); d = np.zeros(T + 1); u, v = np.floor(s).astype(int) + 1, np.minimum(np.ceil(e).astype(int), np.floor(s).astype(int) + 1 + AGE_MAX); g = v > u; np.add.at(d, u[g], 1); np.add.at(d, v[g], -1); N = np.cumsum(d)[:T]; ref = max(np.median(N[:G["T"]]), 1); P.append((q, s, e, N / ref, ref, str(a)))
    return dict(j=j, G=G, T=T, area=area, sj=sj, sh=sh, sn=sn, wea=wea, mei=mei.to_numpy(), hit=hit, P=P)


def wait(X):
    G, sj, sh = X["G"], X["sj"], X["sh"]; L0 = np.full(len(X["j"]), np.nan)
    for q, s, e, L, ref, a in X["P"]: L0[q] = L[np.minimum(np.floor(s).astype(int) + 1, X["T"] - 1)]
    H = G["he"] - G["hs"]; D = pd.DataFrame(dict(job=sj, h=sh, n=X["sn"], last=sh >= .98 * H[sj], load=L0[sj], area=X["area"][sj], mei=X["mei"][sj], hod=(np.floor(G["hs"]) % 24)[sj], week=(G["hs"] // 168).astype(int)[sj])); D = D[D.load.notna() & (D.h > 0) & (D.n > 0)]; out = {}
    for nm, m in (("switching", ~D["last"]), ("repair", D["last"])):
        S = D[m]; k = pd.cut(S.load, BINS, right=False); g = S.assign(nh=S.n * S.h).groupby(k, observed=True); tab = dict(load=np.average(S.load, weights=S.n).item(), bins=[dict(load=str(i), mean_load=float(np.exp(np.log(np.maximum(x.load, .1)).mean())), stages=len(x), mean_hours=float(x.nh.sum() / x.n.sum()), customer_hours=float(x.nh.sum())) for i, x in g])
        x = S[S.load >= 1]; F = pd.concat([np.log(x.load).rename("load"), pd.get_dummies(x.area, drop_first=True, prefix="a"), pd.get_dummies(x.mei.where(x.mei.map(x.mei.value_counts()) > 100, "other"), drop_first=True, prefix="k"), pd.get_dummies((x.hod // 3).astype(int), drop_first=True, prefix="h")], axis=1).astype(float); f = sm.OLS(np.log(x.h.clip(lower=.05)), sm.add_constant(F)).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(x.area.astype(str) + x.week.astype(str))[0])); tab["slope"] = [float(f.params["load"]), *map(float, f.conf_int().loc["load"])]; out[nm] = tab
        print(nm + ": mean hours by load " + " | ".join(f"{b['load']} {b['mean_hours']:.2f}" for b in tab["bins"]) + "; 1%% more load, %.2f%% longer [%.2f, %.2f]" % tuple(tab["slope"]))
    s = (D.n * D.h)[D.load >= 2]; out["switching share of loaded customer-hours"] = float(s[~D["last"][D.load >= 2]].sum() / s.sum()); print(f"switching steps hold {out['switching share of loaded customer-hours']:.0%} of the loaded customer-hours"); return out


def replays(X, slope):
    C = json.loads((RES / "dm_crews_shape.json").read_text())["all jobs, storm-hit type, bins"]; x = np.log([1.0] + [b["load"] for b in C]); y = np.minimum.accumulate(np.log([1.0] + [b["speed"][0] for b in C])); v = lambda l: np.exp(np.interp(np.log(np.maximum(l, 1e-3)), x, y)); sw = lambda l: np.maximum(l, 1.0) ** slope; G, T, sj, sh, sn, wea = X["G"], X["T"], X["sj"], X["sh"], X["sn"], X["wea"]  # noqa: E731
    big = np.zeros(len(X["j"]), bool)
    for q, s, e, L, ref, a in X["P"]: big[q] = np.maximum(L[np.floor(s).astype(int)], L[np.minimum(np.floor(s).astype(int) + 1, T - 1)]) >= LOAD
    H0 = G["he"] - G["hs"]; last = sh >= .98 * H0[sj]; bs = big[sj]
    def run(m, h=0.0):
        E = H0.copy(); F = np.ones(len(H0)); wt = np.where(wea, 1 - h, 1.0)
        for q, s, e, L, ref, a in X["P"]:
            V = np.r_[0, np.cumsum(v(L))]; g = np.arange(T + 1); w = np.interp(e, g, V) - np.interp(s, g, V); mt = np.where(L >= LOAD, m, 1.0); end, L1, _ = replay(s, w, wt[q], T, ref, v, mt); E[q] = np.where(np.isnan(end), e, end) - s; i = np.minimum(np.floor(s).astype(int) + 1, T - 1); F[q] = sw(L1[i] / mt[i]) / sw(L[i])
        k = E / np.maximum(H0, 1e-9); top = np.maximum(E[sj], 0); ws = (wt[sj] * sn)[bs]; R = {"switching as recorded": np.minimum(sh, top), "switching by its own slowdown": np.minimum(sh * F[sj], top), "switching in proportion": sh * k[sj]}; return {a: np.array([(ws * (z := np.where(last, sh * k[sj], u)[bs])).sum(), (ws * (z > 24)).sum(), (ws * (z > 48)).sum()]) for a, u in R.items()}
    b = run(1.0); out = {}
    for tag, m, h in (*((f"crews x {m}", m, 0.0) for m in MS), ("weather faults - 10%", 1.0, .1), ("weather faults - 20%", 1.0, .2)):
        r = run(m, h); out[tag] = {k: (1 - r[k] / b[k]).tolist() for k in r}
        print(f"{tag}: customer-hours saved " + " | ".join(f"{k} {100 * u[0]:.1f}% (out > 24 h {100 * u[1]:.0f}%, > 48 h {100 * u[2]:.0f}%)" for k, u in out[tag].items()), flush=True)
    return out


def rise(S, n, y, g):
    k = g.max() + 1
    def f(v): m = n * (1 + np.exp(v[0]) * S); mu = m * (np.bincount(g, y, k) / np.bincount(g, m, k))[g]; return float((mu - y * np.log(mu)).sum() / y.sum())
    return float(np.exp(min((minimize(f, [s], method="Nelder-Mead") for s in (-8, -5, -2, 1)), key=lambda r: r.fun).x[0]))


def line(X):
    G, sj, R = X["G"], X["sj"], []; W, C = np.bincount(sj, X["sh"] * X["sn"], len(X["j"])), np.bincount(sj, X["sn"], len(X["j"]))
    for q, s, e, L, ref, a in X["P"]:
        on = np.flatnonzero(L[:G["T"]] >= LOAD); cut = np.r_[0, np.flatnonzero(np.diff(on) > 24) + 1, len(on)]
        for i in range(len(cut) - 1 if len(on) else 0):          # one area has a single fault on storm-hit equipment
            h0, h1 = on[cut[i]] - 6, on[cut[i + 1] - 1]; k = q[(s >= h0) & (s <= h1)]
            if len(k) >= 5: R.append(dict(area=a, faults=len(k) / ref, peak=L[max(h0, 0):h1 + 1].max(), n=C[k].sum(), W=W[k].sum()))
    E = pd.DataFrame(R); g = np.unique(E.area, return_inverse=True)[1]; n, y = E.n.to_numpy(float), E.W.to_numpy(float); rng = np.random.default_rng(0); out = dict(area_storms=len(E), share_of_the_three_largest=float(E.W.nlargest(3).sum() / E.W.sum()))
    def share(S, i): k = rise(S[i], n[i], y[i], g[i]); m = n[i] * (1 + k * S[i]); mu = m * (np.bincount(g[i], y[i]) / np.bincount(g[i], m))[g[i]]; return float((mu * k * S[i] / (1 + k * S[i])).sum() / mu.sum())
    for nm in ("faults", "peak"):
        S = E[nm].to_numpy(float); w = share(S, np.arange(len(E))); B = []
        while len(B) < 300:
            i = rng.integers(0, len(E), len(E))
            if len(np.unique(g[i])) == g.max() + 1: B.append(share(S, i))
        lo, hi = np.quantile(B, [.05, .95]); out[nm] = dict(waiting_share=[w, float(lo), float(hi)], saves={str(m): [z * (1 - 1 / m) for z in (w, float(lo), float(hi))] for m in MS}); print(f"line, size = {nm}: waiting share {w:.0%} [{lo:.0%}, {hi:.0%}]; crews x 1.25 / 1.5 / 2 save " + " / ".join(f"{100 * u[0]:.0f} [{100 * u[1]:.0f}, {100 * u[2]:.0f}]" for u in out[nm]["saves"].values()) + "%")
    return out


if __name__ == "__main__":
    X = setup(); A = wait(X); B = replays(X, A["switching"]["slope"][0]); C = line(X); (RES / "dm_switch.json").write_text(json.dumps(dict(wait=A, replay=B, line=C), indent=1) + "\n")
