"""Data mining (exploratory, UKPN development years only): how much of the UK replay's crew value is bad weather and not a queue?

dm_switch.py repairs the recorded storms again and lets the repair speed depend on the backlog alone. If wind slows repairs in the same hours, that curve is too
steep and crews are overvalued. Here the speed is (curve in the backlog) x (factor of the weather now): both are fitted together, extra crews change the first and
leave the second as it was. Weather now = new weather-caused faults of the area within c hours before and after, over their mean.

Two samples for the curve: all faults on storm-hit equipment, or only those that the weather did not cause. A weather fault starts in bad weather by definition,
so for the first sample backlog and weather now are tied together; the second has no such link.

The saving is also split: in the two area-storms with most faults (both February 2022, as in dm_line_control.py), and in all others.

usage: python dm_replay_weather.py
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm

from dm_crews import setup as jobs, trim
from dm_line_control import storms
from dm_switch import MS, setup
from probe import RES
from tf2_ukpn import AGE_MAX, LOAD, ci, ppml

EDGES = [1.5, 3, 6, 12, 24, 48, 96]


def replay(s, w, wt, T, med, v, m, g):
    """dm_levers.replay with a factor g[t] on the speed in hour t that crews do not change."""
    V = np.zeros(T + 1); order = np.argsort(s, kind="stable"); s0 = s[order]; k = 0; end = np.full(len(s), np.nan); need = np.zeros(len(s)); act = np.zeros(0, int); L = np.zeros(T)
    for t in range(T):
        if len(act): L[t] = wt[act][t - np.floor(s[act]) - 1 < AGE_MAX].sum() / med
        sp = v(L[t] / m[t]) * g[t]; V[t + 1] = V[t] + sp; q = k
        while k < len(s0) and s0[k] < t + 1: k += 1
        new = order[q:k]; need[new] = V[t] + sp * (s[new] - t) + w[new]; act = np.r_[act, new]; done = need[act] <= V[t + 1]; d = act[done]; end[d] = t + (need[d] - V[t]) / sp; act = act[~done]
    return end, L


def weather(X, c):
    """New weather faults of the area within c hours, over their mean, per area and hour."""
    G, T = X["G"], X["T"]; out = {}
    for q, s, e, L, ref, a in X["P"]:
        n = np.zeros(T); k = np.flatnonzero((X["area"].astype(str) == a) & X["wea"]); np.add.at(n, np.floor(G["hs"][k]).astype(int), 1); C = np.cumsum(np.r_[0, n]); h = np.arange(T); w = C[np.clip(h + c + 1, 0, T)] - C[np.clip(h - c, 0, T)]; out[a] = w / max(w[:G["T"]].mean(), 1e-9)
    return out


def curve(S, Wn, hold, kind="all"):
    """Speed by backlog (against less than 1.5 x usual), all faults on storm-hit equipment; with the weather now as a covariate if hold."""
    q, a, h = S["q"], S["a"], S["h"]; w = np.maximum(S["area"][0][q[a], h] - 1, 0) / S["usual"][0][q[a]]; m = S["hit"] & S["o"] if kind == "other" else S["hit"]; K = trim(S["C"][m]); b = np.digitize(w[m], EDGES); use = [v for v in range(1, 8) if S["y"][m][b == v].sum() >= 15]; names = np.unique(S["G"]["area"]); W = np.stack([Wn[str(r)][:S["G"]["T"]] for r in names]); lw = np.log1p(W[q[a[m]], h[m]])
    f = ppml(S["y"][m], np.column_stack([K] + [(b == v).astype(float) for v in use] + ([lw] if hold else [])), a[m], S["clock"][h[m]], h[m] // 168); k = K.shape[1]; return [(float(w[m][b == v].mean()), *np.exp(ci(f, k + n)).tolist()) for n, v in enumerate(use)], (ci(f, k + len(use)) if hold else [0.0, 0.0, 0.0])


def switching(X, Wn, hold):
    """Slope of log hours to a switching step on log backlog, with the weather at the start held fixed if hold."""
    G, sj, sh = X["G"], X["sj"], X["sh"]; J = len(X["j"]); L0, W0 = np.full(J, np.nan), np.full(J, np.nan)
    for q, s, e, L, ref, a in X["P"]: i = np.minimum(np.floor(s).astype(int) + 1, X["T"] - 1); L0[q], W0[q] = L[i], Wn[a][i]
    H = G["he"] - G["hs"]; D = pd.DataFrame(dict(h=sh, last=sh >= .98 * H[sj], load=L0[sj], w=W0[sj], area=X["area"][sj], mei=X["mei"][sj], hod=(np.floor(G["hs"]) % 24)[sj], week=(G["hs"] // 168).astype(int)[sj], n=X["sn"])); x = D[D.load.notna() & (D.h > 0) & (D.n > 0) & ~D["last"] & (D.load >= 1)]
    F = pd.concat([np.log(x.load).rename("load")] + ([np.log1p(x.w).rename("weather")] if hold else []) + [pd.get_dummies(x.area, drop_first=True, prefix="a"), pd.get_dummies(x.mei.where(x.mei.map(x.mei.value_counts()) > 100, "other"), drop_first=True, prefix="k"), pd.get_dummies((x.hod // 3).astype(int), drop_first=True, prefix="h")], axis=1).astype(float); f = sm.OLS(np.log(x.h.clip(lower=.05)), sm.add_constant(F)).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(x.area.astype(str) + x.week.astype(str))[0])); g = lambda k: [float(f.params[k]), *map(float, f.conf_int().loc[k])]; return g("load"), (g("weather") if hold else [0.0, 0.0, 0.0])  # noqa: E731


def run(X, Wn, C, gam, slope, two):
    x = np.log([1.0] + [b[0] for b in C]); y = np.minimum.accumulate(np.log([1.0] + [b[1] for b in C])); v = lambda l: np.exp(np.interp(np.log(np.maximum(l, 1e-3)), x, y)); G, T, sj, sh, sn = X["G"], X["T"], X["sj"], X["sh"], X["sn"]; big = np.zeros(len(X["j"]), bool)  # noqa: E731
    for q, s, e, L, ref, a in X["P"]: big[q] = np.maximum(L[np.floor(s).astype(int)], L[np.minimum(np.floor(s).astype(int) + 1, T - 1)]) >= LOAD
    H0 = G["he"] - G["hs"]; last = sh >= .98 * H0[sj]; bs = big[sj]; top = two[sj][bs]; out, rest, part = {}, {}, {}
    def one(m):
        E, F = H0.copy(), np.ones(len(H0))
        for q, s, e, L, ref, a in X["P"]:
            g = np.exp(gam * np.log1p(Wn[a])); V = np.r_[0, np.cumsum(v(L) * g)]; k = np.arange(T + 1); w = np.interp(e, k, V) - np.interp(s, k, V); mt = np.where(L >= LOAD, m, 1.0); end, L1 = replay(s, w, np.ones(len(q)), T, ref, v, mt, g); E[q] = np.where(np.isnan(end), e, end) - s; i = np.minimum(np.floor(s).astype(int) + 1, T - 1); F[q] = (np.maximum(L1[i] / mt[i], 1.0) / np.maximum(L[i], 1.0)) ** slope
        k = E / np.maximum(H0, 1e-9); w = sn[bs] * np.where(last, sh * k[sj], np.minimum(sh * F[sj], np.maximum(E[sj], 0)))[bs]; return float(w.sum()), float(w[top].sum())
    b = one(1.0)
    for m in MS: a = one(m); nm = f"crews x {m}"; out[nm] = 1 - a[0] / b[0]; rest[nm] = 1 - (a[0] - a[1]) / (b[0] - b[1]); part[nm] = (b[1] - a[1]) / (b[0] - a[0])  # noqa: E702
    return dict(saves=out, saves_without_the_two_largest=rest, part_of_the_saving_in_the_two_largest=part, part_of_the_hours_in_the_two_largest=b[1] / b[0])


def case(a):
    nm, hold, c = a; X = setup(); Q, of, _ = storms(X); two = np.isin(of, Q.faults.nlargest(2).index); S = jobs(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); Wn = weather(X, c); sl, sw = switching(X, Wn, hold); out = {}
    for kind in ("all", "other"): C, gam = curve(S, Wn, hold, kind); out[f"{'all faults' if kind == 'all' else 'faults the weather did not cause'} | {nm}"] = dict(curve=C, weather_on_repair=gam, switching_slope=sl, weather_on_switching=sw, **run(X, Wn, C, gam[0], sl[0], two))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: R = {k: v for o in ex.map(case, (("backlog alone", False, 3), ("weather within 3 h held fixed", True, 3), ("weather within 12 h held fixed", True, 12))) for k, v in o.items()}
    for nm, r in R.items(): print(f"{nm}: speed by backlog " + " | ".join(f"{b[0]:.0f} x {b[1]:.2f} [{b[2]:.2f}, {b[3]:.2f}]" for b in r["curve"]) + "\n   weather on log speed %+.3f [%+.3f, %+.3f]" % tuple(r["weather_on_repair"]) + ", switching: backlog %+.2f [%+.2f, %+.2f], weather %+.2f [%+.2f, %+.2f]" % (*r["switching_slope"], *r["weather_on_switching"]) + " | crews x 1.25 / 1.5 / 2 save " + " / ".join(f"{100 * v:.1f}" for v in r["saves"].values()) + "%")
    (RES / "dm_replay_weather.json").write_text(json.dumps(R, indent=1) + "\n")
