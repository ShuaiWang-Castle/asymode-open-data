"""Data mining (exploratory, UKPN development years only): the waiting line with a control group.

The line cannot tell waiting from repairs that get harder in larger storms. Faults that the weather did not cause (ageing equipment) are the same jobs in a storm
as on a quiet day, so if only the damage is harder, their hours do not grow with the storm; if crews are short, they wait like all others. The line is fitted to
the same area-storms twice, on all faults and on the control faults only: hours out per customer = tau_area (1 + rise x size), size = the area-storm's faults
(or its peak backlog) over the usual number of open faults, all faults in both fits. Area-storms are resampled.

faults    as customer-hours per customer (few large faults carry the reading)
typical   as the log of a fault's own hours: slope on log size, with area, equipment, customers and hour of the day; errors by area-storm
          Control faults start at any time of an overloaded spell, weather faults at its peak, so the two groups meet different backlogs here; dm_calm.py compares
          them hour by hour at the same backlog.
largest   the line on all faults without the two area-storms with most faults (both February 2022)

usage: python dm_line_control.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from dm_switch import LOAD, rise, setup
from probe import RES
from tf2_ukpn import AGEING


def storms(X):
    """One row per area-storm, and the area-storm of every fault."""
    G, sj, R = X["G"], X["sj"], []; W, C = np.bincount(sj, X["sh"] * X["sn"], len(X["j"])), np.bincount(sj, X["sn"], len(X["j"])); o = np.isin(X["j"].cause.to_numpy(str), list(AGEING)); of = np.full(len(X["j"]), -1)
    for q, s, e, L, ref, a in X["P"]:
        on = np.flatnonzero(L[:G["T"]] >= LOAD); cut = np.r_[0, np.flatnonzero(np.diff(on) > 24) + 1, len(on)]
        for i in range(len(cut) - 1 if len(on) else 0):          # one area has a single fault on storm-hit equipment
            h0, h1 = on[cut[i]] - 6, on[cut[i + 1] - 1]; k = q[(s >= h0) & (s <= h1)]
            if len(k) >= 5: of[k] = len(R); c = k[o[k]]; w = k[X["wea"][k]]; R.append(dict(area=a, faults=len(k) / ref, peak=L[max(h0, 0):h1 + 1].max(), n=C[k].sum(), W=W[k].sum(), n_c=C[c].sum(), W_c=W[c].sum(), k_c=len(c), n_w=C[w].sum(), W_w=W[w].sum(), k_w=len(w)))
    return pd.DataFrame(R), of, o


if __name__ == "__main__":
    X = setup(); E, of, o = storms(X); g = np.unique(E.area, return_inverse=True)[1]; rng = np.random.default_rng(0); out = dict(area_storms=len(E), control_faults=int(E.k_c.sum()), weather_faults=int(E.k_w.sum())); print(out)
    def share(S, n, y, i, n0, y0): ok = n[i] > 0; k = rise(S[i][ok], n[i][ok], y[i][ok], np.unique(g[i][ok], return_inverse=True)[1]); return k, float((y0[i] * k * S[i] / (1 + k * S[i])).sum() / y0[i].sum())      # share of all recorded customer-hours that the fitted rise calls waiting
    for nm in ("faults", "peak"):
        S = E[nm].to_numpy(float); al = (E.n.to_numpy(float), E.W.to_numpy(float)); B = {t: [] for t in ("all", "control", "weather")}; V = {}
        for t, (n, y) in dict(all=al, control=(E.n_c.to_numpy(float), E.W_c.to_numpy(float)), weather=(E.n_w.to_numpy(float), E.W_w.to_numpy(float))).items():
            V[t] = share(S, n, y, np.arange(len(E)), *al); r = np.random.default_rng(0)
            for _ in range(200): i = r.integers(0, len(E), len(E)); B[t].append(share(S, n, y, i, *al)[1])
        q = {t: [V[t][1], *np.quantile(B[t], [.05, .95]).tolist()] for t in V}; d = np.array(B["control"]) - np.array(B["all"]); out[nm] = dict(rise={t: V[t][0] for t in V}, waiting_share=q, control_minus_all=[V["control"][1] - V["all"][1], *np.quantile(d, [.05, .95]).tolist()]); print(f"size = {nm}: waiting share " + " | ".join(f"{t} {v[0]:.0%} [{v[1]:.0%}, {v[2]:.0%}]" for t, v in q.items()) + " | control minus all %+.0f [%+.0f, %+.0f] points" % tuple(100 * v for v in out[nm]["control_minus_all"]))
    K = E.drop(E.faults.nlargest(2).index); gk = np.unique(K.area, return_inverse=True)[1]; n, y = K.n.to_numpy(float), K.W.to_numpy(float); out["without the two largest"] = dict(area_storms=len(K), share_of_customer_hours=float(y.sum() / E.W.sum()))
    for nm in ("faults", "peak"):
        S = K[nm].to_numpy(float); f = lambda i: (lambda v: float((y[i] * v * S[i] / (1 + v * S[i])).sum() / y[i].sum()))(rise(S[i], n[i], y[i], gk[i])); r = np.random.default_rng(0); b = [f(r.integers(0, len(K), len(K))) for _ in range(300)]; q = out["without the two largest"][nm] = [f(np.arange(len(K))), *np.quantile(b, [.05, .95]).tolist()]; print(f"without the two largest area-storms ({1 - y.sum() / E.W.sum():.0%} of the customer-hours), size = {nm}: waiting share {q[0]:.0%} [{q[1]:.0%}, {q[2]:.0%}]")  # noqa: B023, E731
    j = X["j"]; k = np.flatnonzero(of >= 0); H = (X["G"]["he"] - X["G"]["hs"])[k]; D = pd.DataFrame(dict(h=H, ctrl=o[k], wea=X["wea"][k], area=X["area"][k].astype(str), mei=X["mei"][k], n=j.n.to_numpy(float)[k], hod=(np.floor(X["G"]["hs"][k]) % 24 // 3).astype(int), st=of[k])); D["size"] = np.log(E.faults.to_numpy(float)[D.st])
    for t, m in (("all", np.ones(len(D), bool)), ("control", D.ctrl.to_numpy()), ("weather", D.wea.to_numpy())):
        x = D[m]; F = pd.concat([x["size"], pd.get_dummies(x.area, drop_first=True, prefix="a"), pd.get_dummies(x.mei, drop_first=True, prefix="k"), pd.get_dummies(np.digitize(x.n, [2, 21, 201]), drop_first=True, prefix="n").set_index(x.index), pd.get_dummies(x.hod, drop_first=True, prefix="h")], axis=1).astype(float); f = sm.OLS(np.log(x.h.clip(lower=.05)), sm.add_constant(F)).fit(cov_type="cluster", cov_kwds=dict(groups=x.st.to_numpy())); out[f"typical fault, {t}"] = [float(f.params["size"]), *map(float, f.conf_int().loc["size"])]; print(f"typical fault, {t}: a storm 1%% larger, %+.2f%% [%+.2f, %+.2f] longer ({len(x)} faults)" % tuple(out[f"typical fault, {t}"]))
    (RES / "dm_line_control.json").write_text(json.dumps(out, indent=1) + "\n")
