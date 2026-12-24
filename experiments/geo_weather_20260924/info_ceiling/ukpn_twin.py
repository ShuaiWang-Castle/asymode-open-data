"""One storm, one curve, two models: the largest storm of the UK records (February 2022), the area with most faults (for a figure; exploratory).

    python ukpn_twin.py      writes results/v1/info_ceiling/ukpn_twin.json

Open faults of storm-hit equipment per hour, as recorded. AsymODE's reading: every fault keeps its work, and the repair speed follows the backlog
per crew (speed curve and replay of dm_replay_weather.py, weather within three hours held fixed). Its contagion twin: every fault is repaired at
its normal speed v = 1, and the additional repairs, C (1 / v - 1) in an hour with C recorded repairs, are made up by additional new faults, so that
the open faults are the same in every hour. The question to both: twice the crews in every hour with at least twice the usual backlog. The twin has
no term for crews; its open faults stay as they are."""
import json

import numpy as np
import pandas as pd

from dm_crews import setup as jobs
from dm_replay_weather import curve, replay, weather
from dm_switch import setup
from probe import RES
from tf2_ukpn import LOAD


def main():
    X = setup(); Wn = weather(X, 3); S = jobs(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); C, gam = curve(S, Wn, True, "all"); x = np.log([1.0] + [b[0] for b in C]); y = np.minimum.accumulate(np.log([1.0] + [b[1] for b in C])); v = lambda l: np.exp(np.interp(np.log(np.maximum(l, 1e-3)), x, y)); G, T = X["G"], X["T"]  # noqa: E731
    j = X["j"]; t0 = (j.s.min()).floor("h"); at = lambda d: int((pd.Timestamp(d) - t0) / pd.Timedelta(hours=1)); u, z = at("2022-02-16"), at("2022-03-03"); assert abs(((j.s - t0) / pd.Timedelta(hours=1)).to_numpy() - G["hs"]).max() < 1e-6; q, s, e, L, ref, a = max(X["P"], key=lambda p: ((p[1] >= u) & (p[1] < z)).sum())
    g = np.exp(gam[0] * np.log1p(Wn[a])); V = np.r_[0, np.cumsum(v(L) * g)]; k = np.arange(T + 1); w = np.interp(e, k, V) - np.interp(s, k, V); one = np.ones(len(q)); _, L1 = replay(s, w, one, T, ref, v, np.ones(T), g); _, L2 = replay(s, w, one, T, ref, v, np.where(L >= LOAD, 2.0, 1.0), g)
    st, en = np.floor(s).astype(int), np.floor(e).astype(int); keep = en > st; N, D = np.bincount(st[keep], minlength=T)[:T].astype(float), np.bincount(en[keep], minlength=T)[:T].astype(float); need = N + D * (1 / v(L) - 1); r = slice(u, z); f = lambda c: [round(float(q), 3) for q in c]  # noqa: E731
    R = dict(area=a, start="2022-02-16", hours=z - u, usual_open=float(ref), curve=C, weather=gam, recorded=f(L[r] * ref), replayed=f(L1[r] * ref), twice=f(L2[r] * ref), new=f(N[r]), needed=f(need[r]), needed_over_recorded=float(need[r].sum() / N[r].sum()), fault_hours_saved=float(1 - L2[r].sum() / L1[r].sum()))
    (RES / "ukpn_twin.json").write_text(json.dumps(R) + "\n"); print({k: v for k, v in R.items() if not isinstance(v, list) or k in ("weather",)}); print("largest gap between record and replay", np.abs(L1[r] - L[r]).max() * ref)
    for d in range(0, z - u, 24): print((t0 + pd.Timedelta(hours=u + d)).date(), "open", round(float(L[u + d + 12] * ref)), round(float(L1[u + d + 12] * ref)), "twice the crews", round(float(L2[u + d + 12] * ref)), "| new", int(N[u + d:u + d + 24].sum()), "needed by the twin", round(float(need[u + d:u + d + 24].sum())))


if __name__ == "__main__":
    main()
