"""How far the answer of Figure 1 rests on the storm itself: ukpn_advice.py with the slowdown measured in other ways (exploratory; development years only).

    python ukpn_advice_range.py      -> results/v1/info_ceiling/ukpn_advice_range.json

The slowdown by backlog (weather within three hours held fixed) is fitted on all faults of storm-hit equipment, as in the figure, or only on those that the
weather did not cause; each with every hour, or without the hours of the storm (16 February to 3 March 2022, all three areas). Beyond the last class of
backlog with 15 repairs a curve is held constant. With today's crews every version gives the record."""
import json

import numpy as np
import pandas as pd

from dm_crews import setup as jobs
from dm_replay_weather import curve, weather
from dm_switch import setup
from probe import RES
from tf2_ukpn import LOAD


def main():
    X = setup(); Wn = weather(X, 3); S = jobs(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); T = X["T"]; j = X["j"]; t0 = (j.s.min()).floor("h"); at = lambda d: int((pd.Timestamp(d) - t0) / pd.Timedelta(hours=1)); u, z = at("2022-02-16"), at("2022-03-03")  # noqa: E731
    q, s, e, L, ref, a = max(X["P"], key=lambda p: ((p[1] >= u) & (p[1] < z)).sum()); OLD = json.loads((RES / "ukpn_advice.json").read_text()); assert OLD["area"] == a
    st, en = np.floor(s).astype(int), np.floor(e).astype(int); keep = en > st; N, D = (np.bincount(k[keep], minlength=T + 1)[:T].astype(float) for k in (st, en)); O = np.r_[0, np.cumsum(N - D)]; m = np.where(L >= LOAD, 2.0, 1.0); one = np.ones(T); out = {}
    away = (S["h"] < u) | (S["h"] >= z); K = [k for k in S if isinstance(S[k], np.ndarray) and len(S[k]) == len(S["h"])]; S2 = {**S, **{k: S[k][away] for k in K}}; print("rows of jobs and hours", len(S["h"]), "without the storm", int(away.sum()), "| fields cut:", K, flush=True)
    for name, data, kind in (("all faults", S, "all"), ("faults the weather did not cause", S, "other"), ("all faults, without the storm", S2, "all"), ("faults the weather did not cause, without the storm", S2, "other")):
        C, gam = curve(data, Wn, True, kind); x = np.log([1.0] + [b[0] for b in C]); y = np.minimum.accumulate(np.log([1.0] + [b[1] for b in C])); v = lambda l, x=x, y=y: np.exp(np.interp(np.log(np.maximum(l, 1e-3)), x, y)); V = v(O[:-1] / ref); h = np.where(O[:-1] > 0, D / np.maximum(V * O[:-1], 1e-9), 0); r = {}  # noqa: E731
        for who in ("asymode", "twin"):
            R = []
            for mm in (one, m):
                P = np.zeros(T + 1); P[u] = O[u]; new = 0.0
                for t in range(u, z): l = P[t] / ref; g = v(l); back = v(l / mm[t]) * h[t] * P[t] if who == "asymode" else mm[t] * h[t] * P[t]; w = N[t] + (0 if who == "asymode" else (1 - g) * h[t] * P[t]); new += w; P[t + 1] = max(P[t] + w - back, 0.0)
                R.append((P[u + 1:z + 1].copy(), new))
            assert np.abs(R[0][0] - O[u + 1:z + 1]).max() < 1e-6 * O.max(); r[who] = float(1 - R[1][0].sum() / R[0][0].sum())
            if who == "twin": r["needed_over_recorded"] = float(R[0][1] / N[u:z].sum())
        out[name] = dict(saved=r, slowdown=[[float(c) for c in b] for b in C], weather_on_repair=gam); print("%-52s AsymODE %5.1f%%  twin %5.1f%%  needed/recorded %.2f | slowdown " % (name, 100 * r["asymode"], 100 * r["twin"], r["needed_over_recorded"]) + " | ".join("%.0f x %.2f [%.2f, %.2f]" % tuple(b) for b in C), flush=True)
    assert abs(out["all faults"]["saved"]["asymode"] - OLD["models"]["asymode"]["saved"]) < 1e-9, "the number of the figure must come back"
    out["largest backlog of the storm over the usual"] = float((O[u:z] / ref).max()); (RES / "ukpn_advice_range.json").write_text(json.dumps(out, indent=1) + "\n"); print("largest backlog over the usual %.0f" % out["largest backlog of the storm over the usual"])


if __name__ == "__main__": main()
