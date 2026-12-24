"""One curve, three answers about crews: the storm of ukpn_twin.py asked of both models with the crews in each place (for a figure; exploratory).

    python ukpn_advice.py      -> results/v1/info_ceiling/ukpn_advice.json

Hour by hour, with O open faults, N new faults and D repairs on record, v(L) the measured speed of repair at the load L (dm_replay_weather.py, weather
within three hours held fixed) and h = D / (v O) the chance of repair of a fault at its normal speed:
  AsymODE   O' = O + N - v(L / m) h O                     the load slows repair, m divides the load
  its twin  O' = O + N + (1 - v(L)) h O - m h O           the repairs that the load holds up are new faults caused by open ones; crews speed up recovery
With m = 1 both give the record. Twice the crews work in every hour in which the area has at least twice its usual backlog on record, as in
ukpn_twin.py. The recorded speed curve is kept above zero, and no more faults are repaired in an hour than are open."""
import json

import numpy as np
import pandas as pd

from dm_crews import setup as jobs
from dm_replay_weather import curve, weather
from dm_switch import setup
from probe import RES
from tf2_ukpn import LOAD


def main():
    X = setup(); Wn = weather(X, 3); S = jobs(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); C, gam = curve(S, Wn, True, "all"); x = np.log([1.0] + [b[0] for b in C]); y = np.minimum.accumulate(np.log([1.0] + [b[1] for b in C])); v = lambda l: np.exp(np.interp(np.log(np.maximum(l, 1e-3)), x, y)); G, T = X["G"], X["T"]  # noqa: E731
    j = X["j"]; t0 = (j.s.min()).floor("h"); at = lambda d: int((pd.Timestamp(d) - t0) / pd.Timedelta(hours=1)); u, z = at("2022-02-16"), at("2022-03-03"); q, s, e, L, ref, a = max(X["P"], key=lambda p: ((p[1] >= u) & (p[1] < z)).sum()); OLD = json.loads((RES / "ukpn_twin.json").read_text()); assert OLD["area"] == a
    st, en = np.floor(s).astype(int), np.floor(e).astype(int); keep = en > st; N, D = (np.bincount(k[keep], minlength=T + 1)[:T].astype(float) for k in (st, en)); O = np.r_[0, np.cumsum(N - D)]                                  # open at the start of each hour
    assert np.allclose(N[u:z], OLD["new"]); V = v(O[:-1] / ref); h = np.where(O[:-1] > 0, D / np.maximum(V * O[:-1], 1e-9), 0); m = np.where(L >= LOAD, 2.0, 1.0); one = np.ones(T); out = {}

    def run(kind, m):
        P = np.zeros(T + 1); P[u] = O[u]; new = np.zeros(T)
        for t in range(u, z):
            l = P[t] / ref; back = v(l / m[t]) * h[t] * P[t] if kind == "asymode" else m[t] * h[t] * P[t]; new[t] = N[t] + (0 if kind == "asymode" else (1 - v(l)) * h[t] * P[t]); P[t + 1] = max(P[t] + new[t] - back, 0.0)
        return P[u + 1:z + 1], new[u:z]
    for kind in ("asymode", "twin"):
        p1, n1 = run(kind, one); p2, _ = run(kind, m); assert np.abs(p1 - O[u + 1:z + 1]).max() < 1e-6 * O.max(), kind; out[kind] = dict(once=np.round(p1, 3).tolist(), twice=np.round(p2, 3).tolist(), saved=float(1 - p2.sum() / p1.sum()), new=np.round(n1, 3).tolist())
    assert (np.array(out["twin"]["twice"]) <= np.array(out["asymode"]["twice"]) + 1e-9).all(); R = dict(area=a, start="2022-02-16", hours=z - u, models=out, saved_fault_by_fault=OLD["fault_hours_saved"], highest_chance_of_repair=float((2 * h[u:z]).max()), needed_over_recorded=float(np.sum(out["twin"]["new"]) / N[u:z].sum())); (RES / "ukpn_advice.json").write_text(json.dumps(R) + "\n")
    print("saved by twice the crews: AsymODE %.1f%% (fault by fault %.1f%%), its twin %.1f%% | new faults needed by the twin over recorded %.2f (stored %.2f) | largest 2h %.2f" % (100 * out["asymode"]["saved"], 100 * OLD["fault_hours_saved"], 100 * out["twin"]["saved"], R["needed_over_recorded"], OLD["needed_over_recorded"], R["highest_chance_of_repair"]))


if __name__ == "__main__": main()
