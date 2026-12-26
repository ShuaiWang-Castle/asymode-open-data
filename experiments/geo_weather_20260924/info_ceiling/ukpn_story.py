"""The storm of Figure 1 asked with the load term of the equation, its constant taken from other weeks (exploratory; UK development years only).

    python ukpn_story.py      -> results/v1/info_ceiling/ukpn_story.json

ukpn_advice.py read the slowdown off a curve by classes of backlog whose last class is this very storm (ukpn_advice_range.py: without the storm, and with the
curve held constant beyond the backlogs of other weeks, twice the crews would save 2% and not 43%). Here the speed of repair at the load L is that of the
equation, 1 / (1 + k L), L = open faults of storm-hit equipment in the area over the usual number, and k is fitted on all weeks but those of the storm
(16 February to 3 March 2022, all three areas): Poisson quasi-likelihood of a repair within the hour, with the controls of the curve (age and equipment of the
fault, site, clock, new weather faults within three hours). Fixed before the first run: this k, from all faults, gives the figure, whatever it says. Reported
beside it: k from the faults that the weather did not cause, and k with the storm.

Hour by hour, with O open faults, N new faults and D repairs on record and h = D / (v(O) O):
  AsymODE   O' = O + N - v(O / m) h O          its twin  O' = O + N + (1 - v(O)) h O - m h O
With m = 1 both give the record. Twice the crews work in every hour in which the area has at least twice its usual backlog on record.

Why the twin answers more: the version "every repair faster" keeps the queue on the side of repair but lets m multiply the whole repair, m v(O) h O. What it saves
beyond AsymODE comes from where the crews enter; what the twin saves beyond it, from faster repairs that leave fewer open faults to cause new ones.
In a fourth version, "twin, added faults held" (added on 2026-12-26 after an independent recomputation), the added faults stay at the path that they have with today's crews, as
if the weather had brought them: then only the speed of repair changes, and the answer is close to the speed-up rule, 1 - 1/m.
Beside the hourly sums, the recorded faults are repaired one by one at the same speed (dm_replay_weather.replay).

Corrected on 2026-12-26 (found by a check of the paper): dm_switch.setup had merged equipment codes that differ by a leading zero (01 and 1, 03 and 3, 09 and 9), so the
usual backlog of this area was 2 in the storm and 1 in the fit, and k was applied to half the load. With one unit twice the crews save 51% (AsymODE) and 88% (twin), and the
twin needs 7.2 times the recorded new faults; before the correction these were 43%, 81% and 4.2. The constant k did not change: the faults of its fit had always been
chosen by the codes as they stand (its control for equipment strips the zeros; with the codes kept apart k is 0.0278 instead of 0.0279, uk_codes.py). The fit counts the other open faults, the storm all of them; counting alike in both changes no answer by more than 0.04 points."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from dm_crews import setup as jobs, trim
from dm_replay_weather import replay, weather
from dm_switch import setup
from probe import RES
from tf2_ukpn import LOAD, ci, ppml


def constant(S, Wn, kind, away=None):
    """k of 1 / (1 + k L) with its 95% interval, on all faults of storm-hit equipment or on those that the weather did not cause."""
    q, a, h = S["q"], S["a"], S["h"]; w = np.maximum(S["area"][0][q[a], h] - 1, 0) / S["usual"][0][q[a]]; m = S["hit"] & S["o"] if kind == "other" else S["hit"].copy()
    if away is not None: m = m & away
    names = np.unique(S["G"]["area"]); W = np.stack([Wn[str(r)][:S["G"]["T"]] for r in names]); X = np.column_stack([trim(S["C"][m]), np.log1p(W[q[a[m]], h[m]])]); y, am, hm, L = S["y"][m].astype(float), a[m], h[m], w[m]; clock, week = S["clock"][hm], hm // 168

    def fit(k, extra=None): s = 1 / (1 + k * L); return ppml(y / s, X if extra is None else np.column_stack([X, extra]), am, clock, week, v=s)          # the speed as an offset of the mean

    def loss(lk): f = fit(np.exp(lk)); return -float((f["y"] * np.log(f["mu"]) - f["mu"]).sum())

    o = minimize_scalar(loss, bounds=(np.log(1e-3), np.log(1.0)), method="bounded", options=dict(xatol=.01)); k = float(np.exp(o.x)); f = fit(k, -L / (1 + k * L)); j = X.shape[1]; d, lo, hi = ci(f, j); half = (hi - lo) / 2
    return dict(k=k, interval=[k - half, k + half], step_left=float(d), repairs=float(f["events"]), weeks=float(f["G"]), largest_backlog=float(L.max()))


def main():
    X = setup(); Wn = weather(X, 3); S = jobs(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); T = X["T"]; j = X["j"]; t0 = (j.s.min()).floor("h"); at = lambda d: int((pd.Timestamp(d) - t0) / pd.Timedelta(hours=1)); u, z = at("2022-02-16"), at("2022-03-03")  # noqa: E731
    q, s, e, L, ref, a = max(X["P"], key=lambda p: ((p[1] >= u) & (p[1] < z)).sum()); OLD = json.loads((RES / "ukpn_twin.json").read_text()); assert OLD["area"] == a
    st, en = np.floor(s).astype(int), np.floor(e).astype(int); keep = en > st; N, D = (np.bincount(k[keep], minlength=T + 1)[:T].astype(float) for k in (st, en)); O = np.r_[0, np.cumsum(N - D)]; assert np.allclose(N[u:z], OLD["new"]); m, one = np.where(L >= LOAD, 2.0, 1.0), np.ones(T); away = (S["h"] < u) | (S["h"] >= z); R = {}
    for name, kind, aw in (("all faults, other weeks", "all", away), ("faults the weather did not cause, other weeks", "other", away), ("all faults, with the storm", "all", None)):
        K = constant(S, Wn, kind, aw); k = K["k"]; v = lambda l, k=k: 1 / (1 + k * l); h = np.where(O[:-1] > 0, D / np.maximum(v(O[:-1] / ref) * O[:-1], 1e-9), 0); out = {}  # noqa: E731

        def run(who, mm):
            P = np.zeros(T + 1); P[u] = O[u]; new = np.zeros(T)
            for t in range(u, z): l = P[t] / ref; back = (v(l / mm[t]) if who == "asymode" else mm[t] * v(l) if who == "faster" else mm[t]) * h[t] * P[t]; new[t] = N[t] + ((1 - v(l)) * h[t] * P[t] if who == "twin" else (1 - v(O[t] / ref)) * h[t] * O[t] if who == "held" else 0); P[t + 1] = max(P[t] + new[t] - back, 0.0)
            return P[u + 1:z + 1], new[u:z]
        for who in ("asymode", "faster", "twin", "held"): p1, n1 = run(who, one); p2, _ = run(who, m); assert np.abs(p1 - O[u + 1:z + 1]).max() < 1e-6 * O.max(), who; out[who] = dict(once=np.round(p1, 3).tolist(), twice=np.round(p2, 3).tolist(), saved=float(1 - p2.sum() / p1.sum()), new=np.round(n1, 3).tolist())
        assert (np.array(out["twin"]["twice"]) <= np.array(out["asymode"]["twice"]) + 1e-9).all(); ends = {}; chance = float((m * h)[u:z].max())
        W = np.r_[0, np.cumsum(v(L))]; g = np.arange(T + 1); work = np.interp(e, g, W) - np.interp(s, g, W); I = np.ones(len(q)); r1, r2 = (replay(s, work, I, T, ref, v, x, np.ones(T))[1][u:z].sum() for x in (one, m)); single = float(1 - r2 / r1)
        for b in K["interval"]:                                                                                                                  # the saving at both ends of the interval of k
            v = lambda l, k=max(b, 1e-4): 1 / (1 + k * l); h = np.where(O[:-1] > 0, D / np.maximum(v(O[:-1] / ref) * O[:-1], 1e-9), 0); p1, _ = run("asymode", one); p2, _ = run("asymode", m); ends[f"{b:.4f}"] = float(1 - p2.sum() / p1.sum())  # noqa: E731
        R[name] = dict(constant=K, saved={w: out[w]["saved"] for w in out}, saved_at_the_ends_of_the_interval=ends, saved_fault_by_fault=single, highest_chance_of_repair_of_the_twin=chance, needed_over_recorded=float(np.sum(out["twin"]["new"]) / N[u:z].sum())); print("%-46s k %.4f [%.4f, %.4f] (%d repairs, backlog to %.0f) | AsymODE %.1f%% (ends %s), one by one %.1f%%, every repair faster %.1f%%, twin, added faults held, %.1f%%, twin %.1f%% (chance to %.2f) | needed/recorded %.2f" % (name, k, *K["interval"], K["repairs"], K["largest_backlog"], 100 * out["asymode"]["saved"], " ".join(f"{100 * x:.1f}" for x in ends.values()), 100 * single, 100 * out["faster"]["saved"], 100 * out["held"]["saved"], 100 * out["twin"]["saved"], chance, R[name]["needed_over_recorded"]), flush=True)
        if name.startswith("all faults, other"): F = out
    A = R["all faults, other weeks"]; J = dict(area=a, start="2022-02-16", hours=z - u, usual_open=float(ref), largest_backlog_of_the_storm=float((O[u:z] / ref).max()), models=F, needed_over_recorded=A["needed_over_recorded"], saved_fault_by_fault=A["saved_fault_by_fault"], highest_chance_of_repair=A["highest_chance_of_repair_of_the_twin"], versions=R); (RES / "ukpn_story.json").write_text(json.dumps(J) + "\n")


if __name__ == "__main__": main()
