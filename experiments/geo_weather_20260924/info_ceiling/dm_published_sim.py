"""The waiting line on simulations that we did not build (notes/PUBLISHED_SIM_SCOPE_20261223_ZH.md).

A, exploratory: the table was seen before the check was written.

Walsh, Layton, Wanik and Mellor (Infrastructures 2018, 3, 33; CC BY) built an agent-based model of storm repair with a US utility: crews drive on the
road network, work in shifts and take the nearest outage. Their Table 7 gives the days until the last outage is repaired for three storm sizes and ten
crew levels. We take one crew level as today's, see its three storms only, fit Algorithm 1 (W = outages x days) and read off the days at every other level.

  same load   pairs of cells with the same number of outages per crew: the identity says that they take the same time
  savings     share of days saved when today's crews are multiplied by m, read by the line, against "every repair m times faster" and "no effect"

B, written down before its tables were opened: Walsh, Wanik, Anagnostou and Mellor (Sustainability 2020, 12, 6502; CC BY), the same agent-based model on 30
versions of one hurricane. Table A1: hours to full restoration with the crews of 2012; Table A2: the same storms with more crews. The authors raised the
crews by the factor by which each storm overshot 169 h, that is, they assumed that every repair gets m times faster. The note rules that such a crew plan
does not count as a registered pass; the readings are reported as written there. Two rows of Table A1 repeat the outages of two other rows; the values of
Table A2 are used (sensitivity: as printed).

C, RePOWERD (ORNL/TM-2022/2621), prints no table of restoration time by crews and storm size and is not used.

usage: python dm_published_sim.py
"""
import json

import numpy as np

from line_worlds import line
from probe import RES

CREWS = np.arange(50, 501, 50); SIZE = np.array([1000., 5000., 15000.])
DAYS = np.array([[7.01, 39.31, 120.20], [4.76, 18.96, 59.74], [3.28, 12.47, 39.18], [1.94, 10.66, 29.01], [1.43, 9.25, 22.97], [1.44, 7.81, 19.03], [1.01, 7.13, 16.58], [.97, 6.10, 14.34], [.92, 5.80, 14.00], [.83, 5.38, 11.78]])

OUT = np.array([15781, 13372, 19132, 14840, 20336, 32649, 34630, 23404, 27428, 25695, 19316, 35144, 20103, 22182, 32986, 15215, 13753, 18357, 20638, 17717, 27087, 26384, 21684, 24557, 23911, 22072, 27997, 17823, 20421, 26607], float)
OUT_A1 = np.where(np.arange(30) == 10, 23404., np.where(np.arange(30) == 11, 27428., OUT)); GOAL = 169.0
T0 = np.array([192.8, 175.3, 219.3, 178.4, 229.3, 356.2, 381.5, 266.2, 299.0, 287.3, 228.3, 378.7, 231.5, 254.5, 361.3, 186.7, 171.8, 215.8, 244.8, 207.9, 302.3, 299.2, 251.5, 278.9, 271.4, 252.4, 313.7, 212.5, 233.3, 301.4])
T1 = np.array([173.8, 173.0, 177.7, 139.3, 177.1, 138.1, 174.6, 175.3, 178.9, 185.6, 172.7, 184.8, 179.2, 180.2, 194.8, 176.8, 178.8, 174.7, 178.4, 178.5, 191.8, 191.0, 178.8, 188.3, 185.3, 185.3, 191.0, 179.0, 182.4, 187.3])
M = 1 + np.array([14.1, 3.8, 29.8, 5.7, 35.7, 286.6, 125.8, 57.5, 77.0, 70.2, 35.0, 124.1, 37.1, 50.7, 113.9, 10.4, 1.8, 27.7, 44.9, 23.0, 78.9, 77.1, 48.8, 65.1, 60.8, 49.4, 85.5, 25.8, 38.2, 78.3]) / 100


def hurricane(size):
    a = size / 1e4; tau, kap = line(a, a * T0, np.ones(30)); fit = lambda m: tau + kap * a / m; true = 100 * (1 - T1 / T0); say = dict(line=100 * (1 - fit(M) / fit(1.0)), faster=100 * (1 - 1 / M), nothing=np.zeros(30)); rng = np.random.default_rng(0); I = rng.integers(0, 30, (2000, 30)); q = lambda v: [float(v.mean()), *np.quantile(v[I].mean(1), [.025, .975]).tolist()]  # noqa: E731
    hours = dict(line=fit(M), faster=T0 / M); near = [(j, i) for j in range(30) for i in range(30) if abs(size[i] / (size[j] / M[j]) - 1) < .05]; ratio = np.array([T1[j] / T0[i] for j, i in near])
    return dict(tau_hours=tau, kappa_hours_per_10000_outages=kap, waiting_share=float((kap * a / fit(1.0)).mean()), saved=float(true.mean()), error={k: q(np.abs(v - true)) for k, v in say.items()}, signed={k: q(v - true) for k, v in say.items()}, line_minus={k: q(np.abs(say["line"] - true) - np.abs(say[k] - true)) for k in ("faster", "nothing")},
                hours=dict(simulated=q(T1), line=q(hours["line"]), faster=q(hours["faster"]), error_line=q(np.abs(hours["line"] - T1)), error_faster=q(np.abs(hours["faster"] - T1)), above_goal=int((T1 > GOAL).sum())), same_load=dict(pairs=len(near), storms=len({j for j, _ in near}), median_ratio=float(np.median(ratio)), range80=np.quantile(ratio, [.1, .9]).tolist()))


if __name__ == "__main__":
    pairs = [(int(SIZE[a]), int(CREWS[i]), DAYS[i, a], int(SIZE[b]), int(CREWS[j]), DAYS[j, b]) for a in range(3) for b in range(a + 1, 3) for i in range(10) for j in range(10) if abs(SIZE[a] / CREWS[i] - SIZE[b] / CREWS[j]) < 1e-9]
    for p in pairs: print(f"{p[0]:>6} outages, {p[1]:>3} crews: {p[2]:6.2f} days | {p[3]:>6} outages, {p[4]:>3} crews: {p[5]:6.2f} days | ratio {p[5] / p[2]:.2f}")
    rows = []
    for i, c in enumerate(CREWS):
        tau, kap = line(SIZE / 1e4, SIZE / 1e4 * DAYS[i], np.ones(3))
        for j in range(i + 1, 10):
            m = CREWS[j] / c
            if m <= 2: rows.append(dict(today=int(c), m=float(m), true=(100 * (1 - DAYS[j] / DAYS[i])).tolist(), line=(100 * (1 - (tau + kap * SIZE / 1e4 / m) / (tau + kap * SIZE / 1e4))).tolist(), wait=(kap * SIZE / 1e4 / (tau + kap * SIZE / 1e4)).tolist(), season_true=float(100 * (1 - DAYS[j].sum() / DAYS[i].sum())), season_line=float(100 * (1 - (tau + kap * SIZE / 1e4 / m).sum() / (tau + kap * SIZE / 1e4).sum()))))
    t, l, f = np.array([r["true"] for r in rows]), np.array([r["line"] for r in rows]), np.array([100 * (1 - 1 / r["m"]) for r in rows])[:, None]; st, sl = np.array([r["season_true"] for r in rows]), np.array([r["season_line"] for r in rows])
    out = dict(source="Walsh et al. 2018, doi 10.3390/infrastructures3030033, Table 7", same_load=pairs, plans=len(rows), per_storm=dict(line=np.abs(l - t).mean(0).tolist(), faster=np.abs(f - t).mean(0).tolist(), nothing=np.abs(t).mean(0).tolist(), signed=(l - t).mean(0).tolist()), season=dict(line=float(np.abs(sl - st).mean()), faster=float(np.abs(f[:, 0] - st).mean()), nothing=float(st.mean()), signed=float((sl - st).mean())), waiting_share=np.array([r["wait"] for r in rows]).mean(0).tolist(), rows=rows)
    print(f"{len(rows)} plans (today's crews, m up to 2). Mean absolute error of the share of days saved, storms of 1,000 / 5,000 / 15,000 outages:")
    for k in ("line", "faster", "nothing"): print(f"  {k:8s}" + " / ".join(f"{v:5.1f}" for v in out["per_storm"][k]) + f" | three storms together {out['season'][k]:.1f}")
    print("  line, signed " + " / ".join(f"{v:+.1f}" for v in out["per_storm"]["signed"]) + f" | together {out['season']['signed']:+.1f} | waiting share " + " / ".join(f"{100 * v:.0f}%" for v in out["waiting_share"]))
    H = out["hurricane"] = dict(source="Walsh et al. 2020, doi 10.3390/su12166502, Tables A1 and A2", main=hurricane(OUT), outages_as_printed_in_A1=hurricane(OUT_A1), without_the_plan_of_3_9_times=None, points=dict(crews_2012=739, outages=OUT.tolist(), hours_with_the_crews_of_2012=T0.tolist(), times_crews=M.tolist(), hours_with_more_crews=T1.tolist())); keep = M < 3
    H["without_the_plan_of_3_9_times"] = float(np.abs((lambda a, t, k: 100 * (1 - (t + k * a / M) / (t + k * a)))(OUT / 1e4, H["main"]["tau_hours"], H["main"]["kappa_hours_per_10000_outages"]) - 100 * (1 - T1 / T0))[keep].mean())
    for nm in ("main", "outages_as_printed_in_A1"):
        h = H[nm]; f = lambda v: f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"  # noqa: E731
        print(f"hurricane, {nm}: tau {h['tau_hours']:.0f} h, waiting share {h['waiting_share']:.0%}, time saved {h['saved']:.1f}% | error of the saving: line {f(h['error']['line'])}, m times faster {f(h['error']['faster'])}, nothing {f(h['error']['nothing'])} | signed: line {f(h['signed']['line'])}, faster {f(h['signed']['faster'])} | line minus faster {f(h['line_minus']['faster'])}")
        print(f"   hours with more crews: simulated {f(h['hours']['simulated'])}, line {f(h['hours']['line'])}, m times faster {f(h['hours']['faster'])}; above the 169 h goal in {h['hours']['above_goal']} of 30 | same load: {h['same_load']}")
    print(f"   line error without the plan of 3.9 times the crews: {H['without_the_plan_of_3_9_times']:.1f}")
    (RES / "dm_published_sim.json").write_text(json.dumps(out, indent=1) + "\n")
