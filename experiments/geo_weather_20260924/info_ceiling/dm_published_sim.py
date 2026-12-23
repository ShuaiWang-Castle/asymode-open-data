"""The waiting line on a simulator that we did not build (exploratory; the table was seen before the check was written).

Walsh, Layton, Wanik and Mellor (Infrastructures 2018, 3, 33; CC BY) built an agent-based model of storm repair with a US utility: crews drive on the
road network, work in shifts and take the nearest outage. Their Table 7 gives the days until the last outage is repaired for three storm sizes and ten
crew levels. We take one crew level as today's, see its three storms only, fit Algorithm 1 (W = outages x days) and read off the days at every other level.

  same load   pairs of cells with the same number of outages per crew: the identity says that they take the same time
  savings     share of days saved when today's crews are multiplied by m, read by the line, against "every repair m times faster" and "no effect"

usage: python dm_published_sim.py
"""
import json

import numpy as np

from line_worlds import line
from probe import RES

CREWS = np.arange(50, 501, 50); SIZE = np.array([1000., 5000., 15000.])
DAYS = np.array([[7.01, 39.31, 120.20], [4.76, 18.96, 59.74], [3.28, 12.47, 39.18], [1.94, 10.66, 29.01], [1.43, 9.25, 22.97], [1.44, 7.81, 19.03], [1.01, 7.13, 16.58], [.97, 6.10, 14.34], [.92, 5.80, 14.00], [.83, 5.38, 11.78]])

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
    (RES / "dm_published_sim.json").write_text(json.dumps(out, indent=1) + "\n")
