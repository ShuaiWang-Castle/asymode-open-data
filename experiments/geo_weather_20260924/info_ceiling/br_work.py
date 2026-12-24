"""Do repairs get harder in larger storms, or do they only wait longer? Exploration on the year 2020 only; set aside, no registered reading followed
(the two departures of br_departures.py answer the question with crews at work).

    python -I br_work.py <year tag> [out.json]

Pool-days of br_panel.py with the definitions of br_crews.py: size s = new faults of the day over the pool's usual number in the month; storm day:
s >= 2.5; busy day: s >= 1.5. For the faults of the day: the wait for a crew, the time that a crew spends on a fault (drive and work on site), and the
work on site alone. eta = elasticity of the crew's time per fault to the number of faults of the day, across days of one kind, pool x month effects,
weights = faults; intervals from 1,000 resamples of companies. The exchange of crews for storm size needs eta = 0; if eta is not zero, what is left of the
customer-hours with m times the crews is m^eta times what the exchange says."""
import json, sys
from pathlib import Path
import numpy as np
import br_crews as K


def main(tag, out=None, draws=1000):
    f = K.days(tag); good = f["ok"] & (f["overlap"] < .25); s = f["new"] / f["usual_new"]; w, cell, ut, pool = f["new"], f["cell"], f["utility"].astype(int), f["pool"]; C = ut.max() + 1; rng = np.random.default_rng(1); U = np.unique(ut[good]); W = [np.bincount(rng.choice(U, len(U)), minlength=C).astype(float) for _ in range(draws)]; lg = lambda v: np.log(np.maximum(v, 1 / 60))  # noqa: E731
    Y = {"wait": lg(f["wait"]), "crew time (drive and work)": lg(f["travel"] + f["work"]), "work on site": lg(f["work"]), "all hours": lg(f["hours"]), "crews of the day": np.log(np.maximum(f["crews"], 1))}; R = dict(tag=tag, companies=len(U))

    def slope(y, x, z):
        c = np.unique(cell[z], return_inverse=True)[1]; n = np.bincount(c, w[z]); dm = lambda v: v - (np.bincount(c, w[z] * v) / n)[c]; a, b, u = dm(x[z]), dm(y[z]), ut[z]; num, den = np.bincount(u, w[z] * a * b, C), np.bincount(u, w[z] * a * a, C); S = np.array([(q @ num) / (q @ den) for q in W]); return [float(num.sum() / den.sum()), *map(float, np.quantile(S, [.025, .05, .95, .975]))]
    for k, z in {"storm days (2.5 times the usual faults)": good & (s >= 2.5), "busy days (1.5 times)": good & (s >= 1.5), "all days": good}.items():
        R[k] = dict(days=int(z.sum()), pools=int(len(np.unique(pool[z]))), faults=int(w[z].sum()), **{q: slope(y, np.log(np.maximum(f["new"], 1)), z) for q, y in Y.items()}); print(k, "| days", R[k]["days"], "pools", R[k]["pools"])
        for q in Y: v = R[k][q]; print("   %-28s %+.3f  90%% [%+.3f, %+.3f]  95%% [%+.3f, %+.3f]" % (q, v[0], v[2], v[3], v[1], v[4]))
    z, o = good & (s >= 2.5), good & (s >= .7) & (s < 1.3); lev = lambda y: (lambda c, a: float(np.average(a[z], weights=w[z])))(0, y - (np.bincount(cell[o], w[o] * y[o], cell.max() + 1) / np.maximum(np.bincount(cell[o], w[o], cell.max() + 1), 1e-9))[cell])  # noqa: E731
    keep = np.isin(cell, np.unique(cell[o])); z = z & keep; R["storm day over ordinary day of the same pool and month"] = {q: float(np.exp(lev(y))) for q, y in Y.items()} | dict(size=float(np.exp(np.average(np.log(s[z]), weights=w[z])))); print({k: round(v, 2) for k, v in R["storm day over ordinary day of the same pool and month"].items()})
    v = R["storm days (2.5 times the usual faults)"]; R["verdict"] = dict(crew_time90_within_015=bool(v["crew time (drive and work)"][2] > -.15 and v["crew time (drive and work)"][3] < .15), wait95_over_05=bool(v["wait"][1] > .5)); R["verdict"]["passed"] = all(R["verdict"].values()); print(R["verdict"])
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
