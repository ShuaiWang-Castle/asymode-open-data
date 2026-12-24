"""Does a backlog breed new faults, or only waits? (pool-days of info_ceiling/br_panel.py)

    python -I br_breed.py <year tag> [out.json]

Bad weather brings new faults and a backlog together, so the two go together whatever the cause. The weekend roster moves the backlog
alone: pools that keep fewer crews at weekends (m, from ordinary days, as in br_crews.py) leave more faults without a crew on the next
working morning, 06:00. Compared are the first working day after days off and the working days that follow three working days, within
pool and month, with the faults of the two days before held fixed.
  first      log(1 + faults without a crew at 06:00) on log(1 / m) times first working day
  elasticity of the day's new faults, of the wait for a crew, of the hours to the end and of the work on site with respect to that
             backlog, instrumented by the roster; and, for comparison, as backlog and faults come
  groups     five groups of pools by roster: first working day against the others
Registered (notes/BACKLOG_BREEDS_SCOPE_20261224_ZH.md), 2025: new faults, upper end of the 90% interval below 0.10, and wait for a crew,
lower end of the 95% interval above 0; first stage, lower end of the 95% interval above 0."""
import json, sys
from pathlib import Path
import numpy as np
import br_crews as K
from br_dose import iv


def main(tag, out=None):
    np.seterr(divide="ignore", invalid="ignore"); f = K.days(tag); s = f["new"] / f["usual_new"]; pool, day, w, cell, ut = (f[k] for k in ("pool", "day", "new", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); clean = f["overlap"] < .25; good = f["ok"] & clean; C, S = np.maximum(f["crews"], 1), np.maximum(f["S"], 1); P, T = pool.max() + 1, day.max() + 1; m = np.full(P, np.nan); ordinary = good & (s >= .7) & (s < 1.3)
    for p in range(P):
        q = ordinary & (pool == p)
        if we[q].sum() >= 5: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0])
    X = np.full((2, P, T + 3), np.nan); X[0, pool, day + 3], X[1, pool, day + 3] = we, f["new"]; w1, w2, w3 = (X[0, pool, day + 3 - k] for k in (1, 2, 3)); before = lg(1 + np.nan_to_num(X[1, pool, day + 2]) + np.nan_to_num(X[1, pool, day + 1])); first, mid, second = (w1 == 1), (w1 == 0) & (w2 == 0) & (w3 == 0), (w1 == 0) & (w2 == 1); L = lg(1 / m[pool]); left = lg(1 + f["left"])
    base = (day >= 3) & (day < f["last"] - 5) & clean & np.isfinite(L) & (we == 0) & (f["new"] >= 1); cut = json.load(open(K.DATA / tag / "info.json")).get("stops_in_the_middle", False)
    if cut: end = np.zeros(ut.max() + 1); np.maximum.at(end, ut, f["last"]); base &= end[ut] >= 354                          # of a cut file only the utilities that reach 20 December
    I = lambda b, se, z=1.96: [float(b), float(b - z * se), float(b + z * se)]; Y = dict(new=(lg(np.maximum(f["new"], .5)), 1), wait=(f["logwait"], 3), hours=(f["loghours"], 3), work=(f["logwork"], 3)); O = dict(tag=tag)

    def go(when, z):
        a = when.astype(float); R = {}
        for k, (y, least) in Y.items():
            q = z & (f["new"] >= least); one = np.ones(q.sum()); c = [a[q], before[q]]; b, V = iv(y[q], [left[q], *c], [(a * L)[q], *c], one, cell[q], (ut[q], pool[q] * 60 + day[q] // 7)); se = max(v[0, 0] for v in V) ** .5; g, G = K.ols(y[q], [left[q], *c], one, cell[q], ut[q]); R[k] = dict(elasticity=I(b[0], se), elasticity90=I(b[0], se, 1.645), as_they_come=I(g[0], G[0, 0] ** .5))
            if k == "new": h, U = K.ols(left[q], [(a * L)[q], *c], one, cell[q], ut[q]); R["first"] = I(h[0], U[0, 0] ** .5); R["days"], R["first_days"], R["pools"], R["utilities"] = int(q.sum()), int(a[q].sum()), len(np.unique(pool[q])), len(np.unique(ut[q]))
        return R
    z = base & (first | mid); O["main"] = M = go(first, z); O["placebo, second working day"] = go(second, base & (second | mid)); o = np.argsort(np.where(np.isfinite(m) & np.isin(np.arange(P), pool[z]), m, np.inf))[:M["pools"]]; O["groups"] = []
    for g in np.array_split(o, 5):
        e = {}
        for k, y, least in (("left", left, 1), ("new", Y["new"][0], 1), ("wait", Y["wait"][0], 3)): q = z & np.isin(pool, g) & (f["new"] >= least); b, V = K.ols(y[q], [first[q].astype(float), before[q]], np.ones(q.sum()), cell[q], ut[q]); e[k] = [float(np.exp(i)) for i in I(b[0], V[0, 0] ** .5)]
        O["groups"].append(dict(roster=float(np.median(m[g])), **e))
    O["passed"] = bool(M["first"][1] > 0 and M["new"]["elasticity90"][2] < .10 and M["wait"]["elasticity"][1] > 0); r = lambda v: "%.3f [%.3f, %.3f]" % tuple(v); print(tag, M["pools"], "pools of", M["utilities"], "utilities,", M["days"], "working days,", M["first_days"], "after days off\n  backlog at 06:00 on log(1/m):", r(M["first"]))
    for nm in ("main", "placebo, second working day"): print(" ", nm); [print("    %-6s elasticity %s | 90%% %s | as they come %s" % (k, r(O[nm][k]["elasticity"]), r(O[nm][k]["elasticity90"]), r(O[nm][k]["as_they_come"]))) for k in Y]
    [print("  roster %.2f  first working day over the others: backlog x %s  new faults x %s  wait x %s" % (g["roster"], *(r(g[k]) for k in ("left", "new", "wait")))) for g in O["groups"]]; print("  ", "PASSED" if O["passed"] else "not passed")
    if out: Path(out).write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
