"""What gets longer when fewer crews work: the wait for a crew, the drive, or the work? (pool-days of info_ceiling/br_panel.py)

    python -I br_parts.py <year tag> [out.json]

A pool keeps the share m of its weekday crews at weekends (from ordinary days at equal numbers of faults, as in br_crews.py). Elasticity:
the coefficient of log hours on log(1 / m) times weekend, given pool effects, a weekend effect that all pools share and the log size of the
day; weights are faults; the larger standard error of clustering by company and by pool and week.
  parts     that elasticity for the wait for a crew, the drive, the work on site and the hours until repaired. In a queue: 1, 0, 0 and the
            share of waiting. If every repair gets slower: 1 for all of them. If crews do not matter: 0.
  law       the same regression of the delay that the waiting law H = tau + kappa S, fitted to weekdays without crew data, predicts for the
            roster; "gap" = recorded minus law, 90% interval; "halfway" = recorded minus the middle between the law and 1
  checks    a weekend effect for every company; weekend effects that vary with traits of the pool; Thursday and Friday as a false weekend
  shares    the share of waiting read off storm size (the law) and off the time stamps, by pool and by company, weekdays
  strict    the joint regression of br_rival.py when the common weekend effect may grow with the share of waiting"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import br_crews as K


def main(tag, out=None):
    np.seterr(divide="ignore", invalid="ignore"); f = K.days(tag); s = f["new"] / f["usual_new"]; pool, day, w, cell, ut = (f[k] for k in ("pool", "day", "new", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); good = f["ok"] & (f["overlap"] < .25); C, S = np.maximum(f["crews"], 1), np.maximum(f["S"], 1); P = pool.max() + 1; m, tau, kap = (np.full(P, np.nan) for _ in range(3)); ordinary = good & (s >= .7) & (s < 1.3); H = np.maximum(f["hours"], .01)
    for p in range(P):                                                                                                # as in br_crews.weekend
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0]); u = S[k].mean(); t = K.line(S[k] / u, H[k], w[k]); tau[p], kap[p] = t[0], t[1] / u
    use = good & np.isfinite(m)[pool]; M, t, k = (np.nan_to_num(x, nan=1.0)[pool] for x in (m, tau, kap)); h0 = t + k * S; thin = -lg(M); law = lg((t + k * S / M) / h0); Y = {n: lg(np.maximum(f[n], 1 / 60)) for n in ("wait", "travel", "work")} | dict(hours=lg(H))

    def fit(y, z, X, level=1.96):
        b, V = K.ols(y[z], [x[z] for x in X], w[z], pool[z], ut[z]); _, V2 = K.ols(y[z], [x[z] for x in X], w[z], pool[z], pool[z] * 60 + day[z] // 7); return [K.ci(b[j], np.sqrt(max(V[j, j], V2[j, j])), level) for j in range(len(X))]

    def table(z, d=we, extra=()):
        X = [d * thin, d, lg(S), *extra]; g = lambda y, level=1.96: fit(y, z, X, level)[0]; R = {n: g(y) for n, y in Y.items()}; R["work90"], R["wait_minus_work"], R["law"], R["gap90"], R["halfway"] = g(Y["work"], 1.645), g(Y["wait"] - Y["work"]), g(d * law), g(Y["hours"] - d * law, 1.645), g(Y["hours"] - d * (law + thin) / 2)
        return R | dict(common={n: fit(y, z, X)[1] for n, y in Y.items()}) | dict(days=int(z.sum()), special_days=int(d[z].sum()))
    wd = use & (we == 0); a = lambda x, key, z=wd: np.bincount(key[z], (w * x)[z], key.max() + 1); n = a(np.ones_like(H), pool); ps = np.flatnonzero(n > 0); stamps, bylaw = a(np.maximum(f["wait"], 0), pool)[ps] / a(H, pool)[ps], a(k * S, pool)[ps] / a(h0, pool)[ps]; trait = np.zeros((3, P)); trait[0, ps], trait[1, ps], trait[2, ps] = stamps, lg(n[ps] / np.bincount(pool[wd], minlength=P)[ps]), lg(np.maximum(a(f["travel"], pool)[ps] / n[ps], 1 / 60)); trait = [(x[pool] - np.average(x[ps], weights=n[ps])) for x in trait]
    O = dict(tag=tag, pools=len(ps), utilities=len(np.unique(ut[use])), weekend_days=int(we[use].sum()), roster=np.quantile(m[np.isfinite(m)], [.1, .5, .9]).tolist(), hours={n_: float(np.average(np.maximum(f[n_], 0)[wd], weights=w[wd])) for n_ in ("wait", "travel", "work", "hours")}, tau=float(np.average(t[wd], weights=w[wd])))
    O["all days"] = table(use); O["busy days (1.5 times the usual faults)"] = table(use & (s >= 1.5)); O["other days"] = table(use & (s < 1.5))
    O["company weekend effects"] = table(use, extra=[we * (ut == c) for c in np.unique(ut[use])[1:]]); O["weekend effects by traits of the pool"] = table(use, extra=[we * x for x in trait]); false = np.isin(f["weekday"], (3, 4)).astype(float); O["false weekend, Thursday and Friday"] = table(use & (f["weekday"] < 5) & (f["weekday"] >= 1), d=false)
    av = lambda x, e: float(np.average(x, weights=e)); co = np.array([ut[np.flatnonzero(pool == p)[0]] for p in ps]); cs = np.unique(co); g = lambda x: np.array([np.average(x[co == c], weights=n[ps][co == c]) for c in cs]); x1, x2 = g(bylaw), g(stamps)
    O["shares"] = dict(law=float(a(k * S, pool).sum() / a(h0, pool).sum()), stamps=float(a(np.maximum(f["wait"], 0), pool).sum() / a(H, pool).sum()), pools=dict(correlation=float(np.corrcoef(bylaw, stamps)[0, 1]), law_error=av(np.abs(bylaw - stamps), n[ps]), usual_error=av(1 - stamps, n[ps]), law_quantiles=np.quantile(bylaw, [.1, .5, .9]).tolist(), stamps_quantiles=np.quantile(stamps, [.1, .5, .9]).tolist()), companies=dict(n=len(cs), correlation=float(np.corrcoef(x1, x2)[0, 1]), law_error=float(np.abs(x1 - x2).mean()), usual_error=float((1 - x2).mean())))
    share = k * S / h0; c = share - np.average(share[use & (we == 1)], weights=w[use & (we == 1)]); y = lg(H) - lg(h0); O["strict"] = {nm: dict(zip(("law", "usual", "common", "weekend_by_share"), fit(y, z, [we * law, we * thin, we, we * c]))) | dict(zip(("law_as_registered", "usual_as_registered"), fit(y, z, [we * law, we * thin, we])[:2])) for nm, z in (("all days", use), ("busy days (1.5 times the usual faults)", use & (s >= 1.5)))}
    A = O["all days"]; O["passed"] = dict(primary=bool(A["wait_minus_work"][1] > 0 and max(abs(A["work90"][1]), abs(A["work90"][2])) < .15), closer_to_the_law=bool(A["halfway"][2] < 0), price_within_five_points=bool(max(abs(A["gap90"][1]), abs(A["gap90"][2])) < .15))
    r = lambda v: "%6.3f [%6.3f, %6.3f]" % tuple(v); print(tag, O["pools"], "pools of", O["utilities"], "utilities,", O["weekend_days"], "weekend days | roster 10/50/90%", np.round(O["roster"], 2), "| weekday hours", {k_: round(v, 2) for k_, v in O["hours"].items()}, "tau %.2f" % O["tau"])
    for nm in ("all days", "busy days (1.5 times the usual faults)", "other days", "company weekend effects", "weekend effects by traits of the pool", "false weekend, Thursday and Friday"): R = O[nm]; print("  %-40s wait %s drive %s work %s hours %s\n  %-40s law says %s, recorded minus law (90%%) %s, minus halfway %s, wait minus work %s" % (nm, *(r(R[n_]) for n_ in ("wait", "travel", "work", "hours")), "%d days, %d special" % (R["days"], R["special_days"]), r(R["law"]), r(R["gap90"]), r(R["halfway"]), r(R["wait_minus_work"])))
    print("  shares of waiting:", json.dumps(O["shares"])[:700]); [print("  strict,", k_, {q: r(x) for q, x in v.items()}) for k_, v in O["strict"].items()]; print("  ", O["passed"])
    if out: Path(out).write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
