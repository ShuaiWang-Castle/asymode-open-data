"""Real crews: the weather does not know the weekday, the roster does (pool-days of info_ceiling/br_panel.py).

    python -I br_crews.py <year tag> [out.json]

A pool-day: faults S = new faults of the day + faults left waiting at 06:00; crews C = vehicles on emergency repairs that day; hours out H =
mean hours from the first call to the end of the repair, over the faults of the day. Pools with clean vehicle codes: under 25% of a
vehicle's repairs overlap the one before. Usual level: the pool's median in the same month. Busy day: at least 1.5 times the usual new
faults; ordinary day: 0.7 to 1.3 times. Weekend: Saturday, Sunday and national holidays.
  weekend   the line H = tau + kappa S, fitted per pool to weekdays without crew data, and asked for a storm of size S / m, against the
            recorded hours of busy weekend days; m = the pool's weekend crews over its weekday crews on ordinary days of equal size
  exchange  elasticities of H on S and C on storm days, pool x month effects; the exchange says that they add up to zero"""
import json, sys
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data/interim/aneel"


def days(tag):
    Z = np.load(DATA / tag / "day.npz"); I = json.load(open(DATA / tag / "pools.json")); f = {str(k): Z["x"][:, i] for i, k in enumerate(Z["names"])}; p = f["pool"].astype(int); d = f["day"].astype(int); N = d.max() + 1; f["utility"] = np.unique([i["utility"] for i in I], return_inverse=True)[1][p]
    f["overlap"], f["last"] = np.array([i["overlap"] for i in I])[p], np.array([i["last"] for i in I])[p]; f["S"] = f["new"] + f["left"]; mo = np.minimum(d * 12 // N, 11); f["cell"] = p * 12 + mo; end = np.zeros(f["utility"].max() + 1); np.maximum.at(end, f["utility"], f["last"]); cut = json.load(open(DATA / tag / "info.json")).get("stops_in_the_middle", False)          # of a cut file only the utilities that reach 20 December
    f["ok"] = (end[f["utility"]] >= 354 * cut) & (d >= 3) & (d < f["last"] - 5) & (f["new"] >= 3) & (f["crews"] >= 3) & (f["hours"] > 0)
    live = (d >= 3) & (d < f["last"] - 5)
    for k in ("S", "crews", "new"):
        u = np.full(len(p), np.nan)
        for c in np.unique(f["cell"][live]): z = f["cell"] == c; u[z] = np.median(f[k][z & live])
        f["usual_" + k] = np.maximum(u, 1)
    f["pool"], f["day"] = p, d; f["n_pools"] = len(I); return f


def ols(y, X, w, cell, cl):
    """weighted least squares with cell effects; covariance clustered by cl"""
    c = np.unique(cell, return_inverse=True)[1]; n = np.bincount(c, w); dm = lambda v: v - (np.bincount(c, w * v) / n)[c]; y = dm(y); X = np.stack([dm(x) for x in X], 1); G = np.linalg.inv((X * w[:, None]).T @ X); b = G @ (X * w[:, None]).T @ y; e = y - X @ b; g = np.unique(cl, return_inverse=True)[1]; U = np.stack([np.bincount(g, w * X[:, j] * e) for j in range(X.shape[1])], 1); return b, G @ (U.T @ U) @ G.T


ci = lambda v, s, z=1.96: [float(v), float(v - z * s), float(v + z * s)]


def exchange(f, z):
    w = f["new"][z]; y, s, c = np.log(f["hours"][z]), np.log(f["S"][z]), np.log(f["crews"][z]); cl = f["pool"][z] * 60 + f["day"][z] // 7; b, V = ols(y, [s, c], w, f["cell"][z], cl); a, Va = ols(y, [s], w, f["cell"][z], cl); q, Vq = ols(c, [s], w, f["cell"][z], cl); sd = np.sqrt
    return dict(days=int(z.sum()), faults=int(w.sum()), pools=len(np.unique(f["pool"][z])), size=ci(b[0], sd(V[0, 0])), crews=ci(b[1], sd(V[1, 1])), sum90=ci(b.sum(), sd(V.sum()), 1.645), size_alone=ci(a[0], sd(Va[0, 0])), crews_follow_size=ci(q[0], sd(Vq[0, 0])))


def line(s, H, w, it=50):
    """tau + kappa s >= 0, Poisson fit of the hours of all faults (weights w = faults)"""
    X = np.stack([np.ones_like(s), s], 1); t = np.array([np.average(H, weights=w), 1e-6]); 
    for _ in range(400): mu = X @ t; t = t * ((w * H / mu) @ X) / (w @ X)              # EM steps keep both constants non-negative
    return t


def slope(y, X, w, pool, day, ut):
    """pool effects; the larger of two standard errors, clustered by utility and by pool and week -> first coefficients with 95% limits"""
    b, V = ols(y, X, w, pool, ut); _, V2 = ols(y, X, w, pool, pool * 60 + day // 7); return [ci(x, np.sqrt(max(u, v))) for x, u, v in zip(b, np.diag(V), np.diag(V2))]


def weekend(f, B=2000):
    """A weekend storm meets fewer crews. Does it last as long as the line, fitted to weekday records without crew data, says for a storm of
    size S / m, where m is the share of the crews that the pool keeps at weekends (from ordinary days)?"""
    s = f["new"] / f["usual_new"]; pool, day, w, S, H, cell, ut = (f[k] for k in ("pool", "day", "new", "S", "hours", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); good = f["ok"] & (f["overlap"] < .25); H = np.maximum(H, .01); C = np.maximum(f["crews"], 1); S = np.maximum(S, 1)
    P = pool.max() + 1; m, tau, kap = np.full(P, np.nan), np.full(P, np.nan), np.full(P, np.nan); ordinary, busy = good & (s >= .7) & (s < 1.3), good & (s >= 1.5)
    for p in range(P):
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0]); u = S[k].mean(); t = line(S[k] / u, H[k], w[k]); tau[p], kap[p] = t[0], t[1] / u
    use = np.isfinite(m)[pool]; M, t, k = (np.nan_to_num(x, nan=1.0)[pool] for x in (m, tau, kap)); h0, h1 = t + k * S, t + k * S / M; pred = we * lg(h1 / h0); off = lg(H) - lg(h0); a = lambda z, *X, y=off: slope(y[z], [x[z] for x in X], w[z], pool[z], day[z], ut[z]); z = busy & use; quiet = good & use & (s < .7)
    R = dict(pools=int(len(np.unique(pool[z]))), utilities=int(len(np.unique(ut[z]))), days=int(z.sum()), weekend_days=int(we[z].sum()), weekend_faults=int((w * we)[z].sum()), theta=a(z, pred)[0], theta_free=dict(zip(("slope", "common"), a(z, pred, we))), work_on_site=a(z, we, y=f["logwork"])[0], work_theta=a(z, pred, y=f["logwork"])[0], delay=a(z, we)[0], delay_quiet=a(quiet, we)[0], waiting_share=float(((w * k * S * we)[z]).sum() / ((w * h0 * we)[z]).sum()))
    c = z & (we == 1); av = lambda x, q: float(np.average(x[q], weights=w[q])); R["hours"] = dict(weekday=av(H, z & (we == 0)), weekday_line=av(h0, z & (we == 0)), weekend=av(H, c), line_same_size=av(h0, c), line_smaller_crews=av(h1, c), all_slower=av(h0 / M, c)); R["passed"] = bool(R["theta"][1] > .5 and R["theta"][2] < 1.5)
    o = np.argsort(np.where(np.isin(np.arange(P), pool[z]), m, np.inf))[:R["pools"]]; R["groups"] = []
    for g in np.array_split(o, 5):
        q = z & np.isin(pool, g); y = slope(off[q], [we[q]], w[q], pool[q], day[q], ut[q])[0]; x = slope(lg(C[q]), [we[q], lg(S[q])], w[q], pool[q], day[q], ut[q])[0]; v = slope(f["logwork"][q], [we[q]], w[q], pool[q], day[q], ut[q])[0]; e = lambda r: [float(np.exp(i)) for i in r]; R["groups"].append(dict(roster=av(M, q & (we == 1)), crews=e(x), hours=e(y), line=float(np.exp(av(pred, q & (we == 1)))), work=e(v), weekend_days=int(we[q].sum())))
    return R


def main(tag, out=None):
    f = days(tag); s = f["new"] / f["usual_new"]; good = f["ok"] & (f["overlap"] < .25); R = dict(tag=tag, pools=f["n_pools"]); r = lambda v: "%.2f [%.2f, %.2f]" % tuple(v)
    W = R["weekend"] = weekend(f); print(tag, W["pools"], "pools of", W["utilities"], "utilities,", W["days"], "busy days,", W["weekend_days"], "at weekends\n  theta", r(W["theta"]), "PASSED" if W["passed"] else "not passed", "| with a common weekend effect", r(W["theta_free"]["slope"]), "common", r(W["theta_free"]["common"]), "\n  delay on busy days", r(W["delay"]), "on quiet days", r(W["delay_quiet"]), "| work on site", r(W["work_on_site"]), "| waiting share %.2f" % W["waiting_share"], "\n  hours", {k: round(v, 2) for k, v in W["hours"].items()})
    for g in W["groups"]: print("   roster x %.2f  crews x %s  hours x %s  line x %.2f  work x %s  weekend days %d" % (g["roster"], r(g["crews"]), r(g["hours"]), g["line"], r(g["work"]), g["weekend_days"]))
    R["exchange"] = {k: exchange(f, good & z) for k, z in {"storm days (2.5 times the usual faults)": s >= 2.5, "busy days (1.5 times)": s >= 1.5}.items()}
    for k, v in R["exchange"].items(): print("  %-42s days %6d pools %3d size %s crews %s sum (90%%) %s | size alone %s, crews follow size %s" % (k, v["days"], v["pools"], *(r(v[q]) for q in ("size", "crews", "sum90", "size_alone", "crews_follow_size"))))
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")
    return R


if __name__ == "__main__":
    main(*sys.argv[1:])
