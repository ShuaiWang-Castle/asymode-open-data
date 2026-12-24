"""The same crew pools in two years: what got shorter where crews were added for good, the wait or the work? (br_load.py, br_panel.py)

    python br_years.py build <base tag> <later tag>                          data/interim/aneel/years_<base>_<later>/{day.npz, pools.json}
    python br_years.py read  <base tag> <later tag> <all|without tag> [out.json]     "without occ2024": companies that are not in that file

Pools: consumer-unit sets with at least 100 repairs in both years, grouped as in br_panel.py by the overlap of their vehicles, averaged over
the two years. Only working days. Dose: m = crews of the later year over crews of the base year on ordinary days, at equal numbers of faults.
Elasticity: coefficient of log hours on log(1 / m) times later year, given pool by month effects, a year effect for every company and the log
size of the day; weights are faults; the larger standard error of clustering by company and by pool. In a queue: wait 1, work 0, hours the
share of waiting; if every repair changes: 1 for all; if crews do not matter: 0."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import br_crews as K
import br_panel as B
from br_replicate import plain

COL = "pool later day weekday new left crews hours wait travel work logwait logwork".split()


def shares(s, v, sets):
    """shares of the vehicles in the repairs of each set; depots left out as in br_panel.pools"""
    V, vi = np.unique(v, return_inverse=True); at = np.searchsorted(sets, s); at[at == len(sets)] = 0; k = sets[at] == s; N = np.bincount(at[k] * len(V) + vi[k], minlength=len(sets) * len(V)).reshape(len(sets), len(V)).astype(np.float32); N = N[:, N.sum(0) < 40 * N.sum(0).mean()]; P = N / np.maximum(N.sum(1, keepdims=True), 1); O = np.stack([np.minimum(P[a], P).sum(1) for a in range(len(P))]); return (O + O.T) / 2


def group(Q):
    """sets of both years -> label of the pool"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    big = [np.unique(q["s"], return_counts=True) for q in Q]; sets = np.intersect1d(*(u[c >= 100] for u, c in big))
    if len(sets) < 2: return sets, np.zeros(len(sets), int)
    O = np.mean([shares(q["s"], q["v"], sets) for q in Q], 0); np.fill_diagonal(O, 1); return sets, fcluster(linkage(squareform(np.clip(1 - O, 0, 1), checks=False), "average"), .9, "distance") - 1


def table(q, z, N, wd):
    """day rows of one pool and year, columns of br_panel.utility"""
    a, l, r, e = (q[k][z] for k in "alre"); v = np.unique(q["v"][z], return_inverse=True)[1]; cap = lambda x: np.minimum(x, np.percentile(x, 99.9)); W, D, H, J = cap(l - a), cap(r - l), cap(e - a), cap(e - r); lg = lambda x: np.log(x + 5); dy = lambda x: ((x / 60 - B.SHIFT) // 24).astype(int); d = dy(a); u = (d >= 0) & (d < N); cnt = np.bincount(d[u], minlength=N).astype(float); M = lambda x: np.bincount(d[u], x[u], minlength=N) / np.maximum(cnt, 1); act = np.zeros((v.max() + 1, N), bool); d0, d1 = dy(l), dy(e)
    for w in range(4): k = d0 + w; g = (k <= d1) & (k >= 0) & (k < N); act[v[g], k[g]] = True
    edge = (np.arange(N) * 24 + B.SHIFT) * 60.0; left = np.searchsorted(np.sort(a), edge) - np.searchsorted(np.sort(l), edge); return np.stack([np.arange(N), wd, cnt, left, act.sum(0).astype(float), M(H) / 60, M(W) / 60, M(D) / 60, M(J) / 60, M(lg(W)), M(lg(J))], 1), dict(overlap=B.overlap(l, e, v), last=int(np.percentile(a, 99.99) // 1440), repairs=int(z.sum()), vehicles=int(v.max() + 1))


def company(job):
    name, files = job; Q, cal = [], []
    for tag, i in files:
        y = int(tag[3:7]); N = (date(y + 1, 1, 1) - date(y, 1, 1)).days; wd = np.where(np.isin(np.arange(N), B.holidays(y)), 7, (np.arange(N) + date(y, 1, 1).weekday()) % 7); Q.append(B.repairs(dict(np.load(B.DATA / tag / f"{i:03d}.npz")), N * 24)); cal.append((N, wd))
    if any(q is None or len(q["a"]) < B.LEAST for q in Q): return name, []
    sets, lab = group(Q); out = []
    for p in range(lab.max() + 1 if len(lab) else 0):
        z = [np.isin(q["s"], sets[lab == p]) for q in Q]
        if min(k.sum() for k in z) >= B.LEAST: out.append([table(q, k, *c) for q, k, c in zip(Q, z, cal)] + [int((lab == p).sum())])
    return name, out


def build(base, later, workers=2):
    jobs = {}
    for tag in (base, later):
        J = json.load(open(B.DATA / tag / "info.json")); A = J["agents"][:-1] if J.get("stops_in_the_middle") else J["agents"]
        for i, a in enumerate(A): jobs.setdefault(plain(a), []).append((tag, i))
    jobs = [(k, v) for k, v in sorted(jobs.items()) if [t for t, _ in v] == [base, later]]; X, I = [], []
    with ProcessPoolExecutor(workers) as ex:
        for name, pools in ex.map(company, jobs):
            for t0, t1, n in pools:
                for j, (x, _) in enumerate((t0, t1)): X.append(np.concatenate([np.full((len(x), 1), len(I)), np.full((len(x), 1), j), x], 1))
                I.append(dict(utility=name, sets=n, years=[t0[1], t1[1]]))
    out = B.DATA / f"years_{base}_{later}"; out.mkdir(exist_ok=True); np.savez(out / "day.npz", x=np.concatenate(X), names=np.array(COL)); json.dump(I, open(out / "pools.json", "w"), ensure_ascii=False, indent=0); print(base, later, len(I), "pools of", len({i["utility"] for i in I}), "companies,", len(jobs), "companies in both files")


def read(base, later, who="all", out=None):
    np.seterr(divide="ignore", invalid="ignore"); D = B.DATA / f"years_{base}_{later}"; Z = np.load(D / "day.npz"); I = json.load(open(D / "pools.json")); f = {str(k): Z["x"][:, i] for i, k in enumerate(Z["names"])}; pool, day, yr = (f[k].astype(int) for k in ("pool", "day", "later")); names = np.array([i["utility"] for i in I]); keep = np.ones(len(I), bool); lg = np.log
    if who.startswith("without"): J = json.load(open(B.DATA / who.split()[1] / "info.json")); keep = ~np.isin(names, [plain(a) for a in J["agents"]])
    ut = np.unique(names, return_inverse=True)[1][pool]; N = np.array([366 if int(t[3:7]) % 4 == 0 else 365 for t in (base, later)])[yr]; month = np.minimum(day * 12 // N, 11); last = np.array([[y["last"] for y in i["years"]] for i in I])[pool, yr]; cut = json.load(open(B.DATA / later / "info.json")).get("stops_in_the_middle", False)
    clean = np.array([max(y["overlap"] for y in i["years"]) < .25 for i in I]); live = (day >= 3) & (day < last - 5); usual = np.full(len(pool), np.nan); key = pool * 24 + yr * 12 + month
    for c in np.unique(key[live]): z = key == c; usual[z] = max(np.median(f["new"][z & live]), 1)
    S, C, H = np.maximum(f["new"] + f["left"], 1), np.maximum(f["crews"], 1), np.maximum(f["hours"], .01); s = f["new"] / usual; good = live & (keep & clean)[pool] & (f["weekday"] < 5) & (f["new"] >= 3) & (f["crews"] >= 3) & (f["hours"] > 0); w = f["new"]; P = len(I); m, tau, kap = (np.full(P, np.nan) for _ in range(3)); cell = pool * 12 + month; ordinary = good & (s >= .7) & (s < 1.3); y1 = yr.astype(float)
    for p in range(P):
        q, k = ordinary & (pool == p), good & (yr == 0) & (pool == p)
        if min(y1[q].sum(), (1 - y1[q]).sum()) >= 15 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [y1[q], lg(S[q])], w[q], cell[q], cell[q])[0][0]); u = S[k].mean(); t = K.line(S[k] / u, H[k], w[k]); tau[p], kap[p] = t[0], t[1] / u
    use = good & np.isfinite(m)[pool]; M, t, k = (np.nan_to_num(x, nan=1.0)[pool] for x in (m, tau, kap)); thin = -lg(M); h0 = t + k * S; law = lg((t + k * S / M) / h0); Y = {n: lg(np.maximum(f[n], 1 / 60)) for n in ("wait", "travel", "work")} | dict(hours=lg(H)); firm = [y1 * (ut == c) for c in np.unique(ut[use])]; one = [y1]; b0 = use & (yr == 0); nb = np.bincount(pool[b0], w[b0], P); lev = {n: np.bincount(pool[b0], (w * v)[b0], P) / np.maximum(nb, 1e-9) for n, v in Y.items()}

    def fit(y, z, X, level=1.96):
        b, V = K.ols(y[z], [x[z] for x in X], w[z], cell[z], ut[z]); _, V2 = K.ols(y[z], [x[z] for x in X], w[z], cell[z], pool[z]); return K.ci(b[0], np.sqrt(max(V[0, 0], V2[0, 0])), level)

    def rows(z, X):
        R = {n: fit(y, z, [y1 * thin, lg(S), *X]) for n, y in Y.items()}; g = lambda y, level=1.96: fit(y, z, [y1 * thin, lg(S), *X], level); return R | dict(work90=g(Y["work"], 1.645), wait_minus_work=g(Y["wait"] - Y["work"]), law=g(y1 * law), gap90=g(Y["hours"] - y1 * law, 1.645), halfway=g(Y["hours"] - y1 * (law + thin) / 2), crews=g(lg(C)))
    ps = np.unique(pool[use]); c0 = np.array([ut[np.flatnonzero(pool == p)[0]] for p in ps]); x = lg(m[ps]); xc = x - np.array([np.average(x[c0 == c], weights=nb[ps][c0 == c]) for c in c0]); av = lambda n, z: float(np.average(np.maximum(f[n], 0)[z], weights=w[z])); O = dict(base=base, later=later, who=who, pools=len(ps), companies=len(np.unique(c0)), companies_with_several=int((np.unique(c0, return_counts=True)[1] > 1).sum()), days=int(use.sum()), m=np.quantile(m[ps], [.1, .25, .5, .75, .9]).tolist(), more_crews=float((m[ps] > 1).mean()), sd_log_m=float(x.std()), sd_log_m_within_company=float(xc.std()), hours={n: [av(n, use & (yr == j)) for j in (0, 1)] for n in ("wait", "travel", "work", "hours")}, crews_followed_waits=float(np.corrcoef(x, lev["wait"][ps])[0, 1]))
    O["company year effects"] = rows(use, firm); O["one year effect"] = rows(use, one); O["and mean reversion"] = rows(use, firm + [y1 * lev[n][pool] for n in ("wait", "work")]); O["busy days (1.5 times the usual faults)"] = rows(use & (s >= 1.5), firm); O["other days"] = rows(use & (s < 1.5), firm)
    r = lambda v: "%6.3f [%6.3f, %6.3f]" % tuple(v); print({k_: (v if not isinstance(v, float) else round(v, 3)) for k_, v in O.items() if not isinstance(v, dict) or k_ == "hours"})
    for nm in ("company year effects", "one year effect", "and mean reversion", "busy days (1.5 times the usual faults)", "other days"): R = O[nm]; print("  %-40s wait %s drive %s work %s hours %s\n  %-40s law says %s, recorded minus law (90%%) %s, minus halfway %s, wait minus work %s" % (nm, *(r(R[n_]) for n_ in ("wait", "travel", "work", "hours")), "", r(R["law"]), r(R["gap90"]), r(R["halfway"]), r(R["wait_minus_work"])))
    if out: Path(out).write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": dict(build=build, read=read)[sys.argv[1]](*sys.argv[2:])
