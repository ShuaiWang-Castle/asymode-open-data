"""Two-flow check 2 (notes/TWO_FLOW_VALIDATION_SCOPE_20261221_ZH.md): recorded outage incidents with start and end times
(UK Power Networks IIS restoration stages, CC BY 4.0). Does the neighbours' repair backlog slow repair, and does it add damage?
No forecasting model is involved.

Jobs: incidents with network damage, at least one customer interrupted and a site coordinate. Open: started, not ended, age <= 120 h.
Repair: discrete-time hazard of a job's end, ages 1-120 h. Damage: new jobs per site and hour. Both Poisson with site and
calendar-hour effects and the same six regressors, on loaded area-hours (open jobs of the licence area >= 2 x its median).
Calm hours (damage only): no weather-coded incident at any other site within 50 km from 3 h before to 3 h after the hour.

usage: python tf2_ukpn.py design | sim <world> <rep> | simperm|simside <world> <reps> | dev|locked|all repair|damage|profile
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import t as student

from probe import RES, ROOT

CSV = ROOT / "data" / "raw" / "ukpn" / "ukpn-iis.csv"
COLS = ["inc", "stage", "s", "e", "n", "reint", "mei", "cause", "ccause", "dmg", "ee", "icount", "excl", "eeadd", "area", "yr", "uid", "sub", "site", "xy"]
DEV, LOCK = ("2021-22", "2022-23", "2023-24"), ("2024-25",)
AGE_MAX, NEAR, FAR, LOAD, GAP, OLD, CALM = 120, 50.0, 150.0, 2.0, 24, 3, 3
AGE_BINS = np.array([1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72])
WEATHER = {"6", "21", "23", "24", "25", "A1"}      # cause codes >= 4 x more frequent on storm days (counts only, both damage flags)
REG = ["own new 3 h", "0-50 km new 3 h", "50-150 km new 3 h", "own backlog", "0-50 km backlog", "50-150 km backlog"]
KEY, SEED, NPERM, MARGIN = 4, 20261221, 200, 0.10
AGEING = {"71", "57", "53", "55", "50", "75", "54", "98"}      # cause codes < 2 x more frequent on storm days (counts only)


def load(years):
    d = pd.read_csv(CSV, encoding="utf-8-sig", low_memory=False); d.columns = COLS; d = d[d.yr.isin(years) & d.xy.notna()].copy()
    for c in ("s", "e"):
        d[c] = pd.to_datetime(d[c], utc=True).dt.tz_localize(None)
    d["n1"] = d.n.where(d.reint != "Y", 0); d["ch"] = d.n * np.minimum((d.e - d.s).dt.total_seconds() / 3600, AGE_MAX); d["cause"] = d.cause.astype(str).str.lstrip("0")
    j = d.groupby("inc").agg(s=("s", "min"), e=("e", "max"), n=("n1", "sum"), ch=("ch", "sum"), dmg=("dmg", "max"), area=("area", "first"), xy=("xy", "first"),
                             mei=("mei", "first"), cause=("cause", "first"), yr=("yr", "first")).reset_index()
    jobs = j[(j.dmg == 1) & (j.n > 0)].reset_index(drop=True); jobs.attrs["stages"] = d.loc[d.inc.isin(set(jobs.inc)) & (d.n > 0), ["inc", "s", "e", "n", "xy", "mei"]].reset_index(drop=True)
    return jobs, j[j.cause.isin(WEATHER)].reset_index(drop=True)


def counts(a, hs, J, T):
    c = np.zeros((J, T), np.float32); ok = (np.floor(hs) >= 0) & (np.floor(hs) < T); np.add.at(c, (a[ok], np.floor(hs[ok]).astype(int)), 1); return c


def opened(G, delay):
    """Jobs open at the start of each hour that started more than `delay` h ago (hour resolution)."""
    st = np.floor(G["hs"]).astype(int) + 1; en = np.minimum(np.ceil(G["he"]).astype(int), st + AGE_MAX); st = st + delay
    d = np.zeros((G["J"], G["T"] + AGE_MAX + 8), np.float32); m = en > st; np.add.at(d, (G["a"][m], st[m]), 1); np.add.at(d, (G["a"][m], en[m]), -1)
    return np.cumsum(d, 1)[:, :G["T"]]


def grid(j, wx):
    t0 = j.s.min().floor("h"); hs = ((j.s - t0) / pd.Timedelta(hours=1)).to_numpy(); he = ((j.e - t0) / pd.Timedelta(hours=1)).to_numpy()
    sites = pd.Index(sorted(j.xy.unique())); T = int(np.ceil(hs.max())) + 1; J = len(sites); a = sites.get_indexer(j.xy)
    ll = pd.Series(sites).str.split(",", expand=True).astype(float).to_numpy(); area = j.drop_duplicates("xy").set_index("xy").area.reindex(sites).to_numpy()
    v = wx[wx.xy.isin(sites)]; W = counts(sites.get_indexer(v.xy), ((v.s - t0) / pd.Timedelta(hours=1)).to_numpy(), J, T)
    G = dict(t0=t0, hs=hs, he=he, a=a, T=T, J=J, ll=ll, area=area, W=W); G["new"] = counts(a, hs, J, T); return G


def dist(ll):
    la, lo = np.radians(ll[:, 0]), np.radians(ll[:, 1])
    q = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def near(D):
    return ((D <= NEAR) & ~np.eye(len(D), dtype=bool)).astype(np.float32)


def loaded(G):
    """Loaded area-hours, and episodes: loaded hours of any area joined over gaps up to GAP h."""
    N = opened(G, 0); L = np.zeros((G["J"], G["T"]), bool); anyl = np.zeros(G["T"], bool); med = {}
    for r in np.unique(G["area"]):
        m = G["area"] == r; q = N[m].sum(0); med[r] = float(np.median(q)); l = q >= LOAD * med[r]; L[m] = l; anyl |= l
    idx = np.flatnonzero(anyl); ep = np.full(G["T"], -1); ep[idx] = np.concatenate([[0], np.cumsum(np.diff(idx) > GAP)])
    return L, ep, med


def window(c, lo, hi):
    """Sum over hours t + lo .. t + hi."""
    C = np.cumsum(np.pad(c, ((0, 0), (1, 0))), 1); T = c.shape[1]; t = np.arange(T); return C[:, np.clip(t + hi + 1, 0, T)] - C[:, np.clip(t + lo, 0, T)]


def features(G, D):
    """The same six regressors for both flows at the start of each hour; backlog = open jobs that started more than OLD h ago."""
    rec, old = window(G["new"], -3, -1), opened(G, OLD); A = near(D); B = ((D > NEAR) & (D <= FAR)).astype(np.float32)
    return [rec, A @ rec, B @ rec, old, A @ old, B @ old]


class Absorb:
    """Exact weighted two-way (site, hour) demeaning through the Schur complement on the sites."""

    def __init__(self, w, a, h, nA, nH):
        W = np.bincount(a * nH + h, w, nA * nH).reshape(nA, nH); self.wh = np.maximum(W.sum(0), 1e-300); self.W, self.a, self.h, self.n, self.w = W, a, h, (nA, nH), w
        S = np.diag(W.sum(1)) - (W / self.wh) @ W.T; c = np.trace(S) / nA; self.F = cho_factor(S + c * (1e-10 * np.eye(nA) + 1.0 / nA))

    def __call__(self, V):
        nA, nH = self.n; out = np.empty_like(V)
        va = np.column_stack([np.bincount(self.a, self.w * v, nA) for v in V.T]); vh = np.column_stack([np.bincount(self.h, self.w * v, nH) for v in V.T])
        al = cho_solve(self.F, va - (self.W / self.wh) @ vh); ga = (vh - self.W.T @ al) / self.wh[:, None]
        for k in range(V.shape[1]):
            out[:, k] = V[:, k] - al[self.a, k] - ga[self.h, k]
        return out


def ppml(y, X, a, h, cl, it=40, v=None):
    """Poisson pseudo-likelihood with site and hour effects and an episode-cluster sandwich; v: weights (customers)."""
    v = np.ones(len(y)) if v is None else v.astype(float); y = y * v
    while True:                                                                      # drop sites and hours without an event
        k = (np.bincount(h, y, h.max() + 1)[h] > 0) & (np.bincount(a, y, a.max() + 1)[a] > 0)
        if k.all():
            break
        y, X, a, h, cl, v = y[k], X[k], a[k], h[k], cl[k], v[k]
    ua, a = np.unique(a, return_inverse=True); uh, h = np.unique(h, return_inverse=True); nA, nH = len(ua), len(uh)
    X = X.astype(float) - X.mean(0); sd = X.std(0); sd[sd == 0] = 1; X = X / sd; off = np.log(v); mu = .5 * (y + v * y.sum() / v.sum()); eta = np.log(mu); b0 = np.full(X.shape[1], np.inf)
    for _ in range(it):
        z = eta - off + (y - mu) / mu; R = Absorb(mu, a, h, nA, nH)(np.column_stack([z, X])); Xt = R[:, 1:]; Xw = Xt * mu[:, None]
        H = Xw.T @ Xt; b = np.linalg.pinv(H, 1e-9, True) @ (Xw.T @ R[:, 0]); eta = off + np.clip(z - (R[:, 0] - Xt @ b), -25, 8); mu = np.exp(eta)
        if np.abs(b - b0).max() < 1e-5:
            break
        b0 = b
    u, c = np.unique(cl, return_inverse=True); S = np.column_stack([np.bincount(c, Xt[:, k] * (y - mu), len(u)) for k in range(X.shape[1])])
    Hi = np.linalg.pinv(H, 1e-9, True); V = Hi @ (S.T @ S) @ Hi * len(u) / (len(u) - 1); w = np.bincount(c, y)
    return dict(b=b / sd, se=np.sqrt(np.diag(V)) / sd, G=float(w.sum() ** 2 / (w ** 2).sum()), n=len(y), events=float(y.sum()), mu=mu, y=y, X=X, a=a, h=h, cl=cl, ua=ua, uh=uh)


def calm_hours(G, D):
    return (near(D) @ window(G["W"], -CALM, CALM)) < .5


def damage_rows(G, F, L, ep, D, calm=True, new=None):
    a, h = np.nonzero(L & calm_hours(G, D) if calm else L); return (G["new"] if new is None else new)[a, h].astype(float), np.column_stack([np.log1p(f[a, h]) for f in F]), a, h, ep[h]


def repair_rows(G, F, L, ep, j=None, sel=None, start=None, idx=False):
    """sel: jobs kept; start: a field read at the start hour of each job and added as a control (severity)."""
    t1 = np.ceil(G["hs"] + 1).astype(int); t2 = np.minimum(np.ceil(G["he"]).astype(int) - 1, np.floor(G["hs"] + AGE_MAX).astype(int)); t2 = np.minimum(t2, G["T"] - 1)
    k = np.maximum(t2 - t1 + 1, 0); i = np.repeat(np.arange(len(k)), k); h = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k) + np.repeat(t1, k); a = G["a"][i]
    m = L[a, h] if sel is None else L[a, h] & sel[i]; i, h, a = i[m], h[m], a[m]; y = (G["he"][i] <= h + 1).astype(float); age = h - G["hs"][i]
    X = [np.log1p(np.maximum(f[a, h] - (q == 3) * (np.floor(G["hs"][i]) + 1 + OLD <= h), 0)) for q, f in enumerate(F)]     # own backlog without the job itself
    X[0] = np.log1p(np.maximum(F[0][a, h] - (np.floor(G["hs"][i]) >= h - 3), 0)); g = np.digitize(age, AGE_BINS); C = [(g == q) for q in range(2, len(AGE_BINS) + 1)]
    if j is not None:
        mei = j.mei.astype(str).str.lstrip("0"); code = mei.value_counts().index[:15].get_indexer(mei)[i]; c = np.digitize(j.n.to_numpy(float), [2, 21, 201])[i]
        C += [code == q for q in range(1, 15)] + [code == -1] + [c == q for q in (1, 2, 3)]
    C = [x.astype(float) for x in C if 20 < x.sum() < len(x) - 20]
    if start is not None:
        C.append(np.log1p(start[a, np.floor(G["hs"][i]).astype(int)]))
    rows = (y, np.column_stack(X + C), a, h, ep[h]); return (rows, i) if idx else rows


def boundary(G, D, rows, old, keep=None):
    """How much does an open job across a licence-area boundary count, relative to one on the same side within the same 50 km? The load is
    B_same + phi B_other. No boundary (phi = 1): the share z1 = B_other / (1 + B_same + B_other) has no effect beyond log(1 + B_same + B_other);
    its coefficient is beta (phi - 1). No effect across the boundary (phi = 0): z0 = B_other / (1 + B_same) beyond log(1 + B_same); beta phi."""
    y, X, a, h, cl = rows; A = near(D); same = G["area"][:, None] == G["area"][None]
    if keep is not None:                                                             # drop the sites of one licence area, as jobs and as neighbours
        A = A * keep[:, None] * keep[None]; m = keep[a]; y, X, a, h, cl = y[m], X[m], a[m], h[m], cl[m]
    s_, o_ = ((A * same) @ old)[a, h].astype(float), ((A * ~same) @ old)[a, h].astype(float); Z = np.delete(X, KEY, 1); K = Z.shape[1]; out = {}
    for name, x, z in (("no boundary (phi = 1)", np.log1p(s_ + o_), o_ / (1 + s_ + o_)), ("nothing across (phi = 0)", np.log1p(s_), o_ / (1 + s_))):
        f = ppml(y, np.column_stack([Z, x, z]), a, h, cl); out[name] = dict(load=ci(f, K), extra=ci(f, K + 1), events=f["events"], episodes=f["G"])
    dev = []
    for phi in np.arange(0, 1.51, .1):
        f = ppml(y, np.column_stack([Z, np.log1p(s_ + phi * o_)]), a, h, cl); dev.append(2 * float((np.where(f["y"] > 0, f["y"] * np.log(np.maximum(f["y"], 1e-300) / f["mu"]), 0) - (f["y"] - f["mu"])).sum()))
    out["phi_best"] = float(np.arange(0, 1.51, .1)[int(np.argmin(dev))]); out["deviance_minus_best"] = [round(v - min(dev), 2) for v in dev]; return out


def side(G, D, rows, old, keep=None):
    """Other-side share of the 50 km load, z = B_other / (1 + B_same + B_other), beyond log(1 + B_same + B_other): does it matter on which side of the
    licence-area boundary the open jobs are? Weather is the same on both sides; crews and the distribution network are not shared across it."""
    y, X, a, h, cl = rows; A = near(D); same = G["area"][:, None] == G["area"][None]
    if keep is not None:
        A = A * keep[:, None] * keep[None]; m = keep[a]; y, X, a, h, cl = y[m], X[m], a[m], h[m], cl[m]
    s_, o_ = ((A * same) @ old)[a, h].astype(float), ((A * ~same) @ old)[a, h].astype(float); Z = np.delete(X, KEY, 1); K = Z.shape[1]
    f = ppml(y, np.column_stack([Z, np.log1p(s_ + o_), o_ / (1 + s_ + o_)]), a, h, cl)
    return dict(load=ci(f, K), share=ci(f, K + 1), share90=ci(f, K + 1, .90), events=f["events"], episodes=f["G"])


def customers(j, G, D, L, ep, F):
    """The model's unit: customers restored per hour. Stage-level hazard weighted by the customers of the stage (capped at the 99% point), with the
    neighbours' backlog in jobs, and in customers."""
    st = j.attrs["stages"]; t0 = G["t0"]; site = j.drop_duplicates("inc").set_index("inc"); a = pd.Series(G["a"], index=j.inc).reindex(st.inc).to_numpy(); hr = lambda c: ((st[c] - t0) / pd.Timedelta(hours=1)).to_numpy()  # noqa: E731
    H = dict(G, hs=np.maximum(hr("s"), 0), he=hr("e"), a=a); n = np.minimum(st.n.to_numpy(float), np.quantile(st.n, .99)); jj = pd.DataFrame(dict(mei=st.mei.astype(str), n=st.n))
    rows, w = repair_rows(H, F, L, ep, jj, idx=True); f = ppml(*rows, v=n[w]); out = {"customers, backlog in jobs": rec(f)}
    s0 = np.floor(H["hs"]).astype(int) + 1; en = np.minimum(np.ceil(H["he"]).astype(int), s0 + AGE_MAX); s0 = s0 + OLD; d = np.zeros((G["J"], G["T"] + AGE_MAX + 8)); m = en > s0
    np.add.at(d, (a[m], s0[m]), st.n.to_numpy(float)[m]); np.add.at(d, (a[m], en[m]), -st.n.to_numpy(float)[m]); C = near(D) @ np.maximum(np.cumsum(d, 1)[:, :G["T"]], 0).astype(np.float32)
    y, X, aa, h, cl = rows; X = X.copy(); X[:, KEY] = np.log1p(C[aa, h]); out["customers, backlog in customers"] = rec(ppml(y, X, aa, h, cl, v=n[w])); return out


def permuted(G, D, rows, field, B, rng, group):
    """One-step key coefficient [column 0], its episode-cluster score statistic [1] and the residual spread of the ring [2], for the real ring
    (first row) and for rings built after permuting the coordinates of the sites within `group` (all sites, or each licence area);
    weights and the other regressors fixed at the fit without the key regressor."""
    y, X, a, h, cl = rows; f = ppml(y, np.delete(X, KEY, 1), a, h, cl); ab = Absorb(f["mu"], f["a"], f["h"], len(f["ua"]), len(f["uh"])); w = f["mu"]
    Z = ab(np.column_stack([f["X"], (f["y"] - w) / w])); r, Z = Z[:, -1], Z[:, :-1]; ZZ = np.linalg.pinv((Z * w[:, None]).T @ Z, 1e-9, True); A0 = near(D); out = []; c = np.unique(f["cl"], return_inverse=True)[1]
    for q in range(B + 1):
        p = np.arange(G["J"])
        for u in np.unique(group) if q else ():
            m = np.flatnonzero(group == u); p[m] = rng.permutation(m)
        x = np.log1p((A0[np.ix_(p, p)][f["ua"]] @ field[:, f["uh"]])[f["a"], f["h"]]).astype(float)[:, None]; x = ab(x - x.mean()); x = x - Z @ (ZZ @ ((Z * w[:, None]).T @ x))
        q_ = np.bincount(c, w * x[:, 0] * r); v = (w * x[:, 0] ** 2).sum(); out.append((q_.sum() / v, q_.sum() / np.sqrt((q_ ** 2).sum()), np.sqrt(v / w.sum())))
    return np.array(out)


def ranks(q, sign):
    """Rank of the real ring among the permuted ones, one-sided in the direction `sign`: raw coefficient (as registered) and score statistic."""
    p = [float((1 + (sign * q[1:, k] >= sign * q[0, k]).sum()) / len(q)) for k in (0, 1)]
    return dict(coefficient=round(float(q[0, 0]), 3), coefficient_null_mean=round(float(q[1:, 0].mean()), 3), p_coefficient=p[0], statistic=round(float(q[0, 1]), 2),
                statistic_null_mean=round(float(q[1:, 1].mean()), 2), p_statistic=p[1], ring_spread_real=round(float(q[0, 2]), 3), ring_spread_null=round(float(q[1:, 2].mean()), 3))


def ci(f, k=KEY, level=.95):
    q = student.ppf(.5 + level / 2, max(f["G"] - 1, 2)) * f["se"][k]; return [float(f["b"][k]), float(f["b"][k] - q), float(f["b"][k] + q)]


def show(tag, f):
    print(f"{tag}: rows {f['n']}, events {f['events']:.0f}, sites {len(f['ua'])}, hours {len(f['uh'])}, effective episodes {f['G']:.1f}")
    print("   " + "; ".join(f"{r} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for r, v in ((r, ci(f, k)) for k, r in enumerate(REG))), flush=True)


def simulate(world, ll, area, rng, K=16, H=110):
    """Known truth on the real sites: a moving, spatially correlated gust field drives weather-coded damage and transients on top of a constant
    base rate; repair per job may slow with the 0-50 km backlog (congestion) and base damage may grow with it (contagion)."""
    J = len(ll); D = dist(ll); A = near(D); Lc = np.linalg.cholesky(np.exp(-(D / 60) ** 2) + 1e-6 * np.eye(J)); size = rng.gamma(2, .5, J)
    A_, S_, E_, WA, WS = [], [], [], [], []; off = 0
    for _ in range(K):
        z = Lc @ rng.standard_normal(J); c0 = rng.uniform([50.5, -1.5], [53, 1]); v = rng.normal(0, .06, 2); amp = rng.uniform(2.6, 4.2); oa, os = np.zeros(0, int), np.zeros(0)
        for t in range(H):
            z = .9 * z + .436 * (Lc @ rng.standard_normal(J)); c = c0 + v * t
            g = amp * np.exp(-((ll[:, 0] - c[0]) ** 2 / .5 + (ll[:, 1] - c[1]) ** 2 / 1.5)) * np.exp(-((t - 24) / 9) ** 2) + .5 * z * np.exp(-((t - 24) / 14) ** 2)
            b = A @ np.bincount(oa, minlength=J); w = .003 * size * np.maximum(np.exp(1.35 * g) - 1, 0); base = .003 * size * (1 + (.03 * b if world == "contagion" else 0))
            hz = .1 / (1 + (.03 * b if world == "congestion" else 0)) * np.ones(J); done = rng.random(len(oa)) < hz[oa]
            A_.append(oa[done]); S_.append(os[done] + off); E_.append(off + t + rng.random(done.sum())); oa, os = oa[~done], os[~done]
            nw = rng.poisson(np.minimum(w, 5)); nb = rng.poisson(np.minimum(base, 5)); s_ = np.repeat(np.arange(J), nw + nb); oa = np.concatenate([oa, s_]); os = np.concatenate([os, t + rng.random(len(s_))])
            tr = np.repeat(np.arange(J), nw + rng.poisson(np.minimum(.5 * w, 5))); WA.append(tr); WS.append(np.full(len(tr), off + t + .5))
        A_.append(oa); S_.append(os + off); E_.append(np.full(len(oa), off + H - .01)); off += H + 40
    a, hs, he = np.concatenate(A_), np.concatenate(S_), np.concatenate(E_); he = np.maximum(he, hs + .05)
    G = dict(hs=hs, he=he, a=a, T=off, J=J, ll=ll, area=area, W=counts(np.concatenate(WA), np.concatenate(WS), J, off)); G["new"] = counts(a, hs, J, off)
    L = np.zeros((J, off), bool); L[:, np.arange(off) % (H + 40) < H - 1] = True; return G, L, np.repeat(np.arange(K), H + 40)


def sim(world, rep):
    j, wx = load(("2021-22",)); G0 = grid(j, wx); G, L, ep = simulate(world, G0["ll"], G0["area"], np.random.default_rng(SEED + int(rep))); D = dist(G["ll"]); F = features(G, D)
    r = ppml(*repair_rows(G, F, L, ep)); d0 = ppml(*damage_rows(G, F, L, ep, D, False)); d1 = ppml(*damage_rows(G, F, L, ep, D, True)); s = lambda f: "%+.3f [%+.3f, %+.3f]" % tuple(ci(f))  # noqa: E731
    print(f"simulated {world} #{rep}: repair {s(r)} | damage, all hours {s(d0)} | damage, calm hours {s(d1)} ({d1['events']:.0f} events, {len(d1['uh'])} hours); jobs {len(G['hs'])}", flush=True)


def prepare(years):
    j, wx = load(years); G = grid(j, wx); L, ep, med = loaded(G); D = dist(G["ll"]); return j, G, L, ep, med, D, features(G, D)


def rec(f):
    return dict(key=ci(f), key90=ci(f, level=.90), se=float(f["se"][KEY]), rows=f["n"], events=f["events"], episodes=f["G"], all={r: ci(f, k) for k, r in enumerate(REG)})


def repair(years, tag):
    j, G, L, ep, med, D, F = prepare(years); R = {}; line = lambda n: print(f"{n}: " + "%+.3f [%+.3f, %+.3f]" % tuple(R[n]["key"]) + f", events {R[n]['events']:.0f}, episodes {R[n]['episodes']:.1f}", flush=True)  # noqa: E731
    rows = repair_rows(G, F, L, ep, j); f = ppml(*rows); R["primary"] = rec(f); show("repair, loaded hours", f)
    for name, grp in (("permuted over all sites", np.zeros(G["J"], int)), ("permuted within licence areas", G["area"])):
        R[name] = ranks(permuted(G, D, rows, F[KEY], NPERM, np.random.default_rng(SEED), grp), -1); print(name, R[name], flush=True)
    n = j.n.to_numpy(float); cause = j.cause.to_numpy(str)
    R["severity control"] = rec(ppml(*repair_rows(G, F, L, ep, j, start=F[KEY]))); line("severity control")
    R["calm hours"] = rec(ppml(*repair_rows(G, F, L & calm_hours(G, D), ep, j))); line("calm hours")
    R["jobs not coded as weather"] = rec(ppml(*repair_rows(G, F, L, ep, j, sel=np.isin(cause, list(AGEING))))); line("jobs not coded as weather")
    for k, m in (("one customer", n == 1), ("more than 20 customers", n > 20)):
        R[k] = rec(ppml(*repair_rows(G, F, L, ep, j, sel=m))); line(k)
    y, X, a, h, cl = rows; A, same, old = near(D), G["area"][:, None] == G["area"][None], F[3]; v = [np.log1p(((A * m) @ old)[a, h]) for m in (same, ~same)]
    f = ppml(y, np.column_stack([X[:, :KEY], v[0], X[:, KEY + 1:], v[1]]), a, h, cl); R["same licence area"] = dict(key=ci(f), events=f["events"], episodes=f["G"]); R["other licence area"] = dict(key=ci(f, X.shape[1]), events=f["events"], episodes=f["G"])
    line("same licence area"); line("other licence area")
    code = np.unique(G["area"], return_inverse=True)[1]; R["licence-area x hour effects"] = rec(ppml(y, X, a, code[a] * G["T"] + h, cl)); line("licence-area x hour effects")
    tot = np.vstack([old[G["area"] == G["area"][b]].sum(0) for b in range(G["J"])]); ts = G["t0"] + pd.to_timedelta(np.arange(G["T"]), unit="h"); grp = ((ts.year - 2021) * 12 + ts.month) * 48 + ts.hour + 24 * (ts.dayofweek >= 5); grp = np.asarray(grp)
    f = ppml(y, np.column_stack([X[:, :KEY], np.log1p(tot[a, h]), X[:, KEY + 2:]]), a, grp[h], cl); R["whole licence area, clock effects only"] = dict(key=ci(f), events=f["events"], episodes=f["G"]); line("whole licence area, clock effects only")
    U = ~L; f = ppml(*repair_rows(G, F, U, np.arange(G["T"]) // 168, j)); R["ordinary hours (week clusters)"] = rec(f); line("ordinary hours (week clusters)")
    save(tag, "repair", R)


def border(years, tag):
    j, G, L, ep, med, D, F = prepare(years); rows = repair_rows(G, F, L, ep, j); R = {}
    for name, keep in (("all areas", None), ("without the London area", (G["area"] != "LPN"))):
        R[name] = boundary(G, D, rows, F[3], keep); q = R[name]
        for k in ("no boundary (phi = 1)", "nothing across (phi = 0)"):
            print(f"{name}, {k}: load " + "%+.3f [%+.3f, %+.3f]" % tuple(q[k]["load"]) + ", extra " + "%+.3f [%+.3f, %+.3f]" % tuple(q[k]["extra"]) + f", events {q[k]['events']:.0f}", flush=True)
        print(f"{name}: best phi {q['phi_best']:.1f}; deviance above the best for phi = 0, 0.1, ...", q["deviance_minus_best"], flush=True)
    save(tag, "border", R)


def weighted(years, tag):
    j, G, L, ep, med, D, F = prepare(years); R = customers(j, G, D, L, ep, F)
    for k, v in R.items():
        print(f"{k}: " + "%+.3f [%+.3f, %+.3f]" % tuple(v["key"]) + f", stages ending weighted {v['events']:.0f}, episodes {v['episodes']:.1f}", flush=True)
    save(tag, "customers", R)


def damage(years, tag):
    j, G, L, ep, med, D, F = prepare(years); R = {}
    rows = damage_rows(G, F, L, ep, D, True); f = ppml(*rows); R["primary"] = rec(f); show("new damage, calm loaded hours", f); print("90% interval", [round(v, 3) for v in ci(f, level=.90)])
    R["permuted over all sites"] = ranks(permuted(G, D, rows, F[KEY], NPERM, np.random.default_rng(SEED), np.zeros(G["J"], int)), 1); print("permuted over all sites", R["permuted over all sites"], flush=True)
    f = ppml(*damage_rows(G, F, L, ep, D, False)); R["all loaded hours"] = rec(f); show("new damage, all loaded hours", f)
    m = np.isin(j.cause.to_numpy(str), list(AGEING)); f = ppml(*damage_rows(G, F, L, ep, D, False, counts(G["a"][m], G["hs"][m], G["J"], G["T"]))); R["damage not coded as weather, all loaded hours"] = rec(f); show("damage not coded as weather, all loaded hours", f)
    save(tag, "damage", R)


def profile(years, tag):
    """Descriptive: open jobs, new jobs and ends per open job, relative to ordinary hours of the same clock hour, around the peak of new jobs."""
    j, G, L, ep, med, D, F = prepare(years); N = opened(G, 0).sum(0); new = G["new"].sum(0); T = G["T"]; ts = G["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour)
    y, X, a, h, cl, = repair_rows(G, F, np.ones_like(L), np.zeros(T, int)); end = np.bincount(h, y, T); risk = np.bincount(h, minlength=T).astype(float); o = ~L.any(0)
    nb = np.array([new[o & (hod == q)].mean() for q in range(24)]); rb = np.array([end[o & (hod == q)].sum() / risk[o & (hod == q)].sum() for q in range(24)]); sb = N[o].mean(); lag = np.arange(-12, 97); num = np.zeros((5, len(lag))); k = 0
    for e in range(ep.max() + 1):
        w = np.flatnonzero(ep == e)
        if new[w[0]:w[-1] + 1].sum() < 200:
            continue
        p = w[0] + int(np.argmax(np.convolve(new[w[0]:w[-1] + 1], np.ones(3), "same"))); t = p + lag; g = (t >= 0) & (t < T); k += 1; t = t[g]
        num[:, g] += [N[t], new[t], nb[hod[t]], end[t], risk[t] * rb[hod[t]]]; num[0, ~g] += sb
    size = []                                                               # per episode: jobs, job-hours, customers, customer-hours (all capped at 120 h)
    st = np.floor(G["hs"]).astype(int); dur = np.minimum(G["he"] - G["hs"], AGE_MAX)
    for e in range(ep.max() + 1):
        w = np.flatnonzero(ep == e); m = (st >= w[0]) & (st <= w[-1])
        if m.sum() >= 50:
            size.append([m.sum(), dur[m].sum(), j.n.to_numpy(float)[m].sum(), j.ch.to_numpy(float)[m].sum()])
    q = np.log(np.array(size)); rng = np.random.default_rng(SEED); sl = lambda v, x, y_: float(np.polyfit(v[:, x], v[:, y_], 1)[0]); B = [q[rng.integers(0, len(q), len(q))] for _ in range(2000)]  # noqa: E731
    slopes = {n: [sl(q, x, y_)] + [float(v) for v in np.quantile([sl(b_, x, y_) for b_ in B], [.025, .975])] for n, x, y_ in (("job-hours on jobs", 0, 1), ("customer-hours on customers", 2, 3))}; print("episode slopes", len(q), slopes)
    R = dict(slopes=slopes, slope_episodes=len(q), lag=lag.tolist(), stock=(num[0] / k / sb).tolist(), damage=(num[1] / num[2]).tolist(), repair=(num[3] / num[4]).tolist(), episodes=k)
    b = lambda v: [round(float(np.mean(v[i:i + 6])), 2) for i in range(0, 108, 6)]  # noqa: E731
    print(f"episodes {k}; six-hour means from -12 h; open jobs {b(R['stock'])}; new damage {b(R['damage'])}; ends per open job {b(R['repair'])}"); save(tag, "profile", R)


def save(tag, part, R):
    (RES / f"tf2_ukpn_{tag}_{part}.json").write_text(json.dumps(R, indent=1) + "\n")


def simside(world, *reps):
    """The boundary contrast for both flows in simulated worlds; '-area': the mechanism is confined to the licence area."""
    global near
    j, wx = load(("2021-22",)); G0 = grid(j, wx); D = dist(G0["ll"]); real = near; same = G0["area"][:, None] == G0["area"][None]
    for r in reps:
        if world.endswith("-area"):
            near = lambda D_: real(D_) * same  # noqa: E731
        G, L, ep = simulate(world.replace("-area", ""), G0["ll"], G0["area"], np.random.default_rng(SEED + 200 + int(r))); near = real; F = features(G, D); fm = lambda q: "%+.3f [%+.3f, %+.3f]" % tuple(q["share"])  # noqa: E731
        print(f"simulated {world} #{r}: other-side share, repair {fm(side(G, D, repair_rows(G, F, L, ep), F[3]))} | new damage {fm(side(G, D, damage_rows(G, F, L, ep, D, False), F[3]))}", flush=True)


def simperm(world, *reps):
    """Size and power of the two permutation criteria in the simulated worlds."""
    j, wx = load(("2021-22",)); G0 = grid(j, wx); D = dist(G0["ll"])
    for r in reps:
        G, L, ep = simulate(world, G0["ll"], G0["area"], np.random.default_rng(SEED + 100 + int(r))); F = features(G, D)
        q = ranks(permuted(G, D, repair_rows(G, F, L, ep), F[KEY], 100, np.random.default_rng(SEED), np.zeros(G["J"], int)), -1); print(f"simulated {world} #{r}:", q, flush=True)


def design():
    for name, yrs in (("dev", DEV), ("locked", LOCK)):
        j, wx = load(yrs); G = grid(j, wx); L, ep, med = loaded(G); D = dist(G["ll"]); new = G["new"].sum(0); size = np.array([new[ep == i].sum() for i in range(ep.max() + 1)])
        calm = L & ((near(D) @ window(G["W"], -CALM, CALM)) < .5)
        print(f"{name}: jobs {len(j)}, weather-coded incidents {len(wx)}, sites {G['J']}, median open jobs {med}, loaded site-hours {L.mean():.3f} of which calm {calm.sum() / L.sum():.2f}, "
              f"episodes {len(size)}, with >= 200 new jobs {(size >= 200).sum()}, effective {size.sum() ** 2 / (size ** 2).sum():.1f}, new jobs in loaded site-hours {G['new'][L].sum():.0f}, in calm ones {G['new'][calm].sum():.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] in ("design", "sim", "simperm", "simside"):
        {"design": design, "sim": sim, "simperm": simperm, "simside": simside}[a[0]](*a[1:])
    else:
        {"repair": repair, "damage": damage, "profile": profile, "border": border, "customers": weighted}[a[1]]({"dev": DEV, "locked": LOCK, "all": DEV + LOCK}[a[0]], a[0])
