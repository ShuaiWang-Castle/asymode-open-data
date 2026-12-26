"""An independent program for the three UK tests (development years 2021-22 to 2023-24; a check of our own programs, not a new test).

    python uk_tests_check.py      -> results/v1/info_ceiling/uk_tests_check.json

W2, hazard, ratio and newfaults were written on 2026-12-26 by a language model that was given the raw records of the three years and the passages of the appendix with every
number blanked out, and nothing else of the project (it saw no script and no published value); they are copied word for word. What it had to choose, because the text did not
say it, was fixed before its first run:
  Poisson quasi-likelihood with log link; +-1.96 clustered standard errors, factor G / (G - 1); times in UTC
  (1) slope of the chance of repair on log(1 + load): faults of storm-hit equipment that the weather did not cause; age classes of its own (12); clusters = periods
  (2) repairs in overloaded hours over the number at the normal chance: load = the OTHER open faults, at least 4 against below 1.5; cells = its age classes x 4 customer classes
      x four blocks of six hours; the hours between two overloaded ones of a period enter nowhere; percentile interval over 2,000 resamples of the periods
  (3) slope of new faults on the load in hours without a new weather fault from three hours before to three hours after: area x calendar month and calendar-hour effects,
      clusters = blocks of 168 hours, 90 %
main() adds test (2) and the table of the speed by backlog with the classes of tf3_blind.py, which the passage had left out: the fault itself counts in the load, day (8-20 h) or
night, age cuts at 1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48 and 72 hours, every hour with a load of at most 1.5 in the area is normal."""
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import linalg as la

from ukpn_story_check import AREAS, NH, OUT, T0, hidx, load

AGE12 = [-1, 0, 1, 2, 3, 5, 8, 12, 18, 24, 48, 72, 10**6]
CLS = [(1.5, 3), (3, 6), (6, 12), (12, 30), (30, 100)]


class W2:
    def __init__(w, gap=24, first='min', rowarea=False):
        w.K, w.S = load(first); K = w.K
        w.sm, w.em = K.sm.to_numpy(), K.em.to_numpy(); w.ar = pd.Categorical(K.area, categories=AREAS).codes.astype(int); w.hit = K.hit.to_numpy()
        w.a = -(-w.sm // 60); b = -(-w.em // 60) - 1; w.ok = b >= w.a; w.cap = (b - w.a + 1) > 120; w.b = np.where(w.cap, w.a + 119, b)
        w.OH = np.array([w.count(w.hit & (w.ar == x)) for x in range(3)]); w.uH = np.maximum(1., np.median(w.OH, axis=1))
        w.over = (w.OH >= 2).any(0)                                        # "two or more such faults open"
        i = np.flatnonzero(w.over); g = np.r_[0, np.cumsum(np.diff(i) > gap)]; w.G = g[-1] + 1
        w.pid = np.full(NH, -1); w.pid[i] = g                              # period of the overloaded hours
        w.gaph = np.zeros(NH, bool); w.first = np.array([i[g == q][0] for q in range(w.G)]); w.last = np.array([i[g == q][-1] for q in range(w.G)])
        for p, q in zip(w.first, w.last): w.gaph[p:q + 1] = True
        w.span = w.gaph.copy(); w.gaph &= ~w.over                          # hours between two overloaded hours of one period
        # one row per open fault and hour, every kept fault
        f = np.flatnonzero(w.ok & (w.a < NH)); n = np.minimum(w.b[f], NH - 1) - w.a[f] + 1; r = np.repeat(f, n); age = np.concatenate([np.arange(m) for m in n]); t = w.a[r] + age
        ts = pd.DatetimeIndex(T0 + pd.to_timedelta(np.arange(NH), unit='h')); w.ts = ts
        cust = K.cust.to_numpy(); size = np.digitize(cust, [2, 21, 201])
        w.xy = pd.factorize(K.xy)[0]; w.mei = pd.factorize(K.mei)[0]
        R = pd.DataFrame({'f': r.astype(np.int32), 't': t.astype(np.int32), 'age': age.astype(np.int16), 'y': ((t == w.b[r]) & ~w.cap[r]).astype(float)})
        R['area'] = w.ar[r]; R['hit'] = w.hit[r]; R['wx'] = K.wx.to_numpy()[r]; R['nw'] = K.nw.to_numpy()[r]; R['xy'] = w.xy[r]; R['mei'] = w.mei[r]; R['size'] = size[r]
        R['L'] = (w.OH[w.ar[r], t] - w.hit[r]) / w.uH[w.ar[r]]             # the OTHER open faults of storm-hit equipment
        R['Lall'] = w.OH[w.ar[r], t] / w.uH[w.ar[r]]; R['ll'] = np.log1p(R.L)
        h = ts.hour.to_numpy(); q = ts.quarter.to_numpy(); we = (ts.dayofweek >= 5).astype(int)
        R['hod'] = h[t]; R['qhw'] = ((q - 1) * 48 + h * 2 + we)[t]; R['tod'] = R.hod // 6; R['a12'] = np.digitize(R.age, [1, 2, 3, 4, 6, 9, 13, 19, 25, 49, 73])
        R['pid'] = w.pid[t]; R['over'] = w.over[t]; R['gaph'] = w.gaph[t]; R['yr'] = np.searchsorted([hidx('2022-04-01'), hidx('2023-04-01')], t, side='right')
        R['own'] = (w.OH >= 2)[w.ar[r], t]
        w.R = R

    def count(w, m, minage=None):
        """open faults at every full hour; minage: only those with t - start > minage hours"""
        m = m & w.ok; a = w.a if minage is None else np.maximum(w.a, w.sm // 60 + minage + 1)
        m = m & (a <= w.b); x = np.zeros(NH + 1); np.add.at(x, np.clip(a[m], 0, NH), 1); np.add.at(x, np.clip(w.b[m] + 1, 0, NH), -1)
        return np.cumsum(x)[:NH]


# ---------------------------------------------------------------- (1) hazard with many effects
LINK = {'poisson': (lambda e: np.exp(e), lambda e, m: m, lambda m: m, lambda y, m: (y * np.log(m) - m).sum()),
        'logit': (lambda e: 1 / (1 + np.exp(-e)), lambda e, m: m * (1 - m), lambda m: m * (1 - m), lambda y, m: (y * np.log(m) + (1 - y) * np.log1p(-m)).sum()),
        'cloglog': (lambda e: -np.expm1(-np.exp(e)), lambda e, m: (1 - m) * np.exp(e), lambda m: m * (1 - m), lambda y, m: (y * np.log(m) + (1 - y) * np.log1p(-m)).sum()),
        'linear': (lambda e: e, lambda e, m: np.ones_like(m), lambda m: np.ones_like(m), lambda y, m: -((y - m) ** 2).sum())}


def hazard(A, fes=('xy', 'qhw', 'a12', 'mei', 'size'), x='ll', cl='pid', link='poisson', z=1.96, maxit=60):
    inv, dmu, var, lik = LINK[link]
    while link != 'linear':                                                # effects of groups without a repair (or without an open hour left) are infinite
        n0 = len(A)
        for c in fes:
            s = A.groupby(c).y.transform('sum'); keep = s > 0
            if link != 'poisson': keep &= s < A.groupby(c).y.transform('size')
            A = A[keep]
        if len(A) == n0: break
    y = A.y.to_numpy(); B = []
    for i, c in enumerate(fes):
        j, u = pd.factorize(A[c], sort=True); M = sp.csr_matrix((np.ones(len(j)), (np.arange(len(j)), j)), shape=(len(j), len(u))); B.append(M if i == 0 else M[:, 1:])
    xv = A[x].to_numpy(float); B.append(sp.csr_matrix((xv - xv.mean())[:, None])); X = sp.hstack(B, format='csr'); p = X.shape[1]
    m0 = y.mean(); eta = np.full(len(y), {'poisson': np.log(m0), 'logit': np.log(m0 / (1 - m0)), 'cloglog': np.log(-np.log1p(-m0)), 'linear': m0}[link]); l0 = -np.inf
    for it in range(maxit):
        mu = inv(eta); d = dmu(eta, mu); wt = d * d / var(mu) if link != 'linear' else np.ones(len(y)); res = eta + (y - mu) / d
        Wt = X.T.multiply(wt).tocsr(); H = (Wt @ X).toarray(); H[np.diag_indices(p)] += 1e-9 * max(1, H.diagonal().mean()); cf = la.cho_factor(H); beta = la.cho_solve(cf, Wt @ res)
        new, stp = X @ beta, 1.                                            # step-halving: the likelihood may not fall
        while True:
            et = np.clip(eta + stp * (new - eta), -30, 30 if link != 'cloglog' else 3) if link != 'linear' else new
            mu = inv(et); mu = np.clip(mu, 1e-13, None if link == 'poisson' else 1 - 1e-13) if link != 'linear' else mu; l = lik(y, mu)
            if link == 'linear' or l >= l0 - 1e-9 * abs(l) or stp < 1e-4: break
            stp /= 2
        eta = et
        if abs(l - l0) < 1e-10 * abs(l) or link == 'linear': break
        l0 = l
    mu = inv(eta); d = dmu(eta, mu); wt = d * d / var(mu) if link != 'linear' else np.ones(len(y)); Wt = X.T.multiply(wt).tocsr(); H = (Wt @ X).toarray(); H[np.diag_indices(p)] += 1e-9 * max(1, H.diagonal().mean())
    e = np.zeros(p); e[-1] = 1; g = la.cho_solve(la.cho_factor(H), e); xt = X @ g; sc = xt * wt * (y - mu) / d; s = pd.Series(sc).groupby(A[cl].to_numpy()).sum(); G = len(s)
    se = np.sqrt((s ** 2).sum() * G / (G - 1)); b = beta[-1]
    return dict(b=b, se=se, lo=b - z * se, hi=b + z * se, repairs=int(y.sum()), rows=len(y), clusters=G, it=it + 1)


# ---------------------------------------------------------------- (2) and table: repairs over the number expected at the normal chance
def ratio(w, A, over, normal, cells=('a12', 'size', 'tod'), B=2000, seed=1, drop=None, fixed_normal=False):
    c = np.zeros(len(A), int)
    for q in cells: c = c * (int(A[q].max()) + 1) + A[q].to_numpy()
    c = pd.factorize(c)[0]; C = c.max() + 1; g = A.pid.to_numpy() + 1; G = w.G + 1; y = A.y.to_numpy(); keep = np.ones(len(A), bool) if drop is None else (g - 1 != drop)
    tab = lambda m, v: np.bincount((g * C + c)[m], weights=v[m], minlength=G * C).reshape(G, C)
    one = np.ones(len(A)); n, d = tab(normal & keep, one), tab(normal & keep, y); N, D = tab(over & keep, one), tab(over & keep, y)
    def val(wt):                                                           # wt: (B, G) weights, column 0 = outside every period
        nn, dd = wt @ n, wt @ d; NN, DD = wt @ N, wt @ D; ok = nn > 0; p = np.where(ok, dd / np.maximum(nn, 1e-300), 0.)
        if fixed_normal: ok = np.broadcast_to(n.sum(0) > 0, nn.shape); p = np.broadcast_to(np.where(n.sum(0) > 0, d.sum(0) / np.maximum(n.sum(0), 1), 0.), nn.shape)
        return (DD * ok).sum(1) / np.maximum((NN * p).sum(1), 1e-12)
    full = np.ones((1, G)); r = val(full)[0]; okc = n.sum(0) > 0
    act = np.flatnonzero((n.sum(1) + N.sum(1))[1:] > 0) if drop is None else np.array([q for q in np.flatnonzero((n.sum(1) + N.sum(1))[1:] > 0) if q != drop])
    rng = np.random.default_rng(seed); wt = np.zeros((B, G)); wt[:, 0] = 1
    wt[:, 1 + act] = rng.multinomial(len(act), np.full(len(act), 1 / len(act)), size=B); v = val(wt); v = v[(wt @ N).sum(1) > 0]
    return dict(r=r, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), repairs=int((D.sum(0) * okc).sum()), expected=(N.sum(0) * np.where(okc, d.sum(0) / np.maximum(n.sum(0), 1), 0)).sum(), hours=int(N.sum()),
                unmatched=1 - (N.sum(0) * okc).sum() / N.sum(), periods=int((N.sum(1)[1:] > 0).sum()), normal_hours=int(n.sum()), normal_repairs=int(d.sum()))


# ---------------------------------------------------------------- (3) new faults
def newfaults(w, ym=True, hourfe=True, minage=3, win=3, cl='week', z=1.645, allload=True, med='all', incl=None):
    K = w.K; sh = w.sm // 60; ts = w.ts; O = np.array([w.count((w.ar == x) & (True if allload else w.hit), minage) for x in range(3)]); u = np.median(O, axis=1)
    cnt = lambda m, x: np.bincount(np.clip(sh[m & (w.ar == x)], 0, NH + 9), minlength=NH + 10)[:NH].astype(float)
    y = np.array([cnt(K.nw.to_numpy(), x) for x in range(3)]); wx = np.array([cnt(K.wx.to_numpy(), x) for x in range(3)])
    cs = np.concatenate([np.zeros((3, 1)), np.cumsum(wx, 1)], 1); t = np.arange(NH); near = cs[:, np.clip(t + win + 1, 0, NH)] - cs[:, np.clip(t - win, 0, NH)]; calm = near == 0
    m = ((ts.year - 2021) * 12 + ts.month - 4).to_numpy() if ym else (ts.month - 1).to_numpy()
    F = pd.DataFrame({'t': np.tile(t, 3), 'a': np.repeat(range(3), NH), 'y': y.ravel(), 'll': np.log1p(O / np.maximum(u, 1)[:, None]).ravel(), 'load': (O / np.maximum(u, 1)[:, None]).ravel(), 'calm': calm.ravel()})
    F['am'] = F.a * 100 + m[F.t]; F['week'] = F.t // 168; iso = ts.isocalendar(); F['iso'] = (iso.year * 100 + iso.week).to_numpy()[F.t]; A = F[F.calm]; info = dict(median=u, calm=len(A), load_q=A.load.quantile([.5, .9, .99, 1]).round(2).tolist(), all_new=int(A.y.sum()))
    while True:
        n0 = len(A); A = A[A.groupby('am').y.transform('sum') > 0]
        if hourfe: A = A[(A.groupby('t').y.transform('sum') > 0) & (A.groupby('t').y.transform('size') > 1)]
        if len(A) == n0: break
    yy = A.y.to_numpy(); j, uam = pd.factorize(A.am, sort=True); X = np.zeros((len(A), len(uam) + 1)); X[np.arange(len(A)), j] = 1; X[:, -1] = A.ll; tt = pd.factorize(A.t)[0]; nt = tt.max() + 1; Yt = np.bincount(tt, yy, nt)
    b = np.zeros(X.shape[1])
    if not hourfe: b[:-1] = np.log(np.bincount(j, yy) / np.bincount(j))
    for it in range(60):
        e = np.exp(X @ b); mu = e * (Yt / np.bincount(tt, e, nt))[tt] if hourfe else e
        if hourfe: Xb = np.stack([np.bincount(tt, mu * X[:, q], nt) for q in range(X.shape[1])], 1) / np.maximum(Yt, 1e-300)[:, None]; Xc = X - Xb[tt]
        else: Xc = X
        H = Xc.T @ (Xc * mu[:, None]); s = Xc.T @ (yy - mu); st = la.lstsq(H, s, cond=1e-10)[0]; b = b + st
        if np.abs(st).max() < 1e-9: break
    Hi = la.pinvh(H, rtol=1e-10); q = Xc @ Hi[:, -1] * (yy - mu); S = pd.Series(q).groupby(A[cl].to_numpy()).sum(); G = len(S); se = np.sqrt((S ** 2).sum() * G / (G - 1))
    return dict(b=b[-1], se=se, lo=b[-1] - z * se, hi=b[-1] + z * se, new=int(yy.sum()), rows=len(A), hours=nt, clusters=G, it=it + 1, **info)


# ---------------------------------------------------------------- test (2) and the table with the classes of tf3_blind.py (ours)
AGE2 = np.array([1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72]); BACK = [*CLS, (100, np.inf)]


def ours(H, m, over, normal):
    """repairs in the hours `over`, over the number at the group's own normal chance: all periods, and without the one with the most expected repairs"""
    c = H["size"].to_numpy().astype(int) * 100 + np.digitize(H.age.to_numpy() + 1, AGE2) * 2 + ((H.hod >= 8) & (H.hod < 20)).to_numpy().astype(int); y, pid, C = H.y.to_numpy(), H.pid.to_numpy(), c.max() + 1
    ex, ev = np.bincount(c[m & normal], minlength=C), np.bincount(c[m & normal], y[m & normal], minlength=C); p = np.where(ex > 0, ev / np.maximum(ex, 1), ev.sum() / ex.sum()); o = m & over
    if not o.any(): return None
    u, z = np.unique(pid[o], return_inverse=True); end, nor = np.bincount(z, y[o]), np.bincount(z, p[c][o]); r = np.arange(len(u)) != int(np.argmax(nor))
    return dict(speed=float(end.sum() / nor.sum()), without_the_largest_period=float(end[r].sum() / nor[r].sum()) if r.any() else None, repairs=float(end.sum()), expected=float(nor.sum()), periods=len(u))


def main():
    t0 = time.time(); w = W2(); R = w.R; H = R[R.hit]; say = lambda *a: print(*a, "%.0f s" % (time.time() - t0), flush=True)  # noqa: E731
    A = H[H.over & H.nw]; v = lambda r, k=("b", "lo", "hi"): [float(r[q]) for q in k]; one = hazard(A); years = [hazard(A[A.yr == q]) for q in range(3)]; say("slope of repair", v(one), one["repairs"])  # noqa: E731
    L = H.L.to_numpy(); use = ~H.gaph.to_numpy(); ov, no = (L >= 4) & use, (L < 1.5) & use; big = int(pd.Series(H.pid.to_numpy()[ov]).value_counts().index[0]); q, p = ratio(w, H, ov, no), ratio(w, H, ov, no, drop=big); say("its own classes", v(q, ("r", "lo", "hi")), v(p, ("r", "lo", "hi")))
    s = newfaults(w); say("new faults", v(s)); X = H.Lall.to_numpy(); every = np.ones(len(H), bool); z = ours(H, every, X >= 4, X <= 1.5); say("our classes", z)
    name = lambda b: "> 100" if b[1] == np.inf else "%g-%g" % b  # noqa: E731
    tab = {g: {name(b): ours(H, m, (X >= b[0]) & (X < b[1]), X <= 1.5) for b in BACK} for g, m in (("weather", H.wx.to_numpy()), ("not weather", H.nw.to_numpy()))}
    out = {"faults": len(w.K), "storm_hit_faults": int(w.hit.sum()), "periods": int(w.G), "longest_period_hours": int((w.last - w.first + 1).max()), "overloaded_hours": int(w.over.sum()),
           "repair": dict(slope=v(one), repairs=one["repairs"], periods=one["clusters"], years=[v(r) for r in years]), "finished, its own classes": dict(speed=v(q, ("r", "lo", "hi")), without_the_largest_period=v(p, ("r", "lo", "hi")), repairs=q["repairs"], expected=float(q["expected"]), periods=q["periods"]),
           "finished, our classes": z, "speed by backlog, our classes": tab, "new faults, calm hours, 90%": dict(slope=v(s), new_faults=s["new"], weeks=s["clusters"])}
    (OUT.parent / "uk_tests_check.json").write_text(json.dumps(out, indent=1)); say("written")


if __name__ == "__main__": main()
