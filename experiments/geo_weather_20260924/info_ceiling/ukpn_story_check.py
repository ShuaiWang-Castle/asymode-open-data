"""An independent program for the storm of Figure 1 (UK development years 2021-22 to 2023-24; exploratory).

    python ukpn_story_check.py [path of ukpn-iis.csv]      -> results/v1/info_ceiling/ukpn_story_check.json

World and its functions were written on 2026-12-26 by a language model that was given the raw records of the three years and the passage of the appendix with every number
blanked out, and nothing else of the project (it saw no script and no published value); only the path and the cut to the three years were changed since. It reads, where the
text left a choice:
  first stage = the stage that starts earliest; last = the one that ends latest; times in UTC
  open at full hour t if start <= t < end, for the first 120 full hours; finished "in hour t" if the end lies in (t, t+1]
  faults that reach 120 hours leave the count but are not repairs in the fit
  hours of the fit = overload periods (all kept faults) UNION the hours 0, 6, 12, 18 UTC
  controls: one effect per site, per season x hour of day, per hour of age, per equipment code; log customers; log(1 + weather faults that started in the same area in the
  three hours before the hour); interval = estimate +- 1.96 clustered standard errors, clusters = blocks of 168 hours from 1 April 2021
  storm models: the printed formulas, every O in them the model's own; no lower limit on O unless said
main() runs it three times: "as first written"; with the definitions that the passage had left out and that ukpn_story.py uses (the hours between two overloaded ones enter no
fit, a fault enters once it has been open for an hour, quarter x hour x weekend, 12 classes of age, 4 of customers, weather faults 3 hours before to 3 hours after); and over
32 forms of the controls, with the sample of the second run."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import linalg as la

ROOT = Path(__file__).resolve().parents[3]; CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/ukpn/ukpn-iis.csv"; OUT = Path(__file__).resolve().parents[1] / "results/v1/info_ceiling/ukpn_story_check.json"
YEARS = ("2021-22", "2022-23", "2023-24")

WX = {'06', '21', '23', '24', '25', 'A1'}
NW = {'50', '53', '54', '55', '57', '71', '75', '98'}
AREAS = ['EPN', 'LPN', 'SPN']
T0 = pd.Timestamp('2021-04-01', tz='UTC')
NH = int((pd.Timestamp('2024-04-01', tz='UTC') - T0) / pd.Timedelta('1h'))
hidx = lambda s: int((pd.Timestamp(s, tz='UTC') - T0) / pd.Timedelta('1h'))
ST0, ST1 = hidx('2022-02-16'), hidx('2022-03-03')


# ---------------------------------------------------------------- faults
def load(first='min'):
    d = pd.read_csv(CSV, dtype=str, keep_default_na=False, na_values=[''], encoding='utf-8-sig'); d = d[d['regulatory_year'].isin(YEARS)]
    d = d.rename(columns={'Incident Reference': 'inc', 'Restoration Stage': 'st', 'Re-interruption Stage': 're', 'MEI code': 'mei',
                          'Cause Code': 'cause', 'Damage to the Network': 'dam', 'licence_area': 'area', 'Spatial Coordinates': 'xy'})
    d['s'] = pd.to_datetime(d['Start Date and Time'], utc=True); d['e'] = pd.to_datetime(d['End Date and Time'], utc=True)
    d['c'] = pd.to_numeric(d['Number of Customers Restored']).where(d.re != 'Y', 0); d['st'] = pd.to_numeric(d.st)
    d = d.sort_values(['inc', 'st'], kind='stable'); g = d.groupby('inc')
    F = pd.DataFrame({'s': g.s.min() if first == 'min' else g.s.first(), 'e': g.e.max(), 'cust': g.c.sum(),
                      **{q: g[q].first() for q in ('mei', 'cause', 'dam', 'area', 'xy')}})
    F['cause'] = F.cause.str.zfill(2)                       # "6" and "06" are one cause; equipment codes stay text
    K = F[(F.dam == '1') & (F.cust >= 1) & F.xy.notna()].copy()
    K['wx'] = K.cause.isin(WX); K['nw'] = K.cause.isin(NW)
    t = K.groupby('mei').agg(n=('wx', 'size'), wx=('wx', 'mean')); S = t[(t.n >= 200) & (t.wx >= .15)]
    K['hit'] = K.mei.isin(S.index)
    K['sm'] = ((K.s - T0) / pd.Timedelta('1min')).round().astype(int); K['em'] = ((K.e - T0) / pd.Timedelta('1min')).round().astype(int)
    return K, S


class World:
    def __init__(w, first='min', startrule='ceil', endrule='right', capevent=False, phase=0, gap=24):
        w.K, w.S = load(first); K = w.K; sm, em = K.sm.to_numpy(), K.em.to_numpy(); w.ar = K.area.to_numpy(); w.hit = K.hit.to_numpy()
        w.a = -(-sm // 60) if startrule == 'ceil' else sm // 60 + 1                 # first full hour
        b = -(-em // 60) - 1 if endrule == 'right' else em // 60                    # hour in which it is finished
        w.ok = b >= w.a; w.cap = (b - w.a + 1) > 120; w.b = np.where(w.cap, w.a + 119, b)
        w.OA = {x: w.count(w.ar == x) for x in AREAS}; w.OH = {x: w.count(w.hit & (w.ar == x)) for x in AREAS}
        us = lambda O: {x: max(1., float(np.median(O[x]))) for x in AREAS}
        w.uA, w.uH = us(w.OA), us(w.OH)
        raw = np.any([w.OA[x] >= 2 * w.uA[x] for x in AREAS], axis=0); i = np.flatnonzero(raw); br = np.flatnonzero(np.diff(i) - 1 > gap)
        w.raw, w.per = raw, np.zeros(NH, bool)
        for p, q in zip(np.r_[i[0], i[br + 1]], np.r_[i[br], i[-1]]): w.per[p:q + 1] = True
        # one row per open fault and hour
        f = np.flatnonzero(w.ok & w.hit & (w.a < NH)); n = np.minimum(w.b[f], NH - 1) - w.a[f] + 1
        r = np.repeat(f, n); age = np.concatenate([np.arange(m) for m in n]); t = w.a[r] + age
        R = pd.DataFrame({'f': r, 't': t, 'age': age, 'y': ((t == w.b[r]) & (capevent | ~w.cap[r])).astype(float), 'area': w.ar[r],
                          'xy': K.xy.to_numpy()[r], 'mei': K.mei.to_numpy()[r], 'nw': K.nw.to_numpy()[r], 'lc': np.log(K.cust.to_numpy()[r])})
        R['L'] = sum(np.where(R.area == x, (w.OH[x][t] - 1) / w.uH[x], 0) for x in AREAS)
        ts = T0 + pd.to_timedelta(t, unit='h'); R['sh'] = (ts.month % 12) // 3 * 24 + ts.hour; R['week'] = t // 168
        w.R = R; w.storm = ((t >= ST0) & (t < ST1)); w.six = t % 6 == phase; w.inper = w.per[t]; w.use = w.six | w.inper
        w.wea()

    def count(w, m):
        x = np.zeros(NH + 1); m = m & w.ok
        np.add.at(x, np.clip(w.a[m], 0, NH), 1); np.add.at(x, np.clip(w.b[m] + 1, 0, NH), -1)
        return np.cumsum(x)[:NH]

    def wea(w, lo=-3, hi=-1):
        """weather faults that started in the hours t+lo .. t+hi in the area of the row"""
        out = np.zeros(len(w.R)); sh = w.K.sm.to_numpy() // 60; wx = w.K.wx.to_numpy(); t = w.R.t.to_numpy()
        for x in AREAS:
            cs = np.r_[0, np.cumsum(np.bincount(np.clip(sh[wx & (w.ar == x)], 0, NH + 500), minlength=NH + 501))]; q = (w.R.area == x).to_numpy()
            out[q] = cs[np.clip(t[q] + hi + 1, 0, len(cs) - 1)] - cs[np.clip(t[q] + lo, 0, len(cs) - 1)]
        w.R['w3'] = out; w.R['lw3'] = np.log1p(out)

    def fit(w, mask, fes=('xy', 'sh', 'age', 'mei'), lins=('lc', 'lw3')):
        """max over (effects, k) of sum y log mu - mu,  log mu = effects - log(1 + k L)"""
        A = w.R[mask]
        while True:                                          # groups without any repair carry no information
            n0 = len(A)
            for c in fes: A = A[A.groupby(c).y.transform('sum') > 0]
            if len(A) == n0: break
        y, L = A.y.to_numpy(), A.L.to_numpy(); B = []
        for i, c in enumerate(fes):
            j, u = pd.factorize(A[c], sort=True); M = sp.csr_matrix((np.ones(len(j)), (np.arange(len(j)), j)), shape=(len(j), len(u))); B.append(M if i == 0 else M[:, 1:])
        Z = A[list(lins)].to_numpy(float); B.append(sp.csr_matrix((Z - Z.mean(0)) / Z.std(0))); X = sp.hstack(B, format='csr'); p = X.shape[1]
        k, eta, xb, ll0 = .1, np.full(len(y), np.log(y.mean())), None, -np.inf
        for it in range(80):
            mu = np.exp(np.clip(eta, -40, 10)); z = -L / (1 + k * L); lin = eta + np.log1p(k * L) if xb is None else xb; res = lin + (y - mu) / mu
            W = X.T.multiply(mu).tocsr(); H = (W @ X).toarray(); H[np.diag_indices(p)] += 1e-9 * max(1, H.diagonal().mean()); cf = la.cho_factor(H)
            xz, c1 = W @ z, W @ res; g = la.cho_solve(cf, xz)
            dk = ((mu * z * res).sum() - g @ c1) / ((mu * z * z).sum() - xz @ g); beta = la.cho_solve(cf, c1 - xz * dk); kn = min(max(k + dk, k / 5), 5 * k)
            xb = X @ beta; eta = xb - np.log1p(kn * L); ll = (y * eta - np.exp(np.clip(eta, -40, 10))).sum()
            done = abs(ll - ll0) < 1e-9 * abs(ll) and abs(kn - k) < 1e-9; k, ll0 = kn, ll
            if done: break
        mu = np.exp(eta); z = -L / (1 + k * L); W = X.T.multiply(mu).tocsr(); H = (W @ X).toarray(); H[np.diag_indices(p)] += 1e-9 * max(1, H.diagonal().mean())
        zt = z - X @ la.cho_solve(la.cho_factor(H), W @ z); s = pd.Series(zt * (y - mu)).groupby(A.week.to_numpy()).sum(); G = len(s)
        se = np.sqrt((s ** 2).sum() * G / (G - 1)) / (mu * zt * zt).sum()
        return dict(k=k, lo=k - 1.96 * se, hi=k + 1.96 * se, se=se, repairs=int(y.sum()), rows=int(np.sum(mask)), used=len(y), weeks=G, it=it + 1)

    def models(w, k, area='EPN', floor=False, capexit=True):
        """savings in % of fault-hours: A AsymODE, T twin (own O in the additional faults), F twin with the additional faults
           fixed at their recorded path, E every repair faster"""
        T = np.arange(ST0, ST1); o = w.OH[area][T]; u = w.uH[area]; m = w.hit & w.ok & (w.ar == area)
        N = np.bincount(w.a[m], minlength=NH + 400)[T + 1].astype(float)
        D = np.bincount(w.b[m if capexit else m & ~w.cap], minlength=NH + 400)[T].astype(float)
        v = lambda x: 1 / (1 + k * x / u)
        h = np.array([d / (v(x) * x) if x > 0 else 0. for d, x in zip(D, o)]); two = np.where(o >= 2 * u, 2., 1.)
        step = {'A': lambda x, i, q: N[i] - v(x / q) * h[i] * x, 'T': lambda x, i, q: N[i] + (1 - v(x)) * h[i] * x - q * h[i] * x,
                'F': lambda x, i, q: N[i] + (1 - v(o[i])) * h[i] * o[i] - q * h[i] * x, 'E': lambda x, i, q: N[i] - q * v(x) * h[i] * x}
        out = {}
        for nm, fn in step.items():
            tot = []
            for q in (np.ones(len(T)), two):
                x, s, neg = o[0], 0., 0
                for i in range(len(T)):
                    s += x; neg += x < 0; x = x + fn(x, i, q[i]); x = max(x, 0.) if floor else x
                tot.append(s)
            out[nm] = 100 * (1 - tot[1] / tot[0]); out[nm + 'neg'] = neg; out[nm + 'base'] = tot[0] / o.sum()
        ex = ((1 - v(o)) * h * o).sum()
        return dict(out, extra=ex / N.sum(), total=1 + ex / N.sum(), N=N.sum(), D=D.sum(), hmax=h.max(), hours2=(two == 2).mean())


def say(w, r):
    p, lo, hi = (w.models(x) for x in (r["k"], max(r["lo"], 0), r["hi"])); q = {"asymode": "A", "twin": "T", "twin, added faults held": "F", "every repair faster": "E"}
    return dict(k=float(r["k"]), interval=[float(r["lo"]), float(r["hi"])], repairs=r["repairs"], saved={n: float(p[v]) for n, v in q.items()}, saved_at_the_ends_of_the_interval=[float(lo["A"]), float(hi["A"])], needed_over_recorded=float(p["total"]))


def main():
    w = World(); R = w.R; t = R.t.to_numpy(); out = dict(faults=len(w.K), storm_hit_codes=list(w.S.index), storm_hit_faults=int(w.K.hit.sum()), by_area=w.K[w.hit].groupby("area").size().to_dict(), usual={k: float(v) for k, v in w.uH.items()}, largest_backlog=dict(storm=float(w.OH["EPN"][ST0:ST1].max()), other_weeks=float(max(np.r_[w.OH[x][:ST0], w.OH[x][ST1:]].max() for x in AREAS))))
    n = R.nw.to_numpy(); three = lambda m, f, l: {"all faults, other weeks": say(w, w.fit(m & ~w.storm, f, l)), "faults the weather did not cause, other weeks": say(w, w.fit(m & ~w.storm & n, f, l)), "all faults, with the storm": say(w, w.fit(m, f, l))}  # noqa: E731
    out["as first written"] = three(w.use, ("xy", "sh", "age", "mei"), ("lc", "lw3")); print(json.dumps(out["as first written"]["all faults, other weeks"]), flush=True)
    hs = w.K.sm.to_numpy()[R.f.to_numpy()] / 60; m = (w.six | w.raw[t]) & (t >= np.ceil(hs + 1)); ts = T0 + pd.to_timedelta(t, unit="h"); cut = [-1, 0, 1, 2, 5, 10, 20, 1e9]
    R["age12"] = np.digitize(t - hs, [1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72]); R["clock"] = (ts.month - 1) // 3 * 48 + ts.hour + 24 * (ts.dayofweek >= 5); R["cc"] = np.digitize(np.exp(R.lc), [2, 21, 201]); R["none"] = np.sin(t)
    R["before"], R["before, classes"] = R.lw3, pd.cut(R.w3, cut, labels=False); w.wea(-3, 3); R["around"], R["around, classes"] = R.lw3, pd.cut(R.w3, cut, labels=False)
    out["with the full definitions"] = three(m, ("xy", "clock", "age12", "mei", "cc"), ("around",)); print(json.dumps(out["with the full definitions"]["all faults, other weeks"]), flush=True); forms = []
    for age, clock, cust, wea in itertools.product(("age", "age12"), ("sh", "clock"), ("lc", "cc"), ("before", "before, classes", "around", "around, classes")):
        c = wea.endswith("classes"); f = ("xy", clock, age, "mei") + ("cc",) * (cust == "cc") + (wea,) * c; l = ("lc",) * (cust == "lc") + (wea,) * (not c) or ("none",); r = say(w, w.fit(m & ~w.storm, f, l)); forms.append(dict(age=age, clock=clock, customers=cust, weather_faults=wea, **r)); print(age, clock, cust, wea, "%.4f %.1f" % (r["k"], r["saved"]["asymode"]), flush=True)
    out["forms of the controls"] = forms; v = lambda g: [min(map(g, forms)), max(map(g, forms))]; out["range"] = dict(k=v(lambda q: q["k"]), **{x: v(lambda q, x=x: q["saved"][x]) for x in forms[0]["saved"]}); print(out["range"]); OUT.write_text(json.dumps(out) + "\n")  # noqa: E731


if __name__ == "__main__": main()
