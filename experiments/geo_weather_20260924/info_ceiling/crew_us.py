"""Registered (notes/US_CREWS_SCOPE_20261222_ZH.md): with the same damage, do storms with more workers end sooner? Published worker, pole and customer
counts of utility-storm pairs (results/.../us_crews_numbers.json, public statements with their sources) against recovery times from county outage records.

usage: python crew_us.py sample   (who is in, before any recovery time is computed)
       python crew_us.py read     (the registered readings)
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import pandas as pd

from probe import RES, ROOT

GULF = ["12033", "12113", "12091", "12131", "12059", "12133", "12005", "12063"]        # served by Gulf Power until it was merged into FPL
OUT = {15: "crews, not people", 50: "crews, not people", 60: "crews, and two storms together", 16: "workers of two storms together", 17: "no workers; poles of one district only", 58: "planned load shedding only",
       72: "own staff only", 44: "outside workers only", 40: "contractors only", 35: "outside workers only"}
WEAK = {2, 9, 20, 32, 33, 36, 38, 41, 42, 45, 57, 65, 66, 69, 76}                       # numbers the collectors trusted least (interim, preliminary, or seen in search summaries only)


def sample():
    D = pd.DataFrame(json.loads((RES / "us_crews_numbers.json").read_text())); D["why_out"] = D.id.map(OUT); D.loc[D.workers.isna() & D.why_out.isna(), "why_out"] = "no workers"; D["weak"] = D.id.isin(WEAK); return D


def show():
    D = sample(); A = D[D.why_out.isna()]; J = A[A.poles.notna()]; print(f"{len(D)} pairs; {len(A)} with workers and usable; {len(J)} of them with poles, from {J.event.nunique()} storms; poles per worker {np.quantile(J.poles / J.workers, [0, .25, .5, .75, 1]).round(3).tolist()}; correlation of log poles and log workers {np.corrcoef(np.log(J.poles), np.log(J.workers))[0, 1]:.2f}"); print(D[D.why_out.notna()].groupby("why_out").id.apply(list).to_string())


def counties():
    """Pair -> counties: main supplier by the public EIA-861 tables; for the three Texas wires companies the counties of the service-territory table."""
    from dm_utility import utilities
    import re
    fips, la, lo, cust, main, share, _ = utilities(); T = pd.read_excel(ROOT / "data/raw/eia/861/Service_Territory_2023.xlsx"); d = pd.read_excel(ROOT / "data/raw/eia/861/Sales_Ult_Cust_2023.xlsx", header=2); d = d.rename(columns={d.columns[1]: "u", d.columns[6]: "s", d.columns[4]: "svc", d.columns[23]: "n"}); d["n"] = pd.to_numeric(d.n, errors="coerce"); d["u"] = pd.to_numeric(d.u, errors="coerce")
    d = d[d.svc.isin(["Bundled", "Delivery"])]; N = d.groupby(["u", "s"]).n.sum(); gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1"); gz.columns = [c.strip() for c in gz.columns]
    norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(county|parish|city and borough|borough|census area|municipality)\b", "", str(s).lower().replace("saint ", "st ").replace("st. ", "st ")))  # noqa: E731
    key = {(u, norm(n)): g for u, n, g in zip(gz.USPS, gz.NAME, gz.GEOID)}; T["f"] = [key.get((s, norm(c))) for s, c in zip(T.State, T.County)]; X = T[T.f.isin(set(fips))]; X = X[[(N.get((u, s), 0) or 0) > 0 for u, s in zip(X["Utility Number"], X.State)]]; nums = np.unique(X["Utility Number"]); ut = np.array([nums[m] if m >= 0 else -1 for m in main]); f = np.array(fips); pos = {k: i for i, k in enumerate(fips)}
    def of(e, st, year):
        if e == "Gulf": return np.array([pos[k] for k in GULF if k in pos])
        n = [int(v) for v in str(e).split()]; q = np.isin(ut, n) & np.isin([k[:2] for k in f], st.split() if 17698 not in n else ["05", "22", "40", "48"])
        if set(n) & {8901, 44372, 3278, 20404}: q = np.isin(f, T[T["Utility Number"].isin(n)].f.dropna().unique())
        if 6452 in n and year < 2022: q &= ~np.isin(f, GULF)
        return np.flatnonzero(q)
    return of, cust


def durations(D):
    import dm_stage as S
    from congestion_border import BSTEPS
    from congestion_replication import EPS, T_ABS0
    from congestion_structure import EVIDENCE_CACHE
    E = []
    for p in (EVIDENCE_CACHE / "scaling_steps_2014_2017.parquet", BSTEPS):
        A = pd.read_parquet(p, columns=["ep", "tabs", "ls", "since", "cty"]).sort_values(["ep", "since"], kind="stable"); A["f"] = np.exp(A.ls) - EPS; g = A.groupby("ep"); E.append(pd.DataFrame(dict(cty=g.cty.first().astype(int), t=g.tabs.first(), f0=g.f.first(), s=3 * g.f.sum())))
    E = pd.concat(E, ignore_index=True); E["ts"] = T_ABS0 + pd.to_timedelta(E.t, unit="h"); of, cust = counties(); H, n, a = [], [], []
    for r in D.itertuples():
        q = E[E.cty.isin(of(r.eia, r.states_fips, int(r.start[:4]))) & (E.ts >= r.start) & (E.ts < pd.Timestamp(r.end) + pd.Timedelta(days=1))]; w = cust[q.cty]; H.append((w * q.s).sum() / max((w * q.f0).sum(), 1e-9) if len(q) else np.nan); n.append(len(q)); a.append((w * q.f0).sum())
    return D.assign(H=H, counties=n, out=a)


def ols(y, X, g):
    Mi = np.linalg.pinv(X.T @ X); b = Mi @ X.T @ y; return b


def fit(D, load, B=2000):
    y, X = np.log(D.H.to_numpy()), np.c_[np.ones(len(D)), np.log(D[load].to_numpy(float)), np.log(D.workers.to_numpy(float))]; b = ols(y, X, None); k = pd.factorize(D.event)[0]; I = [np.flatnonzero(k == j) for j in range(k.max() + 1)]; rng = np.random.default_rng(1); Z, R = [], []; ld = np.log(D[load].to_numpy(float) / D.workers.to_numpy(float)); sp = lambda i: pd.Series(y[i]).corr(pd.Series(ld[i]), method="spearman")  # noqa: E731
    for _ in range(B):
        q = np.concatenate([I[j] for j in rng.integers(0, len(I), len(I))]); Z.append(ols(y[q], X[q], None)); R.append(sp(q))
    Z = np.array(Z); c = lambda v: np.quantile(v, [.025, .975]).tolist(); return dict(pairs=len(D), storms=len(I), load=[float(b[1]), *c(Z[:, 1])], workers=[float(b[2]), *c(Z[:, 2])], sum=[float(b[1] + b[2]), *c(Z[:, 1] + Z[:, 2])], rank_correlation_with_load_per_worker=[float(sp(np.arange(len(D)))), *c(R)], r2=float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def read():
    D = durations(sample()); D = D[D.H.notna() & (D.counties >= 1)]; A = D[D.why_out.isna()]; J = A[A.poles.notna()]; out = {}; f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
    main = "poles" if len(J) >= 15 else "customers"; out["primary load"] = main
    for nm, S, ld in (("PRIMARY: poles and workers", J, "poles"), ("customers and workers, all usable pairs", A, "customers"), ("customers and workers, the pairs with poles", J, "customers"), ("poles, without the weakest numbers", J[~J.weak], "poles"), ("customers, without the weakest numbers", A[~A.weak], "customers"), ("poles, partial worker counts included", D[D.poles.notna() & D.workers.notna() & ~D.id.isin([15, 50, 60, 16, 17, 58])], "poles")):
        r = fit(S, ld); out[nm] = r; print(f"{nm}: {r['pairs']} pairs, {r['storms']} storms | {ld} {f(r['load'])} | workers {f(r['workers'])} | sum {f(r['sum'])} | rank correlation with {ld} per worker {f(r['rank_correlation_with_load_per_worker'])} | R2 {r['r2']:.2f}")
    out["pairs"] = [dict(id=int(r.id), hours_out=round(float(r.H), 2), county_episodes=int(r.counties), used=bool(pd.isna(r.why_out))) for r in D.itertuples()]; (RES / "crew_us_read.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in J.sort_values("H").itertuples(): print(f"   {r.H:6.1f} h | {r.event[:30]:30s} {r.utility[:28]:28s} | poles {r.poles:7.0f} workers {r.workers:7.0f} customers {r.customers:9.0f} | counties {r.counties}")


if __name__ == "__main__":
    {"sample": show, "read": read}[_ARGS[0]]()
