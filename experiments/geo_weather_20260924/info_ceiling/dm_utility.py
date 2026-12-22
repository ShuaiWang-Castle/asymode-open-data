"""Data mining for the design (exploratory, public US data 2018-2025): do neighbours that share a utility matter more than neighbours at the
same distance that do not? The state-line test used state lines; here the crew boundary is the utility territory (EIA-861, 2023).

The steps, outcome and controls are those of congestion_border.py (cached step table); only the ring parts are recomputed.
Two readings per split: within an episode (county-episode effects: does recovery speed up when the neighbours' backlog clears?) and between
episodes (the neighbours' outage at the start of the step series, county effects: does it tell how slow this storm is?).

Outcome: made-up borders give a pattern of the same size (dm_region.py pseudo), so county data cannot tell crew borders from distance.

usage: python dm_utility.py map | parts <years...> | check | fit all|mix|half|near|four
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsmr

_ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
from congestion_border import BSTEPS, DATA_START, RINGS, part_values
import congestion_border_x as cbx
from congestion_border_x import fit_g
from congestion_replication import T_ABS0, county_table, haversine, load_span
from congestion_structure import EVIDENCE_CACHE
from probe import RES, ROOT

OUT = EVIDENCE_CACHE / "dm_utility_{}.parquet"


def fast_demean(V, groups, wt, tol=1e-9):
    """Residuals of V on the two sets of fixed effects (unit weights): the same projection as congestion_fe.demean, solved by least squares."""
    n = len(V); C = []
    for g in groups:
        m = np.bincount(g); C.append(sparse.csr_matrix((1 / np.sqrt(m[g]), (np.arange(n), g)), shape=(n, len(m))))
    Z = sparse.hstack(C).tocsr(); V = np.asarray(V, float); return np.stack([v - Z @ lsmr(Z, v, atol=tol, btol=tol, maxiter=5000)[0] for v in V.T], 1)


cbx.demean = fast_demean


def utilities():
    """Customers of each utility by county: known utility-state totals and county totals, spread over the counties each utility serves (iterative
    proportional fitting on the EIA-861 territory list). Returns the main utility of every county and its share."""
    fips, la, lo, cust = county_table(); gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1"); gz.columns = [c.strip() for c in gz.columns]
    norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(county|parish|city and borough|borough|census area|municipality)\b", "", str(s).lower().replace("saint ", "st ").replace("st. ", "st ")))  # noqa: E731
    key = {(u, norm(n)): g for u, n, g in zip(gz.USPS, gz.NAME, gz.GEOID)}; T = pd.read_excel(ROOT / "data/raw/eia/861/Service_Territory_2023.xlsx"); T["f"] = [key.get((s, norm(c))) for s, c in zip(T.State, T.County)]
    d = pd.read_excel(ROOT / "data/raw/eia/861/Sales_Ult_Cust_2023.xlsx", header=2); d = d.rename(columns={d.columns[1]: "u", d.columns[6]: "s", d.columns[4]: "svc", d.columns[23]: "n"}); d["n"] = pd.to_numeric(d.n, errors="coerce"); d["u"] = pd.to_numeric(d.u, errors="coerce")
    d = d[d.svc.isin(["Bundled", "Delivery"])]; N = d.groupby(["u", "s"]).n.sum(); ix = {f: k for k, f in enumerate(fips)}; T = T[T.f.isin(ix)].copy(); T["n"] = [N.get((u, s), np.nan) for u, s in zip(T["Utility Number"], T.State)]; matched = T.n.notna().mean(); T = T[T.n > 0]
    us = pd.MultiIndex.from_arrays([T["Utility Number"], T.State]); ui, uu = pd.factorize(us); ci = T.f.map(ix).to_numpy(); tot = np.array([N[k] for k in uu], float); w = cust[ci] * tot[ui]
    for _ in range(200):
        w *= (tot / np.maximum(np.bincount(ui, w, len(uu)), 1e-9))[ui]; w *= (cust / np.maximum(np.bincount(ci, w, len(fips)), 1e-9))[ci]
    num = np.array([k[0] for k in uu]); W = sparse.csr_matrix((w, (ci, pd.factorize(num)[0][ui])), shape=(len(fips), len(np.unique(num)))); D = np.asarray(W.todense()); main = D.argmax(1); share = D.max(1) / np.maximum(D.sum(1), 1e-9); main[D.sum(1) <= 0] = -1 - np.flatnonzero(D.sum(1) <= 0)
    return fips, la, lo, cust, main, share, matched


def mats():
    fips, la, lo, cust, main, share, _ = utilities(); D = haversine(la, lo, la, lo); st = np.array([f[:2] for f in fips]); same, su = st[:, None] == st[None], main[:, None] == main[None]; P = {}
    for r in (0, 1):
        a, b = RINGS[r]; inr = (D > a) & (D <= b); P[f"su{r}"], P[f"ou{r}"] = inr & su, inr & ~su
    inr = (D > RINGS[0][0]) & (D <= RINGS[0][1]); P["ss"], P["sd"], P["ds"], P["dd"] = inr & same & su, inr & same & ~su, inr & ~same & su, inr & ~same & ~su
    P = {k: sparse.csr_matrix(v.astype(np.float64)) for k, v in P.items()}; return P, {k: np.asarray(K @ cust).ravel() for k, K in P.items()}, {k: np.asarray(K.multiply(D) @ cust).ravel() for k, K in P.items()}, fips


def parts(years):
    P, pc, _, fips = mats(); col = {f: j for j, f in enumerate(fips)}; A = pd.read_parquet(BSTEPS, columns=["cty", "tabs", "r0"]); hr = A.tabs.to_numpy().astype(np.int64); c = A.cty.to_numpy().astype(np.int64)
    for Y in map(int, years):
        h0 = int((pd.Timestamp(f"{Y}-01-01") - T_ABS0) / pd.Timedelta(hours=1)); h1 = int((pd.Timestamp(f"{Y + 1}-01-01") - T_ABS0) / pd.Timedelta(hours=1)); m = np.flatnonzero((hr >= h0) & (hr < h1)); t0 = max(T_ABS0 + pd.Timedelta(hours=h0), DATA_START)
        df = load_span(t0, T_ABS0 + pd.Timedelta(hours=h1)); NH = h1 - h0; q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy(); ran = np.bincount(q, minlength=4 * NH) >= 5; k = ran[q]; j = df.fips.map(col); k &= j.notna().to_numpy()
        counts = np.bincount(j[k].astype(int).to_numpy() * NH + q[k] // 4, df.customers_out.to_numpy(float)[k], len(fips) * NH).reshape(len(fips), NH); nr = ran[:4 * NH].reshape(NH, 4).sum(1); R = pd.DataFrame({"row": m}); raw = {}
        for nm, K in P.items():
            R[nm], raw[nm] = part_values(K, pc[nm], counts, nr, c[m], hr[m] - h0)
        chk = np.log1p(100 * np.clip((raw["su0"] + raw["ou0"]) / np.maximum(nr[hr[m] - h0], 1) / np.maximum(pc["su0"][c[m]] + pc["ou0"][c[m]], 1), 0, 1)); print(Y, "steps", len(m), "| largest difference of the rebuilt 0-50 km ring from the cached one", float(np.abs(chk - A.r0.to_numpy()[m]).max()), flush=True)
        R.to_parquet(str(OUT).format(Y))


def table():
    A = pd.read_parquet(BSTEPS).reset_index(drop=True); B = pd.concat([pd.read_parquet(p) for p in sorted(EVIDENCE_CACHE.glob("dm_utility_20*.parquet"))]).set_index("row").sort_index(); A = A.join(B, how="left"); assert A.su0.notna().all()
    A = A.sort_values(["ep", "since"], kind="stable").reset_index(drop=True); names = ["su0", "ou0", "su1", "ou1", "ss", "sd", "ds", "dd", "r2", "r3", "s0", "o0", "s1", "o1"]; g = A.groupby("ep", sort=False)[names].transform("first")
    return A.join(g.add_suffix("_g"))


def fit(which):
    A = table(); P, pc, dm, fips = mats(); c = A.cty.to_numpy().astype(np.int64); f = lambda v: "absorbed" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    if which == "four":
        m = (pc["ss"][c] > 0) & (pc["sd"][c] > 0) & (pc["dd"][c] > 0); S = A[m].reset_index(drop=True); X = [x for x in ["ss", "sd", "ds", "dd", "su1", "ou1", "r2", "r3"] if S[x].std() > 0]; w = fit_g(S, X, unit="ep"); b = fit_g(S, [x + "_g" for x in X])
        print(f"four parts of the 0-50 km ring ({len(S)} steps, {S.clA.nunique()} storms): same state & utility / same state, other utility / other state, same utility / other state & utility\n   within:  " + " | ".join(f(w.get(x)) for x in ("ss", "sd", "ds", "dd")) + "\n   between: " + " | ".join(f(b.get(x + "_g")) for x in ("ss", "sd", "ds", "dd"))); return dict(within=w, between=b)
    cs, co = pc["su0"][c], pc["ou0"][c]; both = (cs > 0) & (co > 0); ds, do = dm["su0"][c] / np.maximum(cs, 1), dm["ou0"][c] / np.maximum(co, 1); q = co / np.maximum(cs + co, 1)
    m = dict(all=np.ones(len(A), bool), mix=both & (q > .3) & (q < .7), half=both & (q >= .5), near=both & (do <= ds))[which]; S = A[m].reset_index(drop=True); X = ["su0", "ou0", "su1", "ou1", "r2", "r3"]; w = fit_g(S, X, ratio=("ou0", "su0"), unit="ep"); b = fit_g(S, [x + "_g" for x in X], ratio=("ou0_g", "su0_g"))
    print(f"{which}: {len(S)} steps, {S.clA.nunique()} storms, {S.cty.nunique()} counties; mean distance same {np.mean(ds[m][cs[m] > 0]):.0f} / other {np.mean(do[m][co[m] > 0]):.0f} km\n   within an episode: same utility {f(w['su0'])} | other utility {f(w['ou0'])} | ratio {f(w.get('ratio'))}\n   between episodes:  same utility {f(b['su0_g'])} | other utility {f(b['ou0_g'])} | ratio {f(b.get('ratio'))}", flush=True); return dict(within=w, between=b)


def check():
    """The fast solver against the stored state-line results (congestion_border.json fit b_direct is not stored; the between fit is)."""
    A = table(); S = A[(A.cs0 > 0) & (A.co0 > 0)]; S = S[S.co0 / (S.cs0 + S.co0) >= .5].reset_index(drop=True); r = fit_g(S, cbx.XD, ratio=("o0_g", "s0_g")); o = json.loads((RES / "congestion_border_x.json").read_text())["fits"]["b_direct"]
    print("largest difference from the stored between-episode state-line fit:", max(abs(x - y) for k in ("s0_g", "o0_g", "s1_g", "o1_g", "ratio") for x, y in zip(r[k], o[k])), "| stored", [round(v, 3) for v in o["s0_g"]], [round(v, 3) for v in o["o0_g"]])


if __name__ == "__main__":
    if _ARGS[0] == "map":
        fips, la, lo, cust, main, share, matched = utilities(); st = np.array([f[:2] for f in fips]); print("counties", len(fips), "| territory rows with customers", round(float(matched), 3), "| no utility found", int((main < 0).sum()), "| distinct main utilities", len(np.unique(main)), "| share of the main utility, quartiles", np.round(np.quantile(share, [.25, .5, .75]), 2)); u, n = np.unique(main, return_counts=True); print("counties per main utility, largest", np.sort(n)[::-1][:12], "| main utilities in more than one state", int(sum(len(np.unique(st[main == k])) > 1 for k in u)))
    elif _ARGS[0] == "parts":
        parts(_ARGS[1:])
    elif _ARGS[0] == "check":
        check()
    else:
        (RES / f"dm_utility_{_ARGS[1]}.json").write_text(json.dumps(fit(_ARGS[1]), indent=1) + "\n")
