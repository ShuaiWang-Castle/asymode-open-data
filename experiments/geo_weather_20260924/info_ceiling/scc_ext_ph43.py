"""PH43 build (notes/SCC_20261220_ZH.md, registered 2026-12-21 17:31, before any build or reading): test-period totals of
three aggregate kinds never evaluated before, at the hindcast origin, with scc_ext.py's county draws and correlogram
reordering (same seeds, same correlogram as PHX).

  cwa       one storm's counties in one NWS forecast office area (latest UGC snapshot, county UGCs; first WFO code if several)
  division  one storm's counties in one Census division (by state FIPS)
  ba        one storm's counties served by utilities of one balancing authority (statics_v1.territory as for the daily
            origin's utility kind; utility to BA from the same year's EIA-861 Sales_Ult_Cust; 2017 tables for J11,
            2023 tables for J4); a county may belong to several BAs; identical member sets kept once
  every kind: >= NMIN counties; a member set identical to an aggregate of an old kind in the same storm is dropped

Also stores cell2 and checks it bit for bit against PHX seed 0 before going on.
  python scc_ext_ph43.py smoke         J4, 60 test storms, seed 0: shapes and checks only (no readings)
  python scc_ext_ph43.py run J4|J11    -> nfc_parts/PHN_{split}.npz and PHN_{split}_meta.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import scc_ext as X  # noqa: E402
from probe import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments" / "geo_weather_20260924" / "panel_v1"))
import statics_v1 as sv  # noqa: E402

RAW = ROOT / "data" / "raw"
NEW = ("cwa", "division", "ba")
DIVISION = {1: (9, 23, 25, 33, 44, 50), 2: (34, 36, 42), 3: (17, 18, 26, 39, 55), 4: (19, 20, 27, 29, 31, 38, 46),
            5: (10, 11, 12, 13, 24, 37, 45, 51, 54), 6: (1, 21, 28, 47), 7: (5, 22, 40, 48), 8: (4, 8, 16, 30, 32, 35, 49, 56),
            9: (2, 6, 15, 41, 53)}
STATE_DIV = {s: d for d, ss in DIVISION.items() for s in ss}


def fips_rows(split, R):
    """County FIPS per row of R (same construction and coordinate check as scc_ext.meta_rows)."""
    df = X.ck_data(0, False)[0]
    if split == "J11":
        d3 = pd.read_parquet(X.jp.P3 / "regional_context_rows.parquet")
        df = pd.concat([df[d3.columns.intersection(df.columns)], d3[d3.columns.intersection(df.columns)]])
    lat = np.degrees(np.arcsin(R["xyz"][:, 2] / X.R_EARTH)); lon = np.degrees(np.arctan2(R["xyz"][:, 1], R["xyz"][:, 0]))
    assert len(df) == len(lat) and np.abs(df.lat.to_numpy(float) - lat).max() < 1e-6 and np.abs(df.lon.to_numpy(float) - lon).max() < 1e-6
    return df.county.astype(str).str.zfill(5).to_numpy()


def map_cwa():
    import pyogrio
    cb = pyogrio.read_dataframe(str(RAW / "census" / "cb_county" / "cb_2023_us_county_500k.shp"), read_geometry=False)
    st2fp = dict(zip(cb.STUSPS.astype(str), cb.STATEFP.astype(str).str.zfill(2)))
    snap = pd.read_parquet(RAW / "nws" / "ugc" / "ugc_snapshot_index.parquet")
    last = snap[snap.snapshot == snap.snapshot.max()]
    last = last[last.ugc.str[2] == "C"]
    ver = pd.read_parquet(RAW / "nws" / "ugc" / "ugc_versions.parquet", columns=["ugc", "wfo", "vhash"])
    m = last.merge(ver, on=["ugc", "vhash"], how="left")
    out = {}
    for u, w in zip(m.ugc.astype(str), m.wfo.tolist()):
        sf = st2fp.get(u[:2])
        if sf is not None and isinstance(w, str) and len(w) >= 3 and w[:3].isalpha():
            out[sf + u[3:6]] = (w[:3],)                   # concatenated codes (two offices): the first, as registered
    return out


def map_ba(split):
    year = 2017 if split == "J11" else 2023
    t = sv.territory(year)
    st = [c for c in t.columns if c.strip() == "State"][0]
    terr = pd.DataFrame(dict(GEOID=t.GEOID.astype(str).str.zfill(5), u=pd.to_numeric(t.u, errors="coerce"),
                             State=t[st].astype(str).str.upper().str.strip()))
    sub = "861_2017" if year == 2017 else "861"
    s = pd.read_excel(RAW / "eia" / sub / f"Sales_Ult_Cust_{year}.xlsx", header=2)
    txt = lambda c: s[c].map(lambda x: x.strip().upper() if isinstance(x, str) and x.strip() else None)  # noqa: E731
    s = pd.DataFrame(dict(u=pd.to_numeric(s["Utility Number"], errors="coerce"), State=txt("State"), ba=txt("BA Code")))
    s = s.dropna().drop_duplicates()
    j = terr.merge(s, on=["u", "State"], how="inner")[["GEOID", "ba"]].drop_duplicates()
    return j.groupby("GEOID")["ba"].apply(lambda x: tuple(sorted(set(x)))).to_dict()


def map_division(fips):
    return {f: (STATE_DIV[int(f[:2])],) for f in set(fips.tolist()) if int(f[:2]) in STATE_DIV}


def new_groups(R, v, fips, maps, G_old):
    gv = R["g"][v]; loc = {int(s): np.flatnonzero(gv == s) for s in np.unique(gv)}
    old = {}
    for _, (mem, sto) in G_old.items():
        for m, s in zip(mem, sto):
            old.setdefault(int(s), set()).add(tuple(sorted(np.asarray(m).tolist())))
    G, dropped = {}, {}
    for kind in NEW:
        mem, sto, nd = [], [], 0
        for s, ii in loc.items():
            bag = {}
            for i in ii:
                for key in maps[kind].get(fips[v[i]], ()):
                    bag.setdefault(key, []).append(int(i))
            seen = set()
            for key in sorted(bag, key=str):
                m = tuple(sorted(bag[key]))
                if len(m) < X.NMIN or m in seen:
                    continue
                seen.add(m)
                if m in old.get(s, set()):
                    nd += 1; continue
                mem.append(np.array(m, dtype=np.int64)); sto.append(s)
        G[kind] = (mem, np.array(sto, dtype=np.int64)); dropped[kind] = nd
    return G, dropped


def run(split, smoke):
    R, _ = X.rows_b(split, 0, False); M = X.meta_rows(split, R); stock = R["stock"]; J = [R["lags"].index(x) for x in X.EVAL]
    fl = R["fold"]; fips = fips_rows(split, R)
    meta_x = json.loads((X.jn.PARTS / f"PHX_{split}_meta.json").read_text()); cg = meta_x["correlogram"]
    A, P4, Y4a = X.jan.analog_sets(R)
    te = np.flatnonzero(fl == X.jh.TEST); pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te))
    use = np.unique(R["g"][te]); use = use[:60] if smoke else use
    te_u = te[np.isin(R["g"][te], use)]; obs = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs[te_u]).all(1)]
    yv = X.WTS[0] * stock[v] + (obs[v] * np.array(X.WTS[1:])).sum(1)
    G_old = X.build_groups(R, v, M)
    maps = dict(cwa=map_cwa(), division=map_division(fips), ba=map_ba(split))
    cover = {k: float(np.mean([f in maps[k] for f in fips[v]])) for k in NEW}
    G_new, dropped = new_groups(R, v, fips, maps, G_old)
    G = {"cell2": G_old["cell2"], **G_new}
    edges = (10, 20, 50)
    sizes = {k: np.bincount(np.searchsorted(edges, np.array([len(m) for m in g[0]], dtype=int), side="right"), minlength=4).tolist()
             for k, g in G.items()}
    meta = dict(split=split, correlogram=cg, QL=X.QL.tolist(), kinds=sorted(G), seeds=list(X.SEEDS), groups_test={k: len(g[0]) for k, g in G.items()},
                sizes_test=sizes, dropped_identical_to_old=dropped, rows_mapped=cover, seeds_done=[])
    print(f"PHN {split}: rows {len(v)} | storms {len(use)} | groups {meta['groups_test']} | size classes {sizes} | "
          f"dropped {dropped} | rows mapped {({k: round(c, 3) for k, c in cover.items()})}", flush=True)
    Zx = np.load(X.jn.PARTS / f"PHX_{split}.npz")
    store = {}
    for sd in ((0,) if smoke else X.SEEDS):
        E = X.jan.an_draws(R, A, P4, Y4a, te, pos, sd, use); Xte = X.wl_from(R, v, stock[v], E[pos[v]], J)
        res = X.period_totals(R, v, Xte, yv, stock[v], G, cg, sd, M)
        if sd == 0:
            c = res["cell2"]; ref_st = Zx["test|cell2|storm"]; keep = np.isin(ref_st, use)
            ok = np.array_equal(c["storm"], ref_st[keep]) and np.array_equal(c["n"], Zx["test|cell2|n"][keep])
            for f in ("q_IND", "q_C3R", "q_C3P"):
                ok = ok and np.array_equal(c[f], Zx[f"test|cell2|{f}|s0"][keep])
            ok = ok and np.array_equal(c["DE"], Zx["test|cell2|DE|s0"][keep]) and np.array_equal(c["y"], Zx["test|cell2|y"][keep])
            print(f"  PHN {split} seed 0: cell2 identical to PHX on these storms: {ok}", flush=True)
            if not ok and not smoke:
                raise SystemExit("cell2 does not reproduce PHX; stopping as registered")
        for kind, r in res.items():
            for k, x in r.items():
                if k in ("n", "storm", "y", "T0", "time", "year") and sd != X.SEEDS[0]:
                    continue
                store[f"test|{kind}|{k}" + ("" if k in ("n", "storm", "y", "T0", "time", "year") else f"|s{sd}")] = x
        meta["seeds_done"].append(sd)
        if smoke:
            mono = all(np.all(np.diff(r["q_C3R"], axis=1) >= -1e-6) for r in res.values())
            fin = all(np.isfinite(x).all() for r in res.values() for x in r.values() if isinstance(x, np.ndarray))
            print(f"  smoke PHN {split} seed {sd}: kinds {sorted(res)} | quantiles monotone {mono} | finite {fin}", flush=True)
        else:
            print(f"  PHN {split} seed {sd} done", flush=True)
    if not smoke:
        np.savez_compressed(X.jn.PARTS / f"PHN_{split}.npz", **store)
        (X.jn.PARTS / f"PHN_{split}_meta.json").write_text(json.dumps(X.s3.jsonable(meta)))


if __name__ == "__main__":
    stage = _ARGS[0] if _ARGS else ""
    if stage == "smoke":
        run("J4", True)
    elif stage == "run":
        run(_ARGS[1], False)
    else:
        raise SystemExit(__doc__)
