"""PH44 build (notes/SCC_20261220_ZH.md, registered 2026-12-21 18:30, before any build or reading): test-period totals of the
three new aggregate kinds of PH43 (and 2-degree regions, for the check) with C3 reordered by each truncation cap's correlogram
(PH39C constants for T < 50, PH38C arm 0 for T = 50), seeds 0-2, the same county draws, aggregates and reordering streams as
PHN (scc_ext_ph43.py) and PH39C / PH38C (rt_ph38_c3.py, which also skips the permuted copy).
Checks before anything is stored; either failing stops the build:
  (a) at every cap, seed 0: the 2-degree q_C3R0 equals the stored PH39C / PH38C test 2-degree q_C3R0 (atol 1e-5);
  (b) the new kinds' q_IND equals PHN for seeds 0-2 exactly.
  python scc_ext_ph44.py smoke         J4, 60 test storms, seed 0, T = 20: shapes and checks only (no readings)
  python scc_ext_ph44.py run J4|J11    -> nfc_parts/PHN44_{split}_T{T}.npz and PHN44_{split}_meta.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import scc_ext_ph43 as N3  # noqa: E402  (imports scc_ext as X; no work at import)

X = N3.X
CAPS = (10, 20, 30, 50)
SEEDS = (0, 1, 2)
FIELDS = ("n", "storm", "y", "T0", "time", "year")


def cap_source(split, T):
    stem = f"PH38C_hindcast_{split}" if T == 50 else f"PH39C_hindcast_{split}_T{T}"
    m = json.loads((X.jn.PARTS / f"{stem}_meta.json").read_text()); c = m["correlogram_arm0"] if T == 50 else m["correlogram"]
    return {k: float(c[k]) for k in ("a", "l", "b")}, stem


def run(split, smoke):
    t00 = time.time()
    orig = X.reorder_storm                                        # as rt_ph38_c3.py: no permuted copy (does not change C3R)
    X.reorder_storm = lambda Xs, xyz, a, l, b, sd, s, perm_too=True, b_alt=(): orig(Xs, xyz, a, l, b, sd, s, False, ())
    caps = (20,) if smoke else CAPS; seeds = (0,) if smoke else SEEDS
    R, _ = X.rows_b(split, 0, False); M = X.meta_rows(split, R); stock = R["stock"]; J = [R["lags"].index(x) for x in X.EVAL]
    fl = R["fold"]; fips = N3.fips_rows(split, R)
    A, P4, Y4a = X.jan.analog_sets(R)
    te = np.flatnonzero(fl == X.jh.TEST); pos = np.full(len(R["g"]), -1); pos[te] = np.arange(len(te))
    use = np.unique(R["g"][te]); use = use[:60] if smoke else use
    te_u = te[np.isin(R["g"][te], use)]; obs = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs[te_u]).all(1)]
    yv = X.WTS[0] * stock[v] + (obs[v] * np.array(X.WTS[1:])).sum(1)
    G_old = X.build_groups(R, v, M)
    maps = dict(cwa=N3.map_cwa(), division=N3.map_division(fips), ba=N3.map_ba(split))
    G_new, dropped = N3.new_groups(R, v, fips, maps, G_old)
    G = {"cell2": G_old["cell2"], **G_new}
    Zn = np.load(X.jn.PARTS / f"PHN_{split}.npz")
    src = {T: cap_source(split, T) for T in caps}
    Zc = {T: np.load(X.jn.PARTS / f"{src[T][1]}.npz") for T in caps}
    store = {T: {} for T in caps}; checks = dict(a={}, b={})
    for sd in seeds:
        t0 = time.time()
        E0 = X.jan.an_draws(R, A, P4, Y4a, te, pos, sd, use); Xte = X.wl_from(R, v, stock[v], E0[pos[v]], J)
        for T in caps:
            res = X.period_totals(R, v, Xte, yv, stock[v], G, src[T][0], sd, M)
            if sd == 0:                                           # check (a)
                c = res["cell2"]; ref_st = Zc[T]["test|cell2|storm"]; keep = np.isin(ref_st, use)
                ok = np.array_equal(c["storm"], ref_st[keep]) and np.array_equal(c["n"], Zc[T]["test|cell2|n"][keep])
                ok = bool(ok and np.allclose(c["q_C3R"], Zc[T]["test|cell2|q_C3R0|s0"][keep], atol=1e-5))
                checks["a"][str(T)] = ok
                print(f"  PH44 {split} T={T} seed 0: 2-degree C3 totals reproduce {src[T][1]}: {ok}", flush=True)
                if not ok:
                    raise SystemExit("check (a) failed; stopping as registered")
            ok_b = True                                           # check (b)
            for kind in N3.NEW:
                r = res[kind]; ref_st = Zn[f"test|{kind}|storm"]; keep = np.isin(ref_st, use)
                ok_b = ok_b and np.array_equal(r["storm"], ref_st[keep]) and np.array_equal(r["n"], Zn[f"test|{kind}|n"][keep])
                ok_b = ok_b and np.array_equal(r["q_IND"], Zn[f"test|{kind}|q_IND|s{sd}"][keep])
            checks["b"][f"T{T}|s{sd}"] = bool(ok_b)
            if not ok_b:
                raise SystemExit(f"check (b) failed at T={T}, seed {sd}; stopping as registered")
            for kind, r in res.items():
                for f_ in FIELDS:
                    store[T].setdefault(f"test|{kind}|{f_}", r[f_])
                store[T][f"test|{kind}|q_IND|s{sd}"] = r["q_IND"]; store[T][f"test|{kind}|q_C3R0|s{sd}"] = r["q_C3R"]
                store[T][f"test|{kind}|DE|s{sd}"] = r["DE"]
        if smoke:
            fin = all(np.isfinite(x).all() for x in store[caps[0]].values() if isinstance(x, np.ndarray) and x.dtype.kind == "f")
            print(f"  smoke PH44 {split} seed {sd}: kinds {sorted(G)} | arrays {len(store[caps[0]])} | finite {fin} | "
                  f"checks a {checks['a']} b {checks['b']} | {time.time() - t0:.0f}s (no readings)", flush=True)
        else:
            print(f"  PH44 {split} seed {sd} done {time.time() - t0:.0f}s", flush=True)
    if smoke:
        return
    for T in caps:
        np.savez_compressed(X.jn.PARTS / f"PHN44_{split}_T{T}.npz", **store[T])
    meta = dict(split=split, design="notes/SCC_20261220_ZH.md PH44 (registered 2026-12-21 18:30, before any build or reading)",
                caps={str(T): dict(correlogram=src[T][0], source=src[T][1]) for T in caps}, seeds=list(seeds), checks=checks,
                groups_test={k: len(g[0]) for k, g in G.items()}, dropped_identical_to_old=dropped)
    (X.jn.PARTS / f"PHN44_{split}_meta.json").write_text(json.dumps(X.s3.jsonable(meta)))
    print(f"PH44 {split} build done {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__":
    stage = _ARGS[0] if _ARGS else ""
    if stage == "smoke":
        run("J4", True)
    elif stage == "run":
        run(_ARGS[1], False)
    else:
        raise SystemExit(__doc__)
