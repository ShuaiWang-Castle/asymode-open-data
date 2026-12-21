"""PH45 (notes/SCC_20261220_ZH.md, written 2026-12-21 19:25 before running; post hoc, descriptive, changes no verdict).
Membership overlap of the new-kind aggregates of PH43 with the original-kind aggregates of the same storm (hindcast origin).

Memberships are rebuilt with scc_ext_ph43's construction (same rows, maps and de-duplication). Checks:
  (a) every new-kind aggregate has the size and storm of PHN, element by element (smoke: same pairs for its 60 storms);
  (b) every original-kind aggregate has the size and storm of PHX test, element by element (smoke: same pairs);
  (c) run only: coverage of the >= 50 class on the full new-kind sample equals rt_ph43.json H1 / H2 / H4 (atol 1e-12).
Readings:
  membership (no outcomes): J* = max Jaccard similarity of a new-kind aggregate to any original-kind aggregate of its storm,
    and its share of the storm's counties; per size class the median J*, share J* >= 0.9 and share J* >= 0.5; for >= 50 also the
    number of storms, the share held by the ten storms with most such aggregates, and the share holding at least half of the
    storm's counties;
  coverage (descriptive): CONF1, C3 and SZC on new-kind aggregates of >= 50 counties with J* < 0.5 and with J* >= 0.5, ten seeds,
    PH43 calibration, storm bootstrap 95% intervals (B = 2000).
Interpretation written before running (notes PH45): low-overlap subset >= 40 in both periods and in both CONF1 <= 0.86 and C3 in
[0.85, 0.96] -> 'holds on low-overlap aggregates'; fewer than 40 in a period -> 'too few to check'; otherwise 'does not hold'.
  python rt_ph45.py smoke        J4, 60 storms: checks and shapes only (no readings)
  python rt_ph45.py run          -> results/v1/info_ceiling/rt_ph45.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
SMOKE = bool(_ARGS) and _ARGS[0] == "smoke"
sys.argv = sys.argv[:1]
import scc_ext_ph43 as N43  # noqa: E402  (imports scc_ext as X)

X = N43.X
sys.argv = sys.argv[:1] + (["smoke"] if SMOKE else [])
import rt_ph43 as H43  # noqa: E402  (SEEDS = (0,) in smoke, 0-9 otherwise)

sys.argv = sys.argv[:1]
E, Q2 = H43.E, H43.Q2
OLDK = ("cell2", "cell4", "compact5", "compact10", "compact20", "corridor5", "corridor10", "corridor20", "state", "storm")
NEWK = H43.NEWK
JCUT, MIN_SUB, B = 0.5, 40, 2000


def memberships(split, smoke):
    """Same construction as scc_ext_ph43.run up to new_groups."""
    R, _ = X.rows_b(split, 0, False); M = X.meta_rows(split, R); stock = R["stock"]; J = [R["lags"].index(x) for x in X.EVAL]
    fl = R["fold"]; fips = N43.fips_rows(split, R)
    te = np.flatnonzero(fl == X.jh.TEST)
    use = np.unique(R["g"][te]); use = use[:60] if smoke else use
    te_u = te[np.isin(R["g"][te], use)]; obs = R["Y"][:, J] * stock[:, None]; v = te_u[np.isfinite(obs[te_u]).all(1)]
    G_old = X.build_groups(R, v, M)
    maps = dict(cwa=N43.map_cwa(), division=N43.map_division(fips), ba=N43.map_ba(split))
    G_new, _ = N43.new_groups(R, v, fips, maps, G_old)
    gv = R["g"][v]; loc = {int(s): np.flatnonzero(gv == s) for s in np.unique(gv)}
    return G_old, G_new, loc


def check_against(G, Z, kinds, prefix):
    ok = {}
    for k in kinds:
        n = np.array([len(m) for m in G[k][0]], dtype=np.int64); s = np.asarray(G[k][1], dtype=np.int64)
        zn, zs = Z[f"test|{k}|n"].astype(np.int64), Z[f"test|{k}|storm"].astype(np.int64)
        if prefix:          # smoke: the same (storm, size) pairs for the storms built, order aside
            keep = np.isin(zs, np.unique(s))
            ok[k] = bool(sorted(zip(s.tolist(), n.tolist())) == sorted(zip(zs[keep].tolist(), zn[keep].tolist())))
        else:
            ok[k] = bool(np.array_equal(n, zn) and np.array_equal(s, zs))
    return ok


def overlap(G_old, G_new, loc):
    """Per new kind: J* and the share of the storm's counties, in PHN order."""
    pos = {}
    for s, ii in loc.items():
        pos[s] = {int(i): j for j, i in enumerate(ii)}
    old_by_storm = {}
    for k in OLDK:
        for m, s in zip(*G_old[k]):
            old_by_storm.setdefault(int(s), []).append(np.asarray(m))
    out = {}
    for k in NEWK:
        mem, sto = G_new[k]; js, sh = np.zeros(len(mem)), np.zeros(len(mem))
        cache = {}
        for i, (m, s) in enumerate(zip(mem, sto)):
            s = int(s); ns = len(loc[s])
            if s not in cache:
                O = np.zeros((len(old_by_storm.get(s, [])), ns), bool)
                for r, o in enumerate(old_by_storm.get(s, [])):
                    O[r, [pos[s][int(x)] for x in o]] = True
                cache = {s: O}
            O = cache[s]; a = np.zeros(ns, bool); a[[pos[s][int(x)] for x in m]] = True
            if len(O):
                inter = O.astype(np.int64) @ a.astype(np.int64); union = O.sum(1) + a.sum() - inter   # integer counts (a bool product is a logical OR)
                js[i] = float((inter / union).max())
            sh[i] = a.sum() / ns
        assert (js >= sh - 1e-12).all() and (js < 1).all()   # the whole storm is an original-kind aggregate; identical sets were dropped
        out[k] = (js, sh, np.asarray(sto, dtype=np.int64), np.array([len(m) for m in mem]))
    return out


def membership_readings(ov):
    js = np.concatenate([ov[k][0] for k in NEWK]); sh = np.concatenate([ov[k][1] for k in NEWK])
    st = np.concatenate([ov[k][2] for k in NEWK]); n = np.concatenate([ov[k][3] for k in NEWK]); c = Q2.cls_of(n)
    res = {"by_class": []}
    for j in range(Q2.NC):
        m = c == j
        res["by_class"].append(dict(n=int(m.sum()), median_Jstar=float(np.median(js[m])) if m.any() else None,
                                    share_J_ge_0p9=float(np.mean(js[m] >= 0.9)) if m.any() else None,
                                    share_J_ge_0p5=float(np.mean(js[m] >= JCUT)) if m.any() else None))
    m = c == Q2.NC - 1; u, cnt = np.unique(st[m], return_counts=True)
    res["ge50"] = dict(storms=int(len(u)), top10_share=float(np.sort(cnt)[::-1][:10].sum() / max(m.sum(), 1)),
                       share_half_of_storm=float(np.mean(sh[m] >= 0.5)) if m.any() else None,
                       per_kind={k: int((Q2.cls_of(ov[k][3]) == Q2.NC - 1).sum()) for k in NEWK})
    return res


def boot_cov(hit, st, rng):
    u, inv = np.unique(st, return_inverse=True); S = np.bincount(inv, hit); C = np.bincount(inv).astype(float)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    bt = (W @ S) / (W @ C)
    return float(S.sum() / C.sum()), [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))], int(len(u))


def main():
    t0 = time.time(); out = {"design": "notes/SCC_20261220_ZH.md PH45 (written 2026-12-21 19:25 before running; post hoc, descriptive)",
                             "J_cut": JCUT, "min_subset": MIN_SUB, "old_kinds": list(OLDK)}
    H43j = None if SMOKE else json.loads((E.RES / "rt_ph43.json").read_text())
    for sp in (("J4",) if SMOKE else ("J4", "J11")):
        G_old, G_new, loc = memberships(sp, SMOKE)
        Zx = np.load(E.PARTS / f"PHX_{sp}.npz"); Zn = np.load(E.PARTS / f"PHN_{sp}.npz")
        ca, cb = check_against(G_new, Zn, NEWK, SMOKE), check_against(G_old, Zx, OLDK, SMOKE)
        assert all(ca.values()), ca
        assert all(cb.values()), cb
        ov = overlap(G_old, G_new, loc)
        if SMOKE:
            print(f"smoke {sp}: check a {ca} | check b all {all(cb.values())} | new aggregates {({k: len(ov[k][0]) for k in NEWK})} | "
                  f"J* finite {all(np.isfinite(ov[k][0]).all() for k in NEWK)} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        res = dict(checks=dict(a=ca, b=cb), membership=membership_readings(ov))
        SEEDS = H43.SEEDS
        Pt_old, Ptr = E.P(Zx, "test", SEEDS), E.P(Zx, "train", SEEDS); Pt_all = E.P(Zn, "test", SEEDS)
        Pt_new = E.P(Zn, "test", SEEDS); Pt_new.k = {k: v for k, v in Pt_all.k.items() if k in NEWK}
        for k in NEWK:
            assert np.array_equal(Pt_new.k[k]["n"], ov[k][3]) and np.array_equal(Pt_new.k[k]["storm"], ov[k][2]), k
        kinds_old = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
        H43.METH = ("CONF1", "C3", "SZC")
        acc = H43.accumulate(Pt_new, Ptr, kinds_old)
        hit = {m: np.concatenate([acc[m][k][0] for k in NEWK]) for m in H43.METH}
        n = np.concatenate([ov[k][3] for k in NEWK]); st = np.concatenate([ov[k][2] for k in NEWK])
        js = np.concatenate([ov[k][0] for k in NEWK]); big = Q2.cls_of(n) == Q2.NC - 1
        for m, h in (("CONF1", "H1"), ("C3", "H2"), ("SZC", "H4")):
            assert abs(hit[m][big].mean() - H43j[sp]["H"][h]["cov"]) < 1e-12, (sp, m)
        res["checks"]["c"] = True
        rng = np.random.default_rng(45); cov = {}
        for lab, sel in (("low", big & (js < JCUT)), ("high", big & (js >= JCUT))):
            cov[lab] = {"n": int(sel.sum())}
            for m in H43.METH:
                if sel.any():
                    p, ci, ns = boot_cov(hit[m][sel], st[sel], rng); cov[lab][m] = dict(cov=p, ci95=ci); cov[lab]["storms"] = ns
        res["coverage_ge50"] = cov
        out[sp] = res
        print(f"{sp} done {time.time() - t0:.0f}s", flush=True)
    if SMOKE:
        return
    low = {sp: out[sp]["coverage_ge50"]["low"] for sp in ("J4", "J11")}
    if any(low[sp]["n"] < MIN_SUB for sp in low):
        reading = "too few low-overlap aggregates to check"
    elif all(low[sp]["CONF1"]["cov"] <= H43.H1_MAX and H43.H2_WIN[0] <= low[sp]["C3"]["cov"] <= H43.H2_WIN[1] for sp in low):
        reading = "registered pattern holds on low-overlap aggregates"
    else:
        reading = "registered pattern does not hold on low-overlap aggregates"
    out["reading"] = reading
    p = E.RES / "rt_ph45.json"; p.write_text(json.dumps(out, default=H43.M1.jsonable)); print("->", p.name, "|", reading, flush=True)


if __name__ == "__main__":
    if not _ARGS or _ARGS[0] not in ("smoke", "run"):
        raise SystemExit(__doc__)
    main()
