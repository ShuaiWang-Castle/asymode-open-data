"""PH46 parts (a) and (b) (notes/SCC_20261220_ZH.md, written 2026-12-21 19:50 before running; post hoc, descriptive, changes
no verdict).
(a) New kinds, aggregates of >= 50 counties (hindcast origin, PH43 calibration, ten seeds): paired coverage difference
    C3 - CONF1 per aggregate, pooled over the three new kinds, per kind and on the low-overlap subset J* < 0.5 of PH45;
    storm-paired bootstrap (multinomial over storms, B = 2000, rng 46, the same draws for both methods). Per kind also the number
    of >= 50 aggregates, their storms and the share with J* >= 0.5 (memberships only).
    Checks (stop on failure): PH45's checks (a) and (b); full-sample >= 50 coverage equals rt_ph43.json H1 / H2 / H4 (1e-12).
(b) PH42 family F3 (hindcast, two periods, C3 vs SZA / SZC / MVP, coverage of the >= 50 class): recomputed with rt_ph42's code
    and checked equal to rt_ph42.json (point and both intervals); then the number of storms whose summed >= 50 coverage
    difference is non-zero, by sign, the tail level 0.10 / (2K) and, when every non-zero difference has one sign, the
    multiplier atom at zero, 2^-k.
  python rt_ph46.py smoke   J4, 60 storms, seed 0: checks and shapes only (no readings)
  python rt_ph46.py run     -> results/v1/info_ceiling/rt_ph46.json
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
SMOKE = bool(_ARGS) and _ARGS[0] == "smoke"
sys.argv = sys.argv[:1] + (["smoke"] if SMOKE else [])
import rt_ph45 as O  # noqa: E402  (imports scc_ext_ph43 and rt_ph43 with the same smoke switch)

sys.argv = sys.argv[:1]
import rt_ph42 as F  # noqa: E402

H43, E, Q2, NEWK = O.H43, O.E, O.Q2, O.NEWK
B, JCUT = 2000, O.JCUT


def paired_boot(d, st, rng):
    u, inv = np.unique(st, return_inverse=True); S = np.bincount(inv, d); C = np.bincount(inv).astype(float)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    bt = (W @ S) / (W @ C)
    return dict(diff=float(S.sum() / C.sum()), ci95=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
                n=int(len(d)), storms=int(len(u)))


def part_a(out, t0):
    H43j = None if SMOKE else json.loads((E.RES / "rt_ph43.json").read_text())
    for sp in (("J4",) if SMOKE else ("J4", "J11")):
        G_old, G_new, loc = O.memberships(sp, SMOKE)
        Zx = np.load(E.PARTS / f"PHX_{sp}.npz"); Zn = np.load(E.PARTS / f"PHN_{sp}.npz")
        ca, cb = O.check_against(G_new, Zn, NEWK, SMOKE), O.check_against(G_old, Zx, O.OLDK, SMOKE)
        assert all(ca.values()), ca
        assert all(cb.values()), cb
        ov = O.overlap(G_old, G_new, loc)
        SEEDS = H43.SEEDS
        Ptr = E.P(Zx, "train", SEEDS); Pt_all = E.P(Zn, "test", SEEDS)
        Pt_new = E.P(Zn, "test", SEEDS); Pt_new.k = {k: v for k, v in Pt_all.k.items() if k in NEWK}
        kinds_old = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"]))
        H43.METH = ("CONF1", "C3", "SZC")
        acc = H43.accumulate(Pt_new, Ptr, kinds_old)
        if SMOKE:
            fin = all(np.isfinite(acc[m][k][0]).all() for m in H43.METH for k in NEWK)
            print(f"smoke (a) {sp}: checks a/b passed | methods {sorted(acc)} | finite {fin} | "
                  f"new aggregates in the smoke storms {({k: len(ov[k][0]) for k in NEWK})} | {time.time() - t0:.0f}s (no readings)", flush=True)
            continue
        for k in NEWK:
            assert np.array_equal(Pt_new.k[k]["n"], ov[k][3]) and np.array_equal(Pt_new.k[k]["storm"], ov[k][2]), k
        hit = {m: np.concatenate([acc[m][k][0] for k in NEWK]) for m in H43.METH}
        n = np.concatenate([ov[k][3] for k in NEWK]); st = np.concatenate([ov[k][2] for k in NEWK])
        js = np.concatenate([ov[k][0] for k in NEWK]); kk = np.concatenate([np.full(len(ov[k][3]), k) for k in NEWK])
        big = Q2.cls_of(n) == Q2.NC - 1
        for m, h in (("CONF1", "H1"), ("C3", "H2"), ("SZC", "H4")):
            assert abs(hit[m][big].mean() - H43j[sp]["H"][h]["cov"]) < 1e-12, (sp, m)
        d = hit["C3"] - hit["CONF1"]; rng = np.random.default_rng(46)
        res = dict(checks=dict(a=ca, b=cb, c=True), paired_C3_minus_CONF1={}, per_kind_ge50={})
        res["paired_C3_minus_CONF1"]["pooled"] = paired_boot(d[big], st[big], rng)
        for k in NEWK:
            sel = big & (kk == k)
            if sel.any():
                res["paired_C3_minus_CONF1"][k] = paired_boot(d[sel], st[sel], rng)
            res["per_kind_ge50"][k] = dict(n=int(sel.sum()), storms=int(len(np.unique(st[sel]))),
                                           share_J_ge_0p5=float(np.mean(js[sel] >= JCUT)) if sel.any() else None)
        sel = big & (js < JCUT)
        res["paired_C3_minus_CONF1"]["low_overlap"] = paired_boot(d[sel], st[sel], rng)
        out["a"][sp] = res
        print(f"(a) {sp} done {time.time() - t0:.0f}s", flush=True)


def storm_sums(Pt, a, CL, j):
    S = np.zeros(len(CL.U)); Cn = np.zeros(len(CL.U))
    for k in [k for k in Pt.k if len(Pt.k[k]["y"])]:
        m = Q2.cls_of(Pt.k[k]["n"]) == j
        if m.any():
            S += np.bincount(CL.ix[k][m], a[k][0][m], minlength=len(CL.U)); Cn += np.bincount(CL.ix[k][m], minlength=len(CL.U))
    return S, Cn


def part_b(out, t0):
    ref = json.loads((E.RES / "rt_ph42.json").read_text())["F3"]; K = F.FAM["F3"]["K"]; tail = 0.10 / (2 * K)
    for origin, fn, sp in F.CELLS[:2]:
        assert origin == "hindcast"
        Z = np.load(E.PARTS / f"{fn}_{sp}.npz"); Pt = E.P(Z, "test", (0,))
        A = np.load(E.PARTS / f"PH41_acc_{origin}_{sp}.npz"); acc = {}
        for key in A.files:
            m, k, j = key.split("|"); acc.setdefault(m, {}).setdefault(k, [None, None])[int(j)] = A[key]
        ids = {k: d["storm"] for k, d in Pt.k.items()}
        CL = F.P3.Clusters(ids, 1); CLw = F.Wild(CL, 1)
        ms = ("C3", "SZA", "SZC", "MVP")
        cp = {m: F.classes(Pt, acc[m], CL) for m in ms}; cw = {m: F.classes(Pt, acc[m], CLw) for m in ms}
        S3, Cn = storm_sums(Pt, acc["C3"], CL, Q2.NC - 1)
        for m in ms[1:]:
            r = F.compare(cp, cw, "ge50", "C3", m, "F3"); s = ref[f"{origin}|{sp}|{m}"]
            same = (abs(r["diff"] - s["diff"]) < 1e-12 and np.allclose(r["percentile"]["ci"], s["percentile"]["ci"], rtol=0, atol=1e-12)
                    and np.allclose(r["wild"]["ci"], s["wild"]["ci"], rtol=0, atol=1e-12))
            if SMOKE:       # rt_ph3 may run with its smoke draw count here, so the comparison with rt_ph42.json is made in the run
                assert np.isfinite(r["diff"]) and len(r["wild"]["ci"]) == 2
                continue
            assert same, (sp, m, r, s)
            Sm, Cm = storm_sums(Pt, acc[m], CL, Q2.NC - 1); assert np.array_equal(Cm, Cn)
            D = S3 - Sm; kpos, kneg = int((D > 1e-12).sum()), int((D < -1e-12).sum())
            out["b"][f"{sp}|{m}"] = dict(storms_in_class=int((Cn > 0).sum()), aggregates=int(Cn.sum()), k_nonzero=kpos + kneg,
                                         k_C3_higher=kpos, k_C3_lower=kneg, tail_level=tail,
                                         atom_at_zero=(2.0 ** -(kpos + kneg)) if min(kpos, kneg) == 0 else None,
                                         diff=r["diff"], percentile_ci=r["percentile"]["ci"], wild_ci=r["wild"]["ci"])
        print(f"(b) {sp}: " + (f"draws {F.P3.B}, shapes only (no readings)" if SMOKE else "reproduces rt_ph42.json F3") + f" | {time.time() - t0:.0f}s", flush=True)


def main():
    t0 = time.time()
    out = {"design": "notes/SCC_20261220_ZH.md PH46 (a)(b) (written 2026-12-21 19:50 before running; post hoc, descriptive)",
           "B": B, "J_cut": JCUT, "a": {}, "b": {}}
    part_b(out, t0)
    part_a(out, t0)
    if SMOKE:
        return
    lo = {sp: out["a"][sp]["paired_C3_minus_CONF1"]["pooled"]["ci95"][0] for sp in ("J4", "J11")}
    if all(v > 0 for v in lo.values()):
        reading = "C3 above the pooled factor on large new-kind aggregates, storm-bootstrap 95% intervals above zero in both periods"
    elif any(v > 0 for v in lo.values()):
        reading = "interval above zero in " + " and ".join(sp for sp, v in lo.items() if v > 0) + " only"
    else:
        reading = "paired difference with intervals not shown in either period"
    out["reading_a"] = reading
    p = E.RES / "rt_ph46.json"; p.write_text(json.dumps(out, default=H43.M1.jsonable)); print("->", p.name, "|", reading, flush=True)


if __name__ == "__main__":
    if not _ARGS or _ARGS[0] not in ("smoke", "run"):
        raise SystemExit(__doc__)
    main()
