"""Post hoc PH13-PH17 (notes/SCC_20261220_ZH.md, registered with J30 before running; no verdict changes) on scc_ext.py's stored
arrays, hindcast (peak) origin, prospective calibration (training-period aggregates), ten scenario seeds.
  PH13 storm-clustered bootstrap 95% intervals of coverage (alpha 0.10, ten kinds, all methods) and storm-weighted coverage
  PH14 per-kind calibration: KIND (IND totals) and KINDC3 (C3R totals), each kind calibrated on the training aggregates of that
       kind; storm-paired Winkler gains of C3 (one 2-degree factor) against them
  PH15 MDE: IND totals, Mondrian by quintiles of the training 2-degree regions' design effect
  PH16 whole-storm coverage by storm size (< 10, 10-29, >= 30 counties)
  PH17 storm-bootstrap intervals of the Spearman correlation between kind coverage and kind mean design effect
  python scc_ext_ph13.py   -> results/v1/info_ceiling/scc_ext_ph13.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import scc_ext_eval as E  # noqa: E402

OUT = E.RES / "scc_ext_ph13.json"
SEEDS = tuple(range(10))
B = 2000
BASE = ("IND", "CONF1", "CONF", "CQR", "COCQR", "DEC", "C3R", "C3P", "C3")
NEW = ("KIND", "KINDC3", "MDE")
SLOPE_M = ("IND", "C3R", "CONF1", "CONF", "COCQR", "DEC", "C3P", "C3")
SIZE_EDGES = (10, 30)


def intervals(Pt, Ptr, m, sd, al):
    """Test-period intervals per kind under prospective calibration."""
    if m in BASE:
        return E.prospective(Pt, Ptr, m, sd, al)[0]
    if m in ("KIND", "KINDC3"):
        mm = "CONF1" if m == "KIND" else "C3"; out = {}
        for kind, d in Pt.k.items():
            dt = Ptr.k[kind]; f = E.factors(E.score(dt, mm, sd, al), dt["n"], dt["storm"], mm, al)
            out[kind] = E.interval(d, mm, sd, al, E.apply_f(d, f))
        return out
    if m == "MDE":
        c2 = Ptr.k["cell2"]; de2 = c2["DE"][sd]; edges = np.quantile(de2, [0.2, 0.4, 0.6, 0.8]); s2 = E.score(c2, "CONF1", sd, al)
        b2 = np.searchsorted(edges, de2, side="right"); pooled = E.scc.conformal_q(s2, al)
        fb = np.array([E.scc.conformal_q(s2[b2 == j], al) if (b2 == j).sum() >= E.NCAL else pooled for j in range(5)])
        out = {}
        for kind, d in Pt.k.items():
            f = fb[np.searchsorted(edges, d["DE"][sd], side="right")]; out[kind] = E.interval(d, "CONF1", sd, al, f)
        return out
    raise KeyError(m)


def per_aggregate(Pt, Ptr, methods, al):
    """Seed-averaged coverage indicator and Winkler score per aggregate: {m: {kind: (cov [n], wk [n])}}."""
    acc = {m: {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()} for m in methods}
    for sd in SEEDS:
        for m in methods:
            ints = intervals(Pt, Ptr, m, sd, al)
            for kind, (l_, h_) in ints.items():
                y = Pt.k[kind]["y"]; acc[m][kind][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); acc[m][kind][1] += E.winkler(l_, h_, y, al) / len(SEEDS)
    return acc


def storm_sums(Pt, kind, v):
    d = Pt.k[kind]; s = np.zeros(len(Pt.U)); c = np.zeros(len(Pt.U)); np.add.at(s, d["si"], v); np.add.at(c, d["si"], 1.0); return s, c


def boot_weights(nU, seed):
    rng = np.random.default_rng(seed); return np.stack([np.bincount(rng.integers(0, nU, nU), minlength=nU) for _ in range(B)]).astype(float)


def run_split(sp):
    Z = np.load(E.PARTS / f"PHX_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS); out = {}
    W = boot_weights(len(Pt.U), [E.SEED, 13, len(sp)])
    res = {}
    for al in (0.10, 0.20):
        acc = per_aggregate(Pt, Ptr, BASE + NEW, al); res[al] = acc
    acc = res[0.10]
    # PH13
    ph13 = {}
    for m in BASE + NEW:
        ph13[m] = {}
        for kind, (cv, wk) in acc[m].items():
            s, c = storm_sums(Pt, kind, cv); bc = (W @ s) / np.maximum(W @ c, 1)
            d = Pt.k[kind]; sw = float((cv * d["wst"]).sum() / len(d["us"]))
            ph13[m][kind] = dict(cov=float(cv.mean()), ci=[float(np.quantile(bc, .025)), float(np.quantile(bc, .975))], cov_storm_w=sw,
                                 wk=float(wk.mean()), n=int(len(cv)), storms=int(len(d["us"])))
    out["PH13_coverage_ci"] = ph13
    # PH14 paired gains of C3 against KIND and KINDC3 (ratio of storm Winkler sums), and against CONF1 for reference
    ph14 = {}
    for kind in Pt.k:
        sC, _ = storm_sums(Pt, kind, acc["C3"][kind][1]); ph14[kind] = {}
        for ref in ("KIND", "KINDC3", "CONF1", "MDE", "DEC"):
            sR, _ = storm_sums(Pt, kind, acc[ref][kind][1]); pt = 1 - sC.sum() / sR.sum(); bd = 1 - (W @ sC) / (W @ sR)
            ph14[kind][f"C3_vs_{ref}"] = [float(pt), float(np.quantile(bd, .025)), float(np.quantile(bd, .975))]
    out["PH14_gains"] = ph14
    # PH16 storm coverage by storm size
    d = Pt.k["storm"]; cls = np.searchsorted(SIZE_EDGES, d["n"], side="right"); ph16 = {}
    for m in ("IND", "CONF1", "CONF", "DEC", "C3", "KIND"):
        cv = acc[m]["storm"][0]; ph16[m] = [[int((cls == j).sum()), float(cv[cls == j].mean()) if (cls == j).any() else None] for j in range(3)]
    out["PH16_storm_size"] = ph16
    # inputs for PH17 (coverage per storm per kind, DE per storm per kind), both alphas
    de = {kind: np.mean([dd["DE"][sd] for sd in SEEDS], axis=0) for kind, dd in Pt.k.items()}
    out["_ph17"] = {al: {m: {kind: storm_sums(Pt, kind, res[al][m][kind][0]) for kind in Pt.k} for m in SLOPE_M} for al in (0.10, 0.20)}
    out["_de"] = {kind: storm_sums(Pt, kind, de[kind]) for kind in Pt.k}
    out["_W"] = W
    return out


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])


def main():
    R = {sp: run_split(sp) for sp in ("J4", "J11")}; print("splits done", flush=True)
    kinds = sorted(R["J4"]["_de"].keys())
    ph17 = {}
    for al in (0.10, 0.20):
        for m in SLOPE_M:
            def stat(wJ4, wJ11):
                cov, des = [], []
                for sp, w in (("J4", wJ4), ("J11", wJ11)):
                    for kind in kinds:
                        s, c = R[sp]["_ph17"][al][m][kind]; sd_, cd_ = R[sp]["_de"][kind]
                        cov.append((w @ s) / max(w @ c, 1)); des.append((w @ sd_) / max(w @ cd_, 1))
                return spearman(np.array(cov), np.array(des))
            one4, one11 = np.ones(R["J4"]["_W"].shape[1]), np.ones(R["J11"]["_W"].shape[1])
            pt = stat(one4, one11); bs = np.array([stat(R["J4"]["_W"][b], R["J11"]["_W"][b]) for b in range(B)])
            ph17[f"{m}|{al}"] = [pt, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
            print("PH17", m, al, [round(x, 2) for x in ph17[f"{m}|{al}"]], flush=True)
    out = {"design": "notes/SCC_20261220_ZH.md, PH13-PH17 (post hoc, registered with J30 before running; verdicts unchanged)",
           "PH17_spearman_ci": ph17}
    for sp in R:
        out[sp] = {k: v for k, v in R[sp].items() if not k.startswith("_")}
    OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
