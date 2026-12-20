"""J30 registered readings (notes/SCC_20261220_ZH.md) from rt_c3.py's stored quantiles; prospective calibration on training-period
2-degree regions unless stated; ten scenario seeds; event-chain-clustered bootstrap (B = 2000).
  RT1 IND coverage <= 0.87 on 2-degree regions, snapshot storms and states (both periods)
  RT2 transfer error TE = mean over kinds other than 2-degree regions of |coverage - 0.90|: TE(C3) < TE(CONF1), interval above 0
  RT3 compact minus scattered coverage (k = 10 and 20 pooled): CONF1 below 0 (interval below 0); |gap| CONF1 - |gap| C3 above 0
  RT4 C3 coverage on utility territories in [0.87, 0.93]
  RT5 Winkler gain of C3 over CONF1 on snapshot storms and on states: interval above 0
Descriptive: all methods at four alphas, chain intervals, storm-weighted coverage, storm-size classes, C3 against KIND, factors,
the storm-weighted (Dunn) rule and within-period cross-fitting.
  python rt_eval.py   -> results/v1/info_ceiling/rt_c3.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import scc_ext_eval as E  # noqa: E402

E.SPEC["SECR"] = ("SEC", None)
E.SPEC["SEC"] = ("SEC", "stretch")
OUT = E.RES / "rt_c3.json"
SEEDS = tuple(range(10))
B = 2000
ALS = (0.05, 0.10, 0.15, 0.20)
BASE = ("IND", "CONF1", "CONF", "CQR", "COCQR", "DEC", "C3R", "C3P", "C3", "SECR", "SEC")
NEW = ("KIND", "MDE")
CAL = ("CONF1", "CONF", "CQR", "COCQR", "DEC", "C3P", "C3", "SEC", "KIND", "MDE")
SIZE_EDGES = (10, 30)


def chain_halves(Z, Pt, sd):
    """Within-period cross-fitting (registered as a reported variant): halves of the test event chains, mapped onto Pt.U."""
    st = np.concatenate([Z[f"test|{k}|storm"] for k in Pt.k]); ch = np.concatenate([Z[f"test|{k}|chain"] for k in Pt.k])
    uc = np.unique(ch); half_c = np.zeros(len(uc), int); half_c[np.random.default_rng([E.SEED, 30, sd]).permutation(len(uc))[: len(uc) // 2]] = 1
    out = np.zeros(len(Pt.U), int); out[np.searchsorted(Pt.U, st)] = half_c[np.searchsorted(uc, ch)]; return out


def intervals(Pt, Ptr, m, sd, al, rule="pooled", hmap=None):
    if m in BASE:
        if rule == "crossfit":
            return E.crossfit(Pt, m, sd, al, hmap)
        if rule == "pooled":
            return E.prospective(Pt, Ptr, m, sd, al)[0]
        c2 = Ptr.k["cell2"]; f = E.factors(E.score(c2, m, sd, al), c2["n"], c2["storm"], m, al, rule)
        return {kind: E.interval(d, m, sd, al, E.apply_f(d, f)) for kind, d in Pt.k.items()}
    if m == "KIND":
        out = {}
        for kind, d in Pt.k.items():
            if kind not in Ptr.k:
                continue
            dt = Ptr.k[kind]; f = E.factors(E.score(dt, "CONF1", sd, al), dt["n"], dt["storm"], "CONF1", al); out[kind] = E.interval(d, "CONF1", sd, al, E.apply_f(d, f))
        return out
    if m == "MDE":
        c2 = Ptr.k["cell2"]; de2 = c2["DE"][sd]; edges = np.quantile(de2, [0.2, 0.4, 0.6, 0.8]); s2 = E.score(c2, "CONF1", sd, al)
        b2 = np.searchsorted(edges, de2, side="right"); pooled = E.scc.conformal_q(s2, al)
        fb = np.array([E.scc.conformal_q(s2[b2 == j], al) if (b2 == j).sum() >= E.NCAL else pooled for j in range(5)])
        return {kind: E.interval(d, "CONF1", sd, al, fb[np.searchsorted(edges, d["DE"][sd], side="right")]) for kind, d in Pt.k.items()}
    raise KeyError(m)


def per_aggregate(Pt, Ptr, methods, al, rule="pooled", Z=None):
    acc = {m: {k: [np.zeros(len(d["y"])), np.zeros(len(d["y"]))] for k, d in Pt.k.items()} for m in methods}
    for sd in SEEDS:
        hmap = chain_halves(Z, Pt, sd) if rule == "crossfit" else None
        for m in methods:
            for kind, (l_, h_) in intervals(Pt, Ptr, m, sd, al, rule, hmap).items():
                y = Pt.k[kind]["y"]; acc[m][kind][0] += ((l_ <= y) & (y <= h_)) / len(SEEDS); acc[m][kind][1] += E.winkler(l_, h_, y, al) / len(SEEDS)
    return acc


class Chains:
    def __init__(self, Z, Pt):
        self.ch = {kind: Z[f"test|{kind}|chain"] for kind in Pt.k}; self.U = np.unique(np.concatenate(list(self.ch.values())))
        self.ix = {kind: np.searchsorted(self.U, c) for kind, c in self.ch.items()}
        rng = np.random.default_rng([E.SEED, 30, len(self.U)]); self.W = np.stack([np.bincount(rng.integers(0, len(self.U), len(self.U)), minlength=len(self.U)) for _ in range(B)]).astype(float)

    def sums(self, kind, v):
        s = np.zeros(len(self.U)); c = np.zeros(len(self.U)); np.add.at(s, self.ix[kind], v); np.add.at(c, self.ix[kind], 1.0); return s, c

    def cov_boot(self, kind, v):
        s, c = self.sums(kind, v); return (self.W @ s) / np.where(self.W @ c > 0, self.W @ c, np.nan), s.sum() / c.sum()


def readings(Z, Pt, Ptr, acc, CH):
    kinds = [k for k in Pt.k if k != "cell2" and len(Pt.k[k]["y"]) > 0]; out = {}
    # RT1
    out["RT1"] = {k: float(acc["IND"][k][0].mean()) for k in ("cell2", "storm", "state") if k in Pt.k}
    out["RT1_pass"] = bool(all(v <= 0.87 for v in out["RT1"].values()) and len(out["RT1"]) == 3)
    # RT2
    def te(m):
        bs, pts = [], []
        for k in kinds:
            b, p = CH.cov_boot(k, acc[m][k][0]); bs.append(np.abs(b - 0.90)); pts.append(abs(p - 0.90))
        return np.nanmean(np.stack(bs), axis=0), float(np.mean(pts))
    tC, pC = te("C3"); tF, pF = te("CONF1"); d = tF - tC
    out["RT2"] = dict(TE_C3=pC, TE_CONF1=pF, diff=[pF - pC, float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))], kinds=kinds,
                      TE_other={m: te(m)[1] for m in ("IND", "CONF", "CQR", "COCQR", "DEC", "C3P", "SEC", "KIND", "MDE")})
    out["RT2_pass"] = bool(pC < pF and out["RT2"]["diff"][1] > 0)
    # RT3
    def gap(m):
        num = {}
        for grp in ("compact", "scattered"):
            s, c = np.zeros(len(CH.U)), np.zeros(len(CH.U))
            for K in (10, 20):
                k = f"{grp}{K}"
                if k in Pt.k and len(Pt.k[k]["y"]):
                    s_, c_ = CH.sums(k, acc[m][k][0]); s += s_; c += c_
            num[grp] = (s, c)
        (sc, cc), (ss_, cs) = num["compact"], num["scattered"]
        if cc.sum() == 0 or cs.sum() == 0:
            return None, None
        b = (CH.W @ sc) / np.where(CH.W @ cc > 0, CH.W @ cc, np.nan) - (CH.W @ ss_) / np.where(CH.W @ cs > 0, CH.W @ cs, np.nan)
        return b, float(sc.sum() / cc.sum() - ss_.sum() / cs.sum())
    gF, pgF = gap("CONF1"); gC, pgC = gap("C3")
    if gF is not None:
        dd = np.abs(gF) - np.abs(gC)
        out["RT3"] = dict(gap_CONF1=[pgF, float(np.nanquantile(gF, .025)), float(np.nanquantile(gF, .975))],
                          gap_C3=[pgC, float(np.nanquantile(gC, .025)), float(np.nanquantile(gC, .975))],
                          absdiff=[abs(pgF) - abs(pgC), float(np.nanquantile(dd, .025)), float(np.nanquantile(dd, .975))],
                          gap_other={m: gap(m)[1] for m in ("IND", "CONF", "DEC", "C3P", "SEC", "KIND", "MDE")})
        out["RT3_pass"] = bool(out["RT3"]["gap_CONF1"][2] < 0 and out["RT3"]["absdiff"][1] > 0)
    else:
        out["RT3"], out["RT3_pass"] = None, False
    # RT4
    out["RT4"] = float(acc["C3"]["utility"][0].mean()) if "utility" in Pt.k and len(Pt.k["utility"]["y"]) else None
    out["RT4_pass"] = bool(out["RT4"] is not None and 0.87 <= out["RT4"] <= 0.93)
    # RT5
    out["RT5"] = {}
    for k in ("storm", "state"):
        sC, _ = CH.sums(k, acc["C3"][k][1]); sF, _ = CH.sums(k, acc["CONF1"][k][1]); bd = 1 - (CH.W @ sC) / (CH.W @ sF)
        out["RT5"][k] = [float(1 - sC.sum() / sF.sum()), float(np.quantile(bd, .025)), float(np.quantile(bd, .975))]
    out["RT5_pass"] = bool(all(v[1] > 0 for v in out["RT5"].values()))
    return out


def describe(Z, Pt, Ptr, accs, CH):
    out = {"by_alpha": {}, "ci10": {}, "kind_gain": {}, "storm_size": {}, "factors": {}}
    for al, acc in accs.items():
        out["by_alpha"][str(al)] = {m: {k: dict(cov=float(acc[m][k][0].mean()), wk=float(acc[m][k][1].mean()), n=int(len(acc[m][k][0])),
                                               cov_storm_w=float((acc[m][k][0] * Pt.k[k]["wst"]).sum() / len(Pt.k[k]["us"])))
                                        for k in acc[m] if len(acc[m][k][0])} for m in acc}
    acc = accs[0.10]
    for m in acc:
        out["ci10"][m] = {}
        for k in acc[m]:
            if len(acc[m][k][0]):
                b, p = CH.cov_boot(k, acc[m][k][0]); out["ci10"][m][k] = [float(p), float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975))]
    for k in Pt.k:
        if not len(acc["C3"][k][1]):
            continue
        sC, _ = CH.sums(k, acc["C3"][k][1]); out["kind_gain"][k] = {}
        for ref in ("KIND", "CONF1", "CONF", "DEC", "COCQR", "C3P", "SEC", "MDE"):
            if k in acc[ref] and len(acc[ref][k][1]):
                sR, _ = CH.sums(k, acc[ref][k][1]); bd = 1 - (CH.W @ sC) / (CH.W @ sR)
                out["kind_gain"][k][ref] = [float(1 - sC.sum() / sR.sum()), float(np.quantile(bd, .025)), float(np.quantile(bd, .975))]
    d = Pt.k["storm"]; cls = np.searchsorted(SIZE_EDGES, d["n"], side="right")
    for m in ("IND", "CONF1", "CONF", "DEC", "C3", "SEC", "KIND", "C3P"):
        cv = acc[m]["storm"][0]; out["storm_size"][m] = [[int((cls == j).sum()), float(cv[cls == j].mean()) if (cls == j).any() else None] for j in range(3)]
    for m in ("C3", "DEC", "CONF1", "C3P", "SEC"):
        out["factors"][m] = {str(al): [float(E.prospective(Pt, Ptr, m, sd, al)[1]) for sd in SEEDS] for al in ALS}
    return out


def summary(accs, Pt):
    """Counts over kinds x alphas: under / over (> 2 points), best Winkler among the calibrated methods, mean rank, mean relative Winkler."""
    S = {m: dict(best=0, under=0, over=0, rank=[], rel=[]) for m in CAL}
    for al, acc in accs.items():
        for k in Pt.k:
            if not len(Pt.k[k]["y"]):
                continue
            wk = {m: acc[m][k][1].mean() for m in CAL if k in acc[m]}; cov = {m: acc[m][k][0].mean() for m in CAL if k in acc[m]}
            order = sorted(wk, key=wk.get)
            elig = [m for m in order if cov[m] >= 1 - al - 0.02]
            if elig:
                S[elig[0]]["best"] += 1
            for r_, m in enumerate(order):
                S[m]["rank"].append(r_ + 1); S[m]["rel"].append(100 * (wk[m] / wk["C3"] - 1))
                S[m]["under"] += int(cov[m] < 1 - al - 0.02); S[m]["over"] += int(cov[m] > 1 - al + 0.02)
    return {m: dict(best=v["best"], under=v["under"], over=v["over"], rank=float(np.mean(v["rank"])), rel=float(np.mean(v["rel"])), cells=len(v["rank"])) for m, v in S.items()}


def main():
    out = {"design": "notes/SCC_20261220_ZH.md, J30 (registered before running; amendment 1 before any test reading)"}
    for sp in ("J4", "J11"):
        Z = np.load(E.PARTS / f"RTX_{sp}.npz"); Pt, Ptr = E.P(Z, "test", SEEDS), E.P(Z, "train", SEEDS); CH = Chains(Z, Pt)
        accs = {al: per_aggregate(Pt, Ptr, BASE + NEW, al) for al in ALS}
        r = readings(Z, Pt, Ptr, accs[0.10], CH)
        r["describe"] = describe(Z, Pt, Ptr, accs, CH); r["summary"] = summary(accs, Pt)
        r["storm_weighted_rule"] = {m: {k: float(v[0].mean()) for k, v in per_aggregate(Pt, Ptr, (m,), 0.10, "storm_weighted")[m].items() if len(v[0])}
                                    for m in ("C3", "DEC", "CONF1")}
        cf = per_aggregate(Pt, Ptr, ("IND", "CONF1", "CONF", "DEC", "C3P", "C3", "SEC"), 0.10, "crossfit", Z)
        r["crossfit"] = {m: {k: dict(cov=float(v[0].mean()), wk=float(v[1].mean())) for k, v in cf[m].items() if len(v[0])} for m in cf}
        ks = [k for k in Pt.k if k != "cell2" and len(Pt.k[k]["y"])]
        r["crossfit_TE"] = {m: float(np.mean([abs(cf[m][k][0].mean() - 0.90) for k in ks])) for m in cf}
        r["groups_test"] = {k: int(len(d["y"])) for k, d in Pt.k.items()}; r["chains_test"] = int(len(CH.U))
        out[sp] = r
        print(sp, {k: r[k] for k in ("RT1_pass", "RT2_pass", "RT3_pass", "RT4_pass", "RT5_pass")}, flush=True)
    OUT.write_text(json.dumps(out, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o))))
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
