"""Decision layer TR (notes/DECISION_LAYER_SCOPE_20261210_ZH.md, registered 2026-12-11): targeted congestion relief
at origin +48 h, public panel D. RKF seeds 1 and 2, held-out folds, 96 h. A relieved county-event has its regional
burden halved (its regional slowdown term halved); the others are unchanged. Within each storm family a budget of the
county-events out at the origin (>= 1%) is chosen by MODEL (largest predicted saving of customer-outage-hours), SIZE
(most customers out at the origin) or BURDEN (largest 50-150 km burden); RANDOM is the analytic expectation.

usage: python decision.py tr
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from post_onset import SHIFT, boot_setup, panel, ratio_ci
from probe import BOOT_SEED, RES, ROOT, folds, load_static

HZ = 96
BUDGETS = (.05, .10, .20, .50)
RULES = ("MODEL", "SIZE", "BURDEN")


def rollouts(Fb, label, n):
    """Held-out P with the observed burden and with every unit's burden halved, plus code checks on fold 1:
    (1) halving a random half of the units reproduces the all-halved rollout there and the fitted one elsewhere
    (units do not interact in the rollout); (2) halving the burden equals halving the ring weights (as CC)."""
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    Pf, Ph = np.full((n, 144), np.nan), np.full((n, 144), np.nan); chk = {}
    Fh = dict(Fb); Fh["burden"] = (Fb["burden"] * 0.5).astype(Fb["burden"].dtype)
    for k, dev, held in folds():
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fb, dev[:64], None, 0, "W+Cin+RK"); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        e.model.rest.open = True
        Pf[held] = G.export(e, Fb, held)["P"].astype(float)
        Ph[held] = G.export(e, Fh, held)["P"].astype(float)
        if k == 1:
            half = np.random.default_rng(0).random(n) < .5
            Fm = dict(Fb); Fm["burden"] = np.where(half[:, None], Fh["burden"], Fb["burden"]).astype(Fb["burden"].dtype)
            Pm = G.export(e, Fm, held)["P"].astype(float); hh = half[held]
            chk["relieved_vs_all_halved"] = float(np.nanmax(np.abs(Pm[hh] - Ph[held][hh])))
            chk["others_vs_fitted"] = float(np.nanmax(np.abs(Pm[~hh] - Pf[held][~hh])))
            th = e.model.rest.theta_b.detach().clone()
            with torch.no_grad():
                e.model.rest.theta_b.mul_(0.5)
            chk["burden_half_vs_kappa_half"] = float(np.nanmax(np.abs(G.export(e, Fb, held)["P"].astype(float) - Ph[held])))
            with torch.no_grad():
                e.model.rest.theta_b.copy_(th)
    return Pf, Ph, chk


def tr() -> None:
    import screen
    s = load_static(); F, Fs, hist = panel()
    y0, m, w = Fs["y0"].astype(float), Fs["m"].astype(float), s["w"].astype(float)
    reg, fam = s["regime"].astype(str), s["family"].astype(str); n = len(w); keys, g, counts = boot_setup(reg, fam)
    cust = F["cust"].astype(float)
    Fb = screen.attach_burden(Fs, "v1D", SHIFT, "real"); b2 = np.nan_to_num(Fb["burden"][:, 1].astype(float))
    tie = np.random.default_rng(BOOT_SEED).random(n) * 1e-12

    def fsum(v, sub):
        o = np.zeros(len(keys)); np.add.at(o, g[sub], (w * v)[sub]); return counts @ o

    res = {"budgets": list(BUDGETS), "relief": "regional burden halved", "origin_h": SHIFT, "hours": HZ, "seeds": {}}
    for sd in ("1", "2"):
        Pf, Ph, chk = rollouts(Fb, f"v1r48_rkf_s{sd}", n)
        av = ~np.isnan(Pf[:, :HZ]).any(1) & ~np.isnan(Ph[:, :HZ]).any(1) & (m.sum(1) > 0); out = av & (y0 >= .01)
        coh = cust * np.nan_to_num(Pf[:, :HZ]).sum(1); ben = np.where(out, coh - cust * np.nan_to_num(Ph[:, :HZ]).sum(1), 0.0)
        score = {"MODEL": ben, "SIZE": cust * y0, "BURDEN": b2}
        den_all, den_out = fsum(coh, av), fsum(coh, out)
        r = {"checks": chk, "units": int(av.sum()), "out_units": int(out.sum()),
             "negative_saving_share": float((w * (ben < 0))[out].sum() / w[out].sum()),
             "all_out_relieved_share_all": ratio_ci(coh - ben, coh, av, w, keys, g, counts), "budgets": {}}
        fams = np.unique(fam[out])
        for q in BUDGETS:
            sel, pi = {}, np.zeros(n)
            for rule in RULES:
                sv = np.zeros(n, bool)
                for f_ in fams:
                    idx = np.where(out & (fam == f_))[0]; k_ = math.ceil(q * len(idx))
                    sv[idx[np.argsort(-(score[rule][idx] + tie[idx]))[:k_]]] = True
                    pi[idx] = k_ / len(idx)
                sel[rule] = sv
            rq = {}
            for rule in RULES:
                rq[rule] = {"selected": int(sel[rule].sum()),
                            "saved_share_all": ratio_ci(coh - ben * sel[rule], coh, av, w, keys, g, counts),
                            "saved_share_out": ratio_ci(coh - ben * sel[rule], coh, out, w, keys, g, counts),
                            "capture": float((w * ben * sel[rule])[out].sum() / (w * ben)[out].sum())}
            rq["RANDOM"] = {"saved_share_all": float((w * ben * pi)[out].sum() / (w * coh)[av].sum()),
                            "capture": float((w * ben * pi)[out].sum() / (w * ben)[out].sum())}
            dm = fsum(ben * sel["MODEL"], out) / den_all
            for other in ("SIZE", "BURDEN"):
                dd = dm - fsum(ben * sel[other], out) / den_all
                pt = rq["MODEL"]["saved_share_all"][0] - rq[other]["saved_share_all"][0]
                rq[f"MODEL_minus_{other}"] = [pt, float(np.quantile(dd, .025)), float(np.quantile(dd, .975))]
            a_, b_ = sel["MODEL"], sel["SIZE"]
            rq["jaccard_MODEL_SIZE"] = float((a_ & b_).sum() / max((a_ | b_).sum(), 1))
            r["budgets"][str(q)] = rq
        res["seeds"][f"s{sd}"] = r
        f = lambda v: f"{100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"  # noqa: E731
        print(f"seed {sd}: checks {chk}; units {r['units']}, out {r['out_units']}; relieving every out unit saves {f(r['all_out_relieved_share_all'])} of all COH")
        for q, rq in r["budgets"].items():
            print(f"  budget {float(q):.0%}: MODEL {f(rq['MODEL']['saved_share_all'])} (capture {rq['MODEL']['capture']:.2f}) | SIZE {f(rq['SIZE']['saved_share_all'])}"
                  f" | BURDEN {f(rq['BURDEN']['saved_share_all'])} | RANDOM {100 * rq['RANDOM']['saved_share_all']:.1f}%"
                  f" | MODEL-SIZE {f(rq['MODEL_minus_SIZE'])} | MODEL-BURDEN {f(rq['MODEL_minus_BURDEN'])} | Jaccard {rq['jaccard_MODEL_SIZE']:.2f}")
    t10 = [res["seeds"][f"s{sd}"]["budgets"]["0.1"] for sd in ("1", "2")]
    res["model_beats_size_10pct_both_seeds"] = all(t["MODEL_minus_SIZE"][1] > 0 for t in t10)
    res["burden_rule_close"] = all(t["MODEL_minus_BURDEN"][0] < 0.5 * t["MODEL_minus_SIZE"][0] for t in t10)
    s1, s2 = (t["MODEL"]["saved_share_all"][0] for t in t10)
    res["seeds_within_factor_2"] = bool(max(s1, s2) <= 2 * min(s1, s2))
    print({k: res[k] for k in ("model_beats_size_10pct_both_seeds", "burden_rule_close", "seeds_within_factor_2")})
    (RES / "decision_tr.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"tr": tr}[sys.argv[1]]()
