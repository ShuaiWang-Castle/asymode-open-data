"""C5 (notes/COMPONENT_EVIDENCE_STANDARD_20261211_ZH.md): does the congestion strength RKF learned from between-storm
differences (burden fixed over the horizon) give the within-episode coupling measured without the model? RKF's saved
held-out rates and fold kappas (seeds 0-2), stock recomputed as in RKO with the observed burden of each previous hour
(RKF-O), the burden fixed at the origin (implementation check) and the ring term off (kappa = 0); every path, the saved
prediction and the observed stock through the PPC regression (same steps, fixed effects and clustering).
    python kappa_scale.py   -> results/v1/info_ceiling/kappa_scale.json
    python kappa_scale.py rkm 1 2   -> kappa_scale_rkm.json (MED follow-up: RKM, seeds 1 and 2; no PPC re-check)
"""
from __future__ import annotations

import json

import numpy as np

from congestion_fe import EPS, STEP, build, demean, wls_cr1
from geo_evidence import fold_of_unit
from post_onset import H, SHIFT
from probe import RES, ROOT
from score_dose import collect

SEEDS = ("0", "1", "2")
OBS_B_REGISTERED = (0.046, 0.202)        # the observed B interval written in the registration (congestion_ppc.json)


def main(arm: str = "rkf", *seeds) -> None:
    import screen
    SEEDS_ = tuple(seeds) or SEEDS; tag = arm.upper()
    d = build(); y = d["y"]; n = len(y)
    ui, tt, ctrl, x3, cl, sysv = d["ui"], d["tt"], d["ctrl"], d["x3"], d["cl"], d["sysv"]
    keep = (tt >= SHIFT) & (tt + STEP <= 143)
    ui_k, tt_k = ui[keep], tt[keep]
    _, unit_id = np.unique(ui_k, return_inverse=True)
    _, sb_id = np.unique(np.char.add(np.char.add(sysv[ui_k], "|"), (tt_k // 6).astype(str)), return_inverse=True)
    clk = cl[keep]; wt = np.ones(keep.sum()); x = x3[keep, 1:2]; other = ctrl[keep, 1:]       # since-peak bins + weather

    def coef(s0, s1):
        dy = np.log(s1 + EPS) - np.log(s0 + EPS); ls = np.log(s0 + EPS); out = {}
        for fe in ("A", "B"):
            groups = [unit_id] if fe == "A" else [unit_id, sb_id]
            Z = demean(np.c_[dy, x, ls, other], groups, wt); b, se, q = wls_cr1(Z[:, 0], Z[:, 1:], wt, clk)
            out[fe] = [float(b[0]), float(b[0] - q * se[0]), float(b[0] + q * se[0])]
        return out

    F0 = screen.load("v1D"); y0 = screen.shift_origin(F0, SHIFT)["y0"].astype(float); fold = fold_of_unit(n)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    rings = np.nan_to_num(zb["rings"].astype(float))
    prev = rings[:, c0 + SHIFT - 1:c0 + SHIFT - 1 + H, :]                     # observed burden of the previous hour, steps 0..H-1
    res = {"steps": int(keep.sum()), "units": int(len(np.unique(ui_k))), "storms": int(len(np.unique(clk))),
           "coef": {"observed": coef(y[ui_k, tt_k], y[ui_k, tt_k + STEP])}, "check": {}, "kappa": {}}
    for sd in SEEDS_:
        lab = f"v1r48_{arm}_s{sd}"; P0, U, R, _, _ = collect(lab, n)
        kap = {k: json.loads((ROOT / "runs" / "geo_weather_20260924" / lab / f"fold{k:02d}" / "DONE.json").read_text()) for k in range(1, 6)}
        KL = np.array([kap[f]["rest_kappa_l"] for f in fold]); KB = np.array([kap[f]["rest_kappa_b"] for f in fold])
        res["kappa"][f"s{sd}"] = [{"kappa_l": kap[k]["rest_kappa_l"], "kappa_rings": kap[k]["rest_kappa_b"]} for k in range(1, 6)]

        def path(kb):                                                          # kb [n, H] = sum_k kappa_k b_k(t)
            p_, out = y0.copy(), np.full((n, 144), np.nan)
            for t in range(H):
                p_ = np.clip(p_ + U[:, t] * (1 - p_) - R[:, t] * p_ / ((1 + KL * R[:, t] * p_) * (1 + kb[:, t])), 0, 1); out[:, t] = p_
            return out
        paths = {"saved": P0,
                 "fixed": path(np.repeat(np.einsum("nk,nk->n", rings[:, c0 + SHIFT - 1, :], KB)[:, None], H, 1)),
                 "O": path(np.einsum("ntk,nk->nt", prev, KB)),
                 "k0": path(np.zeros((n, H)))}
        hh = ~np.isnan(P0[:, :H]).any(1)
        res["check"][f"s{sd}_fixed_vs_saved_max_abs"] = float(np.abs(paths["fixed"][hh, :H] - P0[hh, :H]).max())
        for nm, P in paths.items():
            a, b = P[ui_k, tt_k - SHIFT], P[ui_k, tt_k + STEP - SHIFT]
            assert not np.isnan(a).any() and not np.isnan(b).any(), (sd, nm)
            res["coef"][f"{tag}-{nm}_s{sd}"] = coef(a, b)
        print(f"seed {sd}: fixed vs saved max |diff| {res['check'][f's{sd}_fixed_vs_saved_max_abs']:.1e}", flush=True)
    ppc = json.loads((RES / "congestion_ppc.json").read_text())["coef"]
    mx = lambda u, v: float(max(abs(a_ - b_) for fe in ("A", "B") for a_, b_ in zip(u[fe], v[fe])))  # noqa: E731
    # registered as bit-identical; equal to ~1e-16 (floating-point summation order), so the largest difference is reported
    res["check"]["observed_vs_ppc_max_abs"] = mx(res["coef"]["observed"], ppc["observed"])
    if arm == "rkf":
        res["check"]["saved_s0_vs_ppc_rkf_max_abs"] = mx(res["coef"]["RKF-saved_s0"], ppc["RKF"])
    ob = res["coef"]["observed"]["B"]
    res["check"]["observed_interval_as_registered"] = (round(ob[1], 3), round(ob[2], 3)) == OBS_B_REGISTERED
    cfr = json.loads((RES / "congestion_replication.json").read_text())["specs"]["B"]["x"]
    side = {}
    for sd in SEEDS_:
        v = res["coef"][f"{tag}-O_s{sd}"]["B"]
        side[sd] = ("inside" if ob[1] <= v[0] <= ob[2] and v[1] > 0 else "inside, own interval includes 0" if ob[1] <= v[0] <= ob[2]
                    else "below" if v[0] < ob[1] else "above")
    res["rkf_o_vs_observed_B"] = side
    res["rkf_o_inside_independent_years_B"] = {sd: bool(cfr[1] <= res["coef"][f"{tag}-O_s{sd}"]["B"][0] <= cfr[2]) for sd in SEEDS_}
    res["ring_50_150_largest_folds"] = int(sum(int(np.argmax(f["kappa_rings"]) == 1) for s in res["kappa"].values() for f in s))
    if all(v == "inside" for v in side.values()):
        res["verdict"] = "kappa scale matches the within-episode coupling measured without the model"
    elif any(v == "below" for v in side.values()) and not any(v == "above" for v in side.values()):
        res["verdict"] = "kappa too weak for the within-episode dynamics"
    elif any(v == "above" for v in side.values()) and not any(v == "below" for v in side.values()):
        res["verdict"] = "kappa too strong for the within-episode dynamics"
    else:
        res["verdict"] = "not matched (mixed across seeds)"
    print(f"steps {res['steps']}, units {res['units']}, storms {res['storms']} | checks {res['check']}")
    for k, v in res["coef"].items():
        print(f"   {k:16s} A {v['A'][0]:+.4f} [{v['A'][1]:+.4f}, {v['A'][2]:+.4f}] | B {v['B'][0]:+.4f} [{v['B'][1]:+.4f}, {v['B'][2]:+.4f}]")
    print("RKF-O vs observed (B):", side, "| inside independent-years interval:", res["rkf_o_inside_independent_years_B"],
          "| 50-150 km ring largest in", res["ring_50_150_largest_folds"], f"of {5 * len(SEEDS_)} fold fits")
    print("verdict:", res["verdict"])
    (RES / ("kappa_scale.json" if arm == "rkf" else f"kappa_scale_{arm}.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
