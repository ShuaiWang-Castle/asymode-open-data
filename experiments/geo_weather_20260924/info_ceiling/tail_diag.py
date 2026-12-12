"""Descriptive (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, WS motivation): held-out RKM / hostM seed-0 trajectories
at the +48 h origin, relative curves p_t / y0 of the units out >= 1%, by 50-150 km burden class, unweighted and
design-weighted, split by the trend over the hours before the origin (still rising vs already falling).

    python tail_diag.py     -> results/v1/info_ceiling/tail_diag.json
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from evidence import RES, ROOT, load_static
from post_onset import transfer

D = 48
H = [1, 2, 3, 6, 12, 24, 36]


def main() -> None:
    import screen
    F0 = screen.load("v1D"); n = len(F0["y"])
    Fs = screen.shift_origin(F0, D); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float)
    w = load_static()["w"].astype(float)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    bc = np.digitize(np.nan_to_num(zb["rings"][:, c0 + D - 1, 1].astype(float)), [.005, .05])
    P = {"RKM": transfer(F0, "v1r48_rkm_s0", "W+Cin+RK", True, D, n, "real"), "hostM": transfer(F0, "v1r48_hostm_s0", "W+Cin", False, D, n, "real")}
    yo, mo = y[:, :48], m[:, :48]
    out = (y0 >= .01) & (mo.sum(1) > 0)
    yf, of = F0["y_full"].astype(float), F0["obs_full"].astype(bool)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trend = y0 - np.nanmean(np.where(of[:, D + 66:D + 69], yf[:, D + 66:D + 69], np.nan), 1)   # vs the mean of hours -6..-4
        pmax = np.nanmax(np.where(of[:, D:D + 72], yf[:, D:D + 72], np.nan), 1)
    res = {"origin_h": D, "units_out": int(out.sum()), "hours": H, "loss_share_out_units": {}, "classes": {}}
    for k, p in P.items():
        e = np.abs(p - y) * m
        res["loss_share_out_units"][k] = float(e[out].sum() / e.sum())

    def med(a, s, wt):
        r = []
        for h in H:
            ok = s & (mo[:, h] > 0); v = a[ok, h] / y0[ok]
            if wt is None:
                r.append(float(np.median(v)))
            else:
                o = np.argsort(v); cw = np.cumsum(wt[ok][o]) / wt[ok].sum(); r.append(float(v[o][np.searchsorted(cw, .5)]))
        return r
    for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%")):
        for tn, ts in (("all", np.ones(n, bool)), ("rising", trend > 0), ("falling", trend <= 0)):
            s = out & (bc == c) & ts
            if s.sum() < 8:
                continue
            res["classes"][f"{nm} {tn}"] = {"units": int(s.sum()), "median_y0_over_max72": float(np.median(y0[s] / pmax[s])),
                                            "unweighted": {"observed": med(yo, s, None), **{k: med(p[:, :48], s, None) for k, p in P.items()}},
                                            "weighted": {"observed": med(yo, s, w), **{k: med(p[:, :48], s, w) for k, p in P.items()}}}
    for k, v in res["classes"].items():
        print(k, v["units"], f"y0/max {v['median_y0_over_max72']:.2f}", {kk: np.round(vv, 3).tolist() for kk, vv in v["unweighted"].items()})
    print("loss share of the out units:", res["loss_share_out_units"])
    (RES / "tail_diag.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
