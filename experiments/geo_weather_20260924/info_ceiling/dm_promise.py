"""Headroom check for the restore-by promise (exploratory, public US panel, used rows, stored out-of-fold predictions of the median-trained model).

Upper bound on the hours to 90% restoration, calibrated leave-one-storm-out in two ways: every county one unit, or every storm family one unit
(smallest factor whose average share of broken promises over the other storms, with one worst-case storm added, stays below the level).
48 h window: a county that is not back within 48 h breaks a promise only if it was given a bound below 48 h.

usage: python dm_promise.py
"""
from __future__ import annotations

import json

import numpy as np

from evidence import CACHE, ORIGINS, RES, setup


def main():
    ctx = setup(); fam = ctx["fam"]; out = {}
    for j in (1, 2):
        o = ctx["org"][j]; T0 = np.load(CACHE / f"v1r48_rkm_s0_d{o['d']}.npy"); ok = o["sel"] & np.isfinite(T0) & np.isfinite(o["To"]); f, T, Th = fam[ok], np.minimum(o["To"][ok], 49.0), T0[ok]; S = np.log(T / Th); u, k = np.unique(f, return_inverse=True); n = np.bincount(k); G = len(u); big = n >= 40
        print(f"origin +{o['d']} h: {ok.sum()} counties, {G} storm families, {big.sum()} with at least 40 counties; not restored within 48 h {np.mean(T >= 49):.1%}")
        for a in (.17, .10):
            res = {}
            for nm in ("no calibration", "county as unit", "storm as unit"):
                miss, bound = np.zeros(G), np.zeros(G)
                for s in range(G):
                    c = k != s
                    if nm == "no calibration": lam = 0.0
                    elif nm == "county as unit":
                        q = np.sort(S[c]); lam = q[min(int(np.ceil((len(q) + 1) * (1 - a))) - 1, len(q) - 1)]
                    else:
                        q = np.argsort(S[c]); v = S[c][q]; w = 1 / n[k[c]][q]; left = w.sum() - np.cumsum(w); g = np.flatnonzero((1 + left) / G <= a); lam = v[g[0]] if len(g) else np.inf          # (1 + sum of missed shares) / (other storms + 1)
                    m = k == s; U = Th[m] * np.exp(lam); given = U < 49; miss[s] = np.mean(given & (T[m] > U)); bound[s] = given.mean()
                res[nm] = dict(kept=float(1 - miss.mean()), kept_large=float(1 - miss[big].mean()), storms_10pts_short=int((1 - miss < 1 - a - .1).sum()), large_storms_10pts_short=int((1 - miss[big] < 1 - a - .1).sum()), with_bound=float(np.average(bound, weights=n)))
                r = res[nm]; print(f"   level {1 - a:.0%}, {nm}: promises kept {r['kept']:.1%} (large storms {r['kept_large']:.1%}); storms more than 10 points short {r['storms_10pts_short']} of {G} (large {r['large_storms_10pts_short']} of {big.sum()}); counties given a bound {r['with_bound']:.0%}")
            out[f"+{o['d']} h, {1 - a:.0%}"] = res
    (RES / "dm_promise.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
