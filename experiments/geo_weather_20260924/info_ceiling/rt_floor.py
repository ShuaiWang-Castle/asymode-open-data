"""Post hoc PH28 (notes/SCC_20261220_ZH.md, registered 2026-12-20 04:02 before running; descriptive, no verdict changes): how well the
daily-origin correlogram floor b is identified. Recomputes the training-period randomized-PIT normal scores exactly as J30 (rt_c3.run:
seed-0 analog draws, SEED + 9) and the per-snapshot-storm binned pair sums, then refits the constrained correlogram
  (i) per training year, (ii) leaving out each of the 10 snapshot storms with the most pairs, (iii) leaving out the top 1, 3 and 10,
and lists those storms (date, counties, share of pairs). Both splits.
  python rt_floor.py   -> results/v1/info_ceiling/rt_floor.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import rt_c3 as C  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUT = RES / "rt_floor.json"


def per_storm(trp, z, xyz, sid):
    zm, zv = z.mean(), z.var(); nb = len(C.MID); ss = [s for s in np.unique(sid[trp]) if (sid[trp] == s).sum() >= 2]
    NUM, CNT = np.zeros((len(ss), nb)), np.zeros((len(ss), nb))
    for i, s in enumerate(ss):
        ii = np.flatnonzero(sid[trp] == s); zz = z[ii] - zm; xx = xyz[trp[ii]]
        d = np.linalg.norm(xx[:, None, :] - xx[None, :, :], axis=-1); iu = np.triu_indices(len(ii), 1); pr = (zz[:, None] * zz[None, :])[iu] / zv
        b = np.digitize(d[iu], C.EDGES) - 1; ok = (b >= 0) & (b < nb)
        NUM[i] = np.bincount(b[ok], pr[ok], minlength=nb); CNT[i] = np.bincount(b[ok], minlength=nb)
    return np.array(ss), NUM, CNT


def fit(NUM, CNT, keep):
    a, l, b = C.corr_fit(NUM[keep].sum(0), CNT[keep].sum(0)); return dict(a=float(a), l=float(l), b=float(b), storms=int(keep.sum()))


def main():
    R, _ = C.load(); Z = np.load(C.GBM); out = {"design": "notes/SCC_20261220_ZH.md PH28 (registered 2026-12-20 04:02 before running)"}
    wobs = C.WTS[0] + (np.clip(R[C.RC].to_numpy(), 0, C.RMAX) * C.WTS[1:]).sum(1); n = R.n.to_numpy(); y = n * wobs
    xyz = C.xyz_of(R.lat.to_numpy(), R.lon.to_numpy()); sid = R.sid.to_numpy(); bcls = R.bcls.to_numpy()
    day = R.day.astype(str).to_numpy(); year = R.year.to_numpy()
    for sp in ("J4", "J11"):
        P4 = Z[f"{sp}_pred"]; fold = Z[f"{sp}_fold"]; tr, _ = C.masks(R, sp); trp = np.flatnonzero(tr)
        A_tr = C.analogs(P4, tr, bcls, trp, fold, fold); X0 = C.draws(A_tr, trp, sid, n, wobs, 0); z, _ = C.pit_z(X0, y[trp], C.SEED + 9)
        ss, NUM, CNT = per_storm(trp, z, xyz, sid); allk = np.ones(len(ss), bool); r = {"all": fit(NUM, CNT, allk)}
        first = {s: int(trp[np.flatnonzero(sid[trp] == s)[0]]) for s in ss.tolist()}
        yr = np.array([year[first[s]] for s in ss.tolist()]); r["per_year"] = {int(Y): fit(NUM, CNT, yr == Y) for Y in np.unique(yr)}
        pairs = CNT.sum(1); top = np.argsort(-pairs)[:10]; tot = pairs.sum()
        r["top10"] = [dict(storm=int(ss[i]), day=day[first[int(ss[i])]], counties=int((sid[trp] == ss[i]).sum()), pair_share=float(pairs[i] / tot),
                           loo=fit(NUM, CNT, allk & (np.arange(len(ss)) != i))) for i in top]
        r["drop_top"] = {str(k): fit(NUM, CNT, ~np.isin(np.arange(len(ss)), np.argsort(-pairs)[:k])) for k in (1, 3, 10)}
        r["storms"] = int(len(ss)); r["rows"] = int(len(trp))
        out[sp] = r
        print(sp, "done", flush=True)
    OUT.write_text(json.dumps(out)); print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
