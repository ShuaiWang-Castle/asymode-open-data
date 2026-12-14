"""Post hoc diagnostic after J2r (not a registered test; notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md, J3 motivation): do new outages
after the origin (upward moves of the hourly series within 48 h) create the late shared component, or dilute it?
Prints shares of county-episodes with new outages and same-region pair correlations of residual normal scores by lag, for all pairs
and for pairs without new outages.
  python joint_reoutage_diag.py
"""
import sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from scipy.special import ndtri
from cohort_kernel import PRE, SERIES, data
from joint_field import rows, strata
from joint_gap import CELL, EVAL, NMIN
from restoration_curves import GEOM, U

keep = pd.read_parquet(GEOM, columns=U)[U].notna().any(axis=1).to_numpy()
SER = np.load(SERIES)["series"][keep].astype(np.float64)

def nscore(x, rng):
    r = np.argsort(np.argsort(x + 1e-12 * rng.standard_normal(len(x)), kind="stable"), kind="stable")
    return ndtri((r + 0.5) / len(x))

for origin in (0, 12):
    R = rows(origin, False); slow, elig, sid, pools, zs = strata(R)
    ix = data(origin, False)[-1]; s = SER[ix][:, PRE + origin: PRE + origin + 49]
    s0 = s[:, 0]; dif = np.diff(s, axis=1)
    up48 = np.nansum(np.clip(dif, 0, None), 1) / s0; up_late = np.nansum(np.clip(dif[:, 24:], 0, None), 1) / s0
    e = np.flatnonzero(elig & np.isfinite(up48)); rng = np.random.default_rng(0)
    res = R["Y"] - R["pred"]; lags = R["lags"]
    Z = {L: nscore(res[e, lags.index(L)], rng) for L in EVAL}
    key = pd.MultiIndex.from_arrays([R["g"][e], R["cx"][e], R["cy"][e]]); rid, _ = pd.factorize(key)
    I, J = [], []
    for r in np.flatnonzero(np.bincount(rid) >= NMIN):
        m = np.flatnonzero(rid == r); i, j = np.triu_indices(len(m), 1); I.append(m[i]); J.append(m[j])
    I, J = np.concatenate(I), np.concatenate(J)
    u = up48[e]; ul = up_late[e]; bc = R["bcls"][e]
    print(f"origin {origin}: eligible {len(e)} | same-region pairs {len(I)}")
    print("  share with new outages >= 10% of origin stock within 48 h:", round(float((u >= .10).mean()), 3),
          "| by burden class", [round(float((u[bc == k] >= .10).mean()), 3) for k in range(3)],
          "| >= 2%:", round(float((u >= .02).mean()), 3), "| late (24-48 h) >= 10%:", round(float((ul >= .10).mean()), 3))
    zu = nscore(u, rng)
    print("  same-region pair corr of new-outage amount (normal scores):", round(float(np.corrcoef(zu[I], zu[J])[0, 1]), 3))
    for name, keepp in (("all pairs", np.ones(len(I), bool)), ("neither >= 10%", (u[I] < .10) & (u[J] < .10)),
                        ("neither >= 2%", (u[I] < .02) & (u[J] < .02)), ("both >= 10%", (u[I] >= .10) & (u[J] >= .10))):
        print(f"  {name:15s} pairs {int(keepp.sum()):7d} | residual pair corr by lag",
              {L: round(float(np.corrcoef(Z[L][I[keepp]], Z[L][J[keepp]])[0, 1]), 3) for L in EVAL})
    # residual at 48 h vs own new outages
    print("  spearman(own new outages, residual 48 h):", round(float(np.corrcoef(zu, Z[48])[0, 1]), 3),
          "| residual 24 h:", round(float(np.corrcoef(zu, Z[24])[0, 1]), 3), "| residual 6 h:", round(float(np.corrcoef(zu, Z[6])[0, 1]), 3))
