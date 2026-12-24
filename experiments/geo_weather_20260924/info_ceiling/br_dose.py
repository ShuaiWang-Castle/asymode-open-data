"""The weekend test with the crews that really worked in the storms (pool-days of info_ceiling/br_panel.py, definitions of br_crews.py).

    python -I br_dose.py <year tag> [out.json]

br_crews.py uses the roster of ordinary days as the number of weekend crews. On storm days pools call in more crews than usual, on
weekdays more than at weekends, so the roster is not the number of crews at work. Here the delay is predicted from the crews at work,
and because crews follow the storm, they are instrumented by the roster of ordinary days times weekend.
  first     log crews at work on busy days: slope on the weekend roster, common weekend shortfall, at equal size
  line      log(hours / line at weekday crews) on the delay that the line predicts for the crews at work; 1 = as predicted
  elastic   log hours on log size and log crews; the exchange says that the two add up to zero
Each with and without a weekend effect that all pools share. Pool effects, weights = faults, the larger of the standard errors
clustered by utility and by pool and week."""
import json, sys
from pathlib import Path
import numpy as np
import br_crews as K


def dm(v, c, w): c = np.unique(c, return_inverse=True)[1]; return v - (np.bincount(c, w * v) / np.bincount(c, w))[c]


def iv(y, X, Z, w, pool, cls):
    """two-stage least squares, as many instruments as regressors -> coefficients, covariance per clustering"""
    y = dm(y, pool, w); X, Z = (np.stack([dm(x, pool, w) for x in Q], 1) for Q in (X, Z)); A = np.linalg.inv((Z * w[:, None]).T @ X); b = A @ (Z * w[:, None]).T @ y; e = y - X @ b; V = []
    for c in cls: g = np.unique(c, return_inverse=True)[1]; U = np.stack([np.bincount(g, w * Z[:, j] * e) for j in range(Z.shape[1])], 1); V.append(A @ (U.T @ U) @ A.T)
    return b, V


def main(tag, out=None):
    f = K.days(tag); s = f["new"] / f["usual_new"]; pool, day, w, cell, ut = (f[k] for k in ("pool", "day", "new", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); good = f["ok"] & (f["overlap"] < .25); H, C, S = np.maximum(f["hours"], .01), np.maximum(f["crews"], 1), np.maximum(f["S"], 1)
    P = pool.max() + 1; m, tau, kap = np.full(P, np.nan), np.full(P, np.nan), np.full(P, np.nan); ordinary, busy = good & (s >= .7) & (s < 1.3), good & (s >= 1.5)
    for p in range(P):                                                                                                # roster and line per pool, exactly as in br_crews.weekend
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0]); u = S[k].mean(); t = K.line(S[k] / u, H[k], w[k]); tau[p], kap[p] = t[0], t[1] / u
    use = np.isfinite(m)[pool]; M, t, k = (np.nan_to_num(x, nan=1.0)[pool] for x in (m, tau, kap)); h0 = t + k * S; off = lg(H) - lg(h0); z = busy & use; cls = (ut[z], pool[z] * 60 + day[z] // 7); W = we[z]
    q = good & use & (we == 0); b1 = K.ols(lg(C[q]), [lg(S[q])], w[q], pool[q], ut[q])[0][0]; usual = (np.bincount(pool[q], w[q] * (lg(C[q]) - b1 * lg(S[q])), minlength=P) / np.maximum(np.bincount(pool[q], w[q], minlength=P), 1e-9))[pool] + b1 * lg(S); act = lg(C) - usual          # crews of the day over the weekday crews at this size
    late = lambda x: lg((t + k * S / np.exp(x)) / h0); D, R0 = late(act)[z], (we * late(lg(M)))[z]; a, c, r = lg(S[z]), lg(C[z]), (we * lg(M))[z]
    ci = lambda b, V, j: [float(b[j]), *(float(b[j] + i * 1.96 * max(v[j, j] for v in V) ** .5) for i in (-1, 1))]; tot = lambda b, V: [float(b[0] + b[1]), *(float(b[0] + b[1] + i * 1.645 * max(v[:2, :2].sum() for v in V) ** .5) for i in (-1, 1))]
    b, V = iv(lg(C[z]), [r, W, a], [r, W, a], w[z], pool[z], cls); O = dict(tag=tag, pools=len(np.unique(pool[z])), utilities=len(np.unique(ut[z])), busy_days=int(z.sum()), weekend_days=int(W.sum()), first=dict(slope=ci(b, V, 0), common=ci(b, V, 1), size=ci(b, V, 2)))
    b, V = iv(off[z], [D], [R0], w[z], pool[z], cls); O["line"] = dict(slope=ci(b, V, 0)); b, V = iv(off[z], [D, W], [R0, W], w[z], pool[z], cls); O["line_common"] = dict(slope=ci(b, V, 0), common=ci(b, V, 1))
    b, V = iv(lg(H[z]), [a, c], [a, r], w[z], pool[z], cls); O["elastic"] = dict(size=ci(b, V, 0), crews=ci(b, V, 1), sum90=tot(b, V)); b, V = iv(lg(H[z]), [a, c, W], [a, r, W], w[z], pool[z], cls); O["elastic_common"] = dict(size=ci(b, V, 0), crews=ci(b, V, 1), common=ci(b, V, 2), sum90=tot(b, V))
    e = z & (we == 1); av = lambda x: float(np.average(x[e], weights=w[e])); O["mean_delay"] = dict(recorded=ci(*iv(off[z], [W], [W], w[z], pool[z], cls), 0), roster=av(late(lg(M))), crews_at_work=ci(*iv(D, [W], [W], w[z], pool[z], cls), 0)); print(json.dumps(O, indent=1))
    if out: Path(out).write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
