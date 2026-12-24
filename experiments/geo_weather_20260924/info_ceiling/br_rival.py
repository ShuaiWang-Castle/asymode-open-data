"""Do weekends lengthen the wait, or every repair? (pool-days, rosters and weekday lines exactly as in br_crews.py, days of every size)

    python -I br_rival.py <year tag> [out.json]

A pool keeps the share m of its crews at weekends. Two predictions of the weekend delay, log hours per fault against the pool's weekday
line at the same size, neither of which uses weekend hours:
  line    log[(tau + kappa S / m) / (tau + kappa S)]: fewer crews lengthen the wait only, so nothing happens on days without a wait
  rival   log(1 / m): every repair takes 1 / m times as long, whatever the wait
  bins    six groups of pool-days with equal numbers of days, by the share of the hours that is waiting on a weekday of that size,
          kappa S / (tau + kappa S): recorded delay, both predictions; gap = mean distance of the rival minus mean distance of the line over
          the six groups, bootstrap over utilities
  joint   the delay on both predictions and a weekend effect that all pools share, for all days, for busy days and for the others"""
import json, sys
from pathlib import Path
import numpy as np
import br_crews as K


def main(tag, out=None, B=4000):
    f = K.days(tag); s = f["new"] / f["usual_new"]; pool, day, w, cell, ut = (f[k] for k in ("pool", "day", "new", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); good = f["ok"] & (f["overlap"] < .25); H, C, S = np.maximum(f["hours"], .01), np.maximum(f["crews"], 1), np.maximum(f["S"], 1); P = pool.max() + 1; m, tau, kap = np.full(P, np.nan), np.full(P, np.nan), np.full(P, np.nan); ordinary = good & (s >= .7) & (s < 1.3)
    for p in range(P):                                                                                                # as in br_crews.weekend
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0]); u = S[k].mean(); t = K.line(S[k] / u, H[k], w[k]); tau[p], kap[p] = t[0], t[1] / u
    A = good & np.isfinite(m)[pool]; M, t, k = (np.nan_to_num(x, nan=1.0)[pool] for x in (m, tau, kap)); h0 = t + k * S; y = lg(H) - lg(h0); line, rival, share = lg((t + k * S / M) / h0), lg(1 / M), k * S / np.maximum(h0, 1e-9); sl = lambda z, *X: K.slope(y[z], [x[z] for x in X], w[z], pool[z], day[z], ut[z])
    O = dict(tag=tag, pools=len(np.unique(pool[A])), utilities=len(np.unique(ut[A])), days=int(A.sum()), weekend_days=int(we[A].sum()), bins=[], joint={}); U = ut.max() + 1; e = np.quantile(share[A], np.linspace(0, 1, 7)); g = np.clip(np.searchsorted(e, share, "right") - 1, 0, 5); Q = np.zeros((6, 6, U))
    for b in range(6):
        z = A & (g == b); c = pool[z] * 1; n = np.bincount(c, w[z], P); dm = lambda v: v - (np.bincount(c, w[z] * v, P) / np.maximum(n, 1e-9))[c]; a, r = dm(we[z]), dm(y[z]); W = w[z] * we[z]
        for i, v in enumerate((w[z] * a * r, w[z] * a * a, W * line[z], W * rival[z], W)): Q[i, b] = np.bincount(ut[z], v, U)
        O["bins"].append(dict(share=[float(e[b]), float(e[b + 1])], recorded=sl(z, we)[0], line=float(Q[2, b].sum() / Q[4, b].sum()), rival=float(Q[3, b].sum() / Q[4, b].sum()), weekend_days=int(we[z].sum())))
    cnt = np.random.default_rng(0).multinomial(U, np.full(U, 1 / U), B); cnt = np.concatenate([np.ones((1, U)), cnt]); T = np.einsum("ibu,ru->rib", Q, cnt); d = T[:, 0] / T[:, 1]; D = {k: np.abs(d - T[:, i] / T[:, 4]).mean(1) for k, i in (("line", 2), ("rival", 3))}; q = lambda v: [float(v[0]), *(float(x) for x in np.quantile(v[1:], [.025, .975]))]; O["distance"] = dict(line=q(D["line"]), rival=q(D["rival"]), gap=q(D["rival"] - D["line"]))
    for nm, z in {"all days": A, "busy days (1.5 times the usual faults)": A & (s >= 1.5), "other days": A & (s < 1.5)}.items(): O["joint"][nm] = dict(zip(("line", "rival", "common"), sl(z, we * line, we * rival, we))) | dict(line_alone=sl(z, we * line)[0], rival_alone=sl(z, we * rival)[0], days=int(z.sum()))
    r = lambda v: "%.3f [%.3f, %.3f]" % tuple(v); print(tag, O["pools"], "pools of", O["utilities"], "utilities,", O["days"], "days,", O["weekend_days"], "at weekends"); [print("  waiting share %.2f-%.2f  recorded %s  line %.3f  rival %.3f  weekend days %d" % (*b["share"], r(b["recorded"]), b["line"], b["rival"], b["weekend_days"])) for b in O["bins"]]; print("  mean distance: line", r(O["distance"]["line"]), "rival", r(O["distance"]["rival"]), "gap", r(O["distance"]["gap"])); [print("  %-40s joint: line %s rival %s common %s | alone: line %s rival %s" % (k_, *(r(v[q_]) for q_ in ("line", "rival", "common", "line_alone", "rival_alone")))) for k_, v in O["joint"].items()]
    if out: Path(out).write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
