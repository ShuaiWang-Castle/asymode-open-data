"""Which part of a repair grows on busy days, and what are crews worth with a weekend effect in the model? (notes/BUSY_DAYS_PARTS_SCOPE_20261224_ZH.md)

    python br_busy_parts.py <year tag> [out.json]

Days, pools, weights, pool effects, instrument and standard errors of br_departures.py. For the hours until repaired, the wait for a crew, the drive and
the work on site: the elasticity to the size of the day alone (beta), and to size (b) and crews at work (-c) together, crews instrumented by weekend x
roster; everything without and with a weekend effect that all pools share. The decomposition beta - c = (b - c) - c eps is exact in both."""
import json, sys
from pathlib import Path
import numpy as np
import br_crews as K
from br_dose import iv


def main(tag, out=None):
    f = K.days(tag); s = f["new"] / f["usual_new"]; pool, day, w, cell, ut = (f[k] for k in ("pool", "day", "new", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); good = f["ok"] & (f["overlap"] < .25); C, S = np.maximum(f["crews"], 1), np.maximum(f["S"], 1)
    P = pool.max() + 1; m = np.full(P, np.nan); ordinary, busy = good & (s >= .7) & (s < 1.3), good & (s >= 1.5)
    for p in range(P):                                                                                                # the same pools as in br_dose.main
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0])
    z = busy & np.isfinite(m)[pool]; a, c, r, d = lg(S[z]), lg(C[z]), (we * lg(np.nan_to_num(m, nan=1.0)[pool]))[z], we[z]; cls = (ut[z], pool[z] * 60 + day[z] // 7)
    Y = dict(hours=lg(np.maximum(f["hours"], .01))) | {n: lg(np.maximum(f[n], 1 / 60)) for n in ("wait", "travel", "work")}; se = lambda V, g: max(float(g @ v @ g) for v in V) ** .5; ci = lambda x, e, t=1.96: [float(x), float(x - t * e), float(x + t * e)]  # noqa: E731
    av = lambda n: float(np.average(np.maximum(f[n], 0)[z], weights=w[z])); R = dict(tag=tag, days=int(z.sum()), weekend_days=int(d.sum()), pools=len(np.unique(pool[z])), utilities=len(np.unique(ut[z])), mean_hours={n: av(n) for n in ("hours", "wait", "travel", "work")})  # noqa: E731
    for nm, X in (("as before", []), ("with a weekend effect", [d])):
        e, U = iv(c, [a, *X], [a, *X], w[z], pool[z], cls); R[nm] = dict(crews_on_size=ci(e[0], se(U, np.eye(1 + len(X))[0])))
        for n, y in Y.items():
            B, V = iv(y[z], [a, c, *X], [a, r, *X], w[z], pool[z], cls); g, T = iv(y[z], [a, *X], [a, *X], w[z], pool[z], cls); u = np.eye(2 + len(X)); b, k, beta = B[0], -B[1], g[0]; assert abs(beta - (b - k * e[0])) < 1e-8
            R[nm][n] = dict(on_size=ci(beta, se(T, np.eye(1 + len(X))[0])), on_size_at_equal_crews=ci(b, se(V, u[0])), on_crews=ci(B[1], se(V, u[1])), slower_at_equal_load90=ci(b - k, se(V, u[0] + u[1]), 1.645), called_in=float(k * e[0]), size_minus_crews=float(beta - k))
    v = lambda q: "%6.2f [%5.2f, %5.2f]" % tuple(q); print(tag, {k: R[k] for k in ("days", "weekend_days", "pools", "utilities")}, "mean hours", {k: round(x, 2) for k, x in R["mean_hours"].items()})  # noqa: E731
    for nm in ("as before", "with a weekend effect"):
        print(" ", nm, "| crews on size", v(R[nm]["crews_on_size"]))
        for n in Y: q = R[nm][n]; print("    %-7s on size %s | at equal crews %s, on crews %s | slower at equal load (90%%) %s, called in %.2f, size minus crews %.2f" % (n, v(q["on_size"]), v(q["on_size_at_equal_crews"]), v(q["on_crews"]), v(q["slower_at_equal_load90"]), q["called_in"], q["size_minus_crews"]))
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
