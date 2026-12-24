"""What else grows with the size of a busy day: the crews and the work (notes/TWO_DEPARTURES_SCOPE_20261224_ZH.md).

    python br_departures.py <year tag> [out.json]

Same days, weights, pool effects and instrument as "elastic" in br_dose.py. Without crews on record, hours out grow with the size of the day by
beta = b - c * eps, where b and -c are the elasticities of hours to size and to crews and eps is the elasticity of the crews at work to size. Read as
the value of crews, beta misses c by (b - c) - c * eps: too high by how far the work gets harder at equal faults per crew, too low by the crews that
are called in. The three numbers add up exactly, because size is its own instrument."""
import json, sys
from pathlib import Path
import numpy as np
import br_crews as K
from br_dose import iv


def main(tag, out=None):
    f = K.days(tag); s = f["new"] / f["usual_new"]; pool, day, w, cell, ut = (f[k] for k in ("pool", "day", "new", "cell", "utility")); lg = np.log; we = (f["weekday"] >= 5).astype(float); good = f["ok"] & (f["overlap"] < .25); H, C, S = np.maximum(f["hours"], .01), np.maximum(f["crews"], 1), np.maximum(f["S"], 1)
    P = pool.max() + 1; m = np.full(P, np.nan); ordinary, busy = good & (s >= .7) & (s < 1.3), good & (s >= 1.5)
    for p in range(P):                                                                                                # the same pools as in br_dose.main
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0])
    z = busy & np.isfinite(m)[pool]; a, c, r = lg(S[z]), lg(C[z]), (we * lg(np.nan_to_num(m, nan=1.0)[pool]))[z]; cls = (ut[z], pool[z] * 60 + day[z] // 7); y = lg(H[z])
    se = lambda V, g: max(float(g @ v @ g) for v in V) ** .5; ci = lambda x, e, t=1.96: [float(x), float(x - t * e), float(x + t * e)]  # noqa: E731
    B, V = iv(y, [a, c], [a, r], w[z], pool[z], cls); e, U = iv(c, [a], [a], w[z], pool[z], cls); g, T = iv(y, [a], [a], w[z], pool[z], cls); b, k, eps, beta = B[0], -B[1], e[0], g[0]; assert abs(beta - (b - k * eps)) < 1e-8
    R = dict(tag=tag, days=int(z.sum()), pools=len(np.unique(pool[z])), utilities=len(np.unique(ut[z])), hours_on_size_at_equal_crews=ci(b, se(V, np.array([1, 0]))), hours_on_crews=ci(-k, se(V, np.array([0, 1]))), harder_work90=ci(b - k, se(V, np.array([1, 1])), 1.645), crews_on_size=ci(eps, se(U, np.array([1]))), hours_on_size=ci(beta, se(T, np.array([1]))), called_in=float(k * eps), size_minus_crews=float(beta - k))
    # interval of beta - c: resample companies and recompute everything
    rng = np.random.default_rng(1); n = np.unique(ut[z], return_inverse=True)[1]; N = n.max() + 1; dm = lambda v: v - (np.bincount(pool[z], w[z] * v, P) / np.maximum(np.bincount(pool[z], w[z], P), 1e-9))[pool[z]]; A, Q, Z, Y = map(dm, (a, c, r, y)); M = lambda u, v: np.bincount(n, w[z] * u * v, N); aa, aq, za, zq, ay, zy = M(A, A), M(A, Q), M(Z, A), M(Z, Q), M(A, Y), M(Z, Y); L = []  # noqa: E731
    for _ in range(2000):
        t = np.bincount(rng.integers(0, N, N), minlength=N).astype(float); x = np.linalg.solve([[t @ aa, t @ aq], [t @ za, t @ zq]], [t @ ay, t @ zy]); L.append((x.sum(), -x[1] * (t @ aq) / (t @ aa), (t @ ay) / (t @ aa) + x[1]))
    L = np.array(L); R["resampled 90%"] = {q: np.quantile(L[:, j], [.05, .95]).tolist() for j, q in enumerate(("harder work", "called in", "size minus crews"))}; print(json.dumps(R, indent=1))
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
