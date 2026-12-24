"""When every crew has work, do repairs follow the crews or the pile? (notes/CREW_CEILING_SCOPE_20261224_ZH.md)

  python br_ceiling.py build <year tag>   hourly series of every crew pool: open faults at the start of the hour, repairs and new faults in it, crews seen before it
  python br_ceiling.py read <year tag>    elasticities and curves -> results/v1/info_ceiling/br_ceiling_<year>.json

Pools and repairs are those of br_panel.py. Hours 08:00 to 18:00, from 15 January to the end of the records or 5 December, pools with at
least three crews in the hour. Crews of an hour: distinct vehicles on the road or at work at some time in the twelve hours BEFORE it, so
no repair of the hour itself is counted. Model: repairs in the hour ~ Poisson(pool x hour of the day, crews^a, open faults^b) on hours with at
least four open faults per crew. A ceiling set by the crews says a = 1, b = 0; a pace per fault says a = 0, b = 1; the exchange of crews for
storm size needs a + b = 1. Intervals: resampled companies."""
import json, sys
from datetime import date
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import br_panel as B

RES = Path(__file__).resolve().parents[1] / "results/v1/info_ceiling"; KEYS = "open repaired before after busy new".split(); EDGES = np.array([0, .25, .5, 1, 1.5, 2, 3, 4, 6, 9, 14, np.inf]); FIRST, LAST, H0, H1 = 14, 339, 8, 18


def series(a, l, e, v, T, tk):
    """a known, l left, e ended (minutes); v vehicle; tk hours"""
    s = lambda x: np.searchsorted(np.sort(x), tk * 60.0, "right"); V = int(v.max()) + 1; A = np.zeros((V, T), bool); h0, h1 = np.clip(l // 60, 0, T - 1).astype(int), np.clip(e // 60, 0, T - 1).astype(int)
    for w in range(48): g = h0 + w <= h1; A[v[g], (h0 + w)[g]] = True
    c = np.concatenate([np.zeros((V, 1), np.int32), np.cumsum(A, 1, dtype=np.int32)], 1); q = lambda x: np.bincount(np.clip(x // 60, 0, T).astype(int), minlength=T + 1)[tk]
    return np.stack([s(a) - s(e), q(e), (c[:, tk] > c[:, np.maximum(tk - 12, 0)]).sum(0), (c[:, np.minimum(tk + 12, T)] > c[:, tk]).sum(0), A[:, tk].sum(0), q(a)]).astype(np.int32)


def build(tag):
    y = int(tag[3:7]); N = (date(y + 1, 1, 1) - date(y, 1, 1)).days; T = N * 24; t = np.arange(T); tk = t[(t % 24 >= H0) & (t % 24 < H1) & (t // 24 >= FIRST) & (t // 24 <= LAST)]; info = json.load(open(B.DATA / tag / "pools.json")); out = []
    for i in sorted({p["index"] for p in info}):
        Q = B.repairs(dict(np.load(B.DATA / tag / f"{i:03d}.npz")), T); lab = B.pools(Q["s"], Q["v"])
        for p in range(lab.max() + 1):
            z = lab == p
            if z.sum() < B.LEAST: continue
            k = info[len(out)]; assert (k["index"], k["pool"], k["repairs"]) == (i, p, int(z.sum())), "the pools of br_panel.py"
            out.append(series(Q["a"][z], Q["l"][z], Q["e"][z], np.unique(Q["v"][z], return_inverse=True)[1], T, tk))
    np.savez(B.DATA / tag / "ceiling.npz", x=np.stack(out), hour=tk); print(tag, len(out), "pools,", len(tk), "hours each")


def terms(y, Z, g, c, b, n, C):
    """Poisson regression with one free constant per group, profiled out: gradient and information at b, by company (a group lies in one company)"""
    e = np.exp(np.clip(Z @ b, -20, 20)); m = np.bincount(g, e, n); mu = (np.bincount(g, y, n) / np.maximum(m, 1e-12))[g] * e; D = Z - (np.stack([np.bincount(g, mu * z, n) for z in Z.T], 1) / np.maximum(np.bincount(g, mu, n), 1e-12)[:, None])[g]; k = Z.shape[1]
    return np.stack([np.bincount(c, D[:, i] * (y - mu), C) for i in range(k)], 1), np.stack([np.bincount(c, D[:, i] * D[:, j] * mu, C) for i in range(k) for j in range(k)], 1).reshape(C, k, k)


def poisson(y, Z, g, c, C, weights):
    """estimate with every company once, and with every row of weights (Newton; the resamples start from the estimate)"""
    n = g.max() + 1; step = lambda s, I, w: np.linalg.solve(np.tensordot(w, I, 1) + 1e-9 * np.eye(Z.shape[1]), w @ s); b = np.zeros(Z.shape[1]); one = np.ones(C)
    for _ in range(25):
        s, I = terms(y, Z, g, c, b, n, C); d = step(s, I, one); b = b + d
        if np.abs(d).max() < 1e-8: break
    s0, I0 = terms(y, Z, g, c, b, n, C); S = []
    for w in weights:
        q = b + step(s0, I0, w)
        for _ in range(2): q = q + step(*terms(y, Z, g, c, q, n, C), w)
        S.append(q)
    return b, np.array(S)


def read(tag, draws=1000):
    y = int(tag[3:7]); info = json.load(open(B.DATA / tag / "pools.json")); z = np.load(B.DATA / tag / "ceiling.npz"); X = dict(zip(KEYS, z["x"].astype(float).transpose(1, 0, 2))); tk = z["hour"]; day, h = tk // 24, tk % 24; P = len(info); U, ut = np.unique([p["utility"] for p in info], return_inverse=True)
    last = np.array([p["last"] for p in info]); inside = day[None] < np.minimum(LAST + 1, last - 2)[:, None]; gid = np.arange(P)[:, None] * 24 + h[None]; op = X["open"]; rng = np.random.default_rng(1); R = dict(year=y, pools=P, companies=len(U)); W = [np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)).astype(float) for _ in range(draws)]

    def elastic(what, crews, lo, hi, n=300):
        c = X[crews]; x = op / np.maximum(c, 1); m = inside & (c >= 3) & (op > 0) & (x >= lo) & (x < hi); i, _ = np.nonzero(m); g = np.unique(gid[m] if gid.shape == m.shape else np.broadcast_to(gid, m.shape)[m], return_inverse=True)[1]; Z = np.stack([np.log(c[m]), np.log(op[m])], 1); Y = X[what][m]
        f = lambda b: np.stack([b[..., 0], b[..., 1], b[..., 0] + b[..., 1], b[..., 0] - b[..., 1]], -1); b, S = poisson(Y, Z, g, ut[i], len(U), W[:n]); b, S = f(b), f(S); Q = np.quantile(S, [.025, .05, .95, .975], axis=0)
        return dict(hours=int(m.sum()), pools=int(len(np.unique(i))), companies=int(len(np.unique(ut[i]))), events=int(Y.sum()), **{k: [float(b[j]), *map(float, Q[:, j])] for j, k in enumerate(("crews", "open", "sum", "crews_minus_open"))})

    def curve(what, crews="before", n=300):
        """per crew and hour, by open faults per crew; pool and hour effects; the bin from 1 to 1.5 is one"""
        c = X[crews]; x = op / np.maximum(c, 1); m = inside & (c >= 3) & (op > 0); K = len(EDGES) - 1; b = np.digitize(x[m], EDGES) - 1; i = np.nonzero(m)[0]; j = np.broadcast_to(gid, m.shape)[m] * K + b; s = lambda v: np.bincount(j, v, P * 24 * K).reshape(P * 24, K); Y, O = s(X[what][m]), s(c[m]); co = np.repeat(ut, 24)

        def ipf(w, f, it):
            w = w[co]; y1, yk = Y.sum(1) * w, (Y * w[:, None]).sum(0)
            for _ in range(it): a = y1 / np.maximum(O @ f, 1e-9); f = yk / np.maximum(a @ O, 1e-9); f = f / f[3]
            return f
        f = ipf(np.ones(len(U)), np.ones(K), 300); S = np.stack([ipf(w, f, 25) for w in W[:n]]); return dict(per_crew=[float(np.average(x[m][b == k], weights=c[m][b == k])) if (b == k).any() else None for k in range(K)], rate=[[float(f[k]), *map(float, np.quantile(S[:, k], [.025, .975]))] for k in range(K)], crew_hours=O.sum(0).tolist(), hours=np.bincount(b, minlength=K).tolist())

    R["main"] = elastic("repaired", "before", 4, np.inf, draws); s, d = R["main"]["sum"], R["main"]["crews_minus_open"]; R["verdict"] = dict(sum90_within_015=bool(s[2] > .85 and s[3] < 1.15), difference95_over_05=bool(d[1] > .5)); R["verdict"]["passed"] = all(R["verdict"].values())
    show = lambda k, r: print("%-44s hours %7d pools %3d | crews %.2f [%.2f, %.2f] | open %.2f [%.2f, %.2f] | sum %.2f [%.2f, %.2f] | difference %.2f, from %.2f" % (k, r["hours"], r["pools"], r["crews"][0], *r["crews"][2:4], r["open"][0], *r["open"][2:4], r["sum"][0], *r["sum"][2:4], r["crews_minus_open"][0], r["crews_minus_open"][1]), flush=True); show("MAIN repairs, 4+ open per crew", R["main"]); print(R["verdict"], flush=True)
    R["report"] = {}
    for k, a in {"3+": ("repaired", "before", 3, np.inf), "2-4": ("repaired", "before", 2, 4), "1-2": ("repaired", "before", 1, 2), "crews counted after, 4+": ("repaired", "after", 4, np.inf), "crews at work now, 4+": ("repaired", "busy", 4, np.inf), "new faults, 4+": ("new", "before", 4, np.inf)}.items(): R["report"][k] = elastic(*a); show(k, R["report"][k])
    R["curve"] = {k: curve(k) for k in ("repaired", "new")}; print("open per crew", np.round([v or 0 for v in R["curve"]["repaired"]["per_crew"]], 2).tolist())
    for k in ("repaired", "new"): print(k, [round(v[0], 2) for v in R["curve"][k]["rate"]])
    (RES / f"br_ceiling_{y}.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"build": build, "read": read}[sys.argv[1]](sys.argv[2])
