"""The three asymmetries, measured in recorded flows: hourly new faults and repairs of the Brazilian crew pools (info_ceiling/br_panel.py).

    python br_asym.py <year tag> [out.json]

Weather force: expected new faults per hour from the weather alone (gradient boosting, Poisson, out of fold by weeks; nothing about past or
open faults enters), over the pool's mean of the month. Two Poisson models with the same terms: hourly count = pool x month x hour of the
day (weekday, weekend) x class of open faults x class of weather force. Open faults: at the start of the hour, over the median of the same
pool, month and hour of the day.
  whom    flow against open faults, weather held fixed; for new faults also in calm hours only (force at most 1.3 for 12 hours)
  what    flow against weather force, open faults held fixed
Registered reading (notes/TWO_FLOWS_SCOPE_20261224_ZH.md), T2: all hours with a weather force of at least 2 against force 0.7 to 1.3, open faults held
fixed: 90% interval of the factor of repairs inside [0.9, 1.1], and 95% interval of the factor of new faults above 1.25.
Intervals: bootstrap over utility x week, given the pool, month and hour factors."""
import json, sys
from pathlib import Path
import numpy as np

import br_flows as F

OPEN = np.array([0, .5, .75, 1.25, 2, 3, 5, 8, 1e9]); FORCE = np.array([0, .7, 1.3, 2, 3, 5, 1e9]); SEVERE = 2.0


def force(D, tag, folds=4):
    """expected new faults over the month's mean, from weather and clock only"""
    c = F.DATA / tag / "force.npy"
    if c.exists(): return np.load(c)
    import lightgbm as lgb
    P, T, K = D["w"].shape; roll = lambda x, k: F.roll(x, k, np.max); X = np.concatenate([D["w"], np.stack([roll(D["w"][..., 0], 12), roll(D["w"][..., 0], 24), roll(D["w"][..., 3], 6)], -1), np.broadcast_to(D["hr"][None, :, :4], (P, T, 4))], -1).reshape(P * T, -1).astype(np.float32); mo = np.minimum(np.arange(T) // 24 * 12 // (T // 24), 11)
    mean = np.stack([D["N"][:, mo == m].mean(1) for m in range(12)], 1)[:, mo]; y = (D["N"] * D["s"][:, None]).reshape(-1); off = np.log(np.maximum(mean * D["s"][:, None], .02)).reshape(-1); wk = np.tile(np.arange(T) // 168 % folds, P); rng = np.random.default_rng(0); out = np.zeros(P * T, np.float32)
    for k in range(folds):
        tr = np.flatnonzero((wk != k) & (rng.random(P * T) < .3)); b = lgb.train(dict(objective="poisson", learning_rate=.08, num_leaves=31, min_child_samples=300, feature_fraction=.7, num_threads=2, verbose=-1), lgb.Dataset(X[tr], y[tr], init_score=off[tr]), 200); te = np.flatnonzero(wk == k); out[te] = np.exp(b.predict(X[te], raw_score=True, num_threads=2)); print("fold", k, flush=True)
    out = out.reshape(P, T); np.save(c, out); return out


def ipf(y, G, w=None, it=40):
    """Poisson model with multiplicative factors: exact maximum by proportional fitting"""
    m = [np.ones(g.max() + 1) for g in G]; mu = np.full(len(y), max(y.mean(), 1e-9))
    for _ in range(it):
        for j, g in enumerate(G): r = np.bincount(g, y, len(m[j])) / np.maximum(np.bincount(g, mu, len(m[j])), 1e-9); m[j] *= r; mu *= r[g]
    return m, mu


def curve(y, G, j, ref, cl, lv=(.025, .975), B=300):
    """factor j relative to its reference class, with cluster bootstrap given the other factors"""
    m, mu = ipf(y, G); g = G[j]; K = len(m[j]); C = cl.max() + 1; a, b = (np.bincount(cl * K + g, x, C * K).reshape(C, K) for x in (y, mu / m[j][g])); e = a.sum(0) / np.maximum(b.sum(0), 1e-9); w = np.random.default_rng(0).multinomial(C, np.full(C, 1 / C), B); s = (w @ a) / np.maximum(w @ b, 1e-9); s, e = s / s[:, [ref]], e / e[ref]; return np.stack([e, *np.quantile(s, lv, 0)], 1)


def main(tag, out=None):
    D = F.load(tag); P, T, _ = D["w"].shape; v = force(D, tag); s = D["s"][:, None]; N, C, B = D["N"] * s, D["C"] * s, D["B"] * s; mo = np.minimum(np.arange(T) // 24 * 12 // (T // 24), 11); hd = np.arange(T) % 24; we = D["cal"].any(1); st = np.concatenate([np.zeros((P, 1)), B[:, :-1]], 1); med = np.zeros((P, T))
    for m in range(12):
        for h in range(24): z = (mo == m) & (hd == h); med[:, z] = np.median(st[:, z], 1, keepdims=True)
    b = np.maximum(st, .5) / np.maximum(med, .5); keep = np.zeros((P, T), bool); keep[:, F.START * 24:(T // 24 - 5) * 24] = True; keep &= med >= 1; i = np.flatnonzero(keep.reshape(-1)); r = lambda x: np.broadcast_to(x, (P, T)).reshape(-1)[i]
    ob, fo = np.digitize(b, OPEN[1:-1]).reshape(-1)[i], np.digitize(v, FORCE[1:-1]).reshape(-1)[i]; pm = r(np.arange(P)[:, None] * 12 + mo[None]); hw = r((hd + 24 * we)[None]); cl = r(D["utility"][:, None] * 60 + np.arange(T)[None] // 168); cl = np.unique(cl, return_inverse=True)[1]; pm = np.unique(pm, return_inverse=True)[1]; n, c = N.reshape(-1)[i], C.reshape(-1)[i]; lb = np.log(b.reshape(-1)[i]); at = lambda z: [float(np.exp(lb[z & (ob == k)].mean())) if (z & (ob == k)).any() else None for k in range(len(OPEN) - 1)]
    R = dict(tag=tag, pools=P, hours=len(i), new=float(n.sum()), repairs=float(c.sum()), open_at=at(np.ones(len(i), bool)), force_at=[float(np.average(v.reshape(-1)[i][fo == k])) for k in range(len(FORCE) - 1)]); al = (pm, hw, ob, fo); say = lambda q, x: print("  %-34s" % q, "  ".join("%.2f [%.2f, %.2f]" % tuple(k) for k in x), flush=True)
    print(tag, P, "pools", len(i), "hours; open faults at", np.round(R["open_at"], 2), "force at", np.round(R["force_at"], 2))
    for q, y in (("new", n), ("repairs", c)): R[q + "_open"] = curve(y, al, 2, 2, cl).tolist(); say(q + " | open faults", R[q + "_open"]); R[q + "_force"] = curve(y, al, 3, 1, cl).tolist(); say(q + " | weather force", R[q + "_force"])
    calm = (F.roll(v, 12, np.max) <= 1.3).reshape(-1)[i]; u = lambda x: np.unique(x[calm], return_inverse=True)[1]; R["calm_hours"] = int(calm.sum()); R["calm_open_at"] = at(calm)
    for q, y in (("new", n), ("repairs", c)): R[q + "_open_calm"] = curve(y[calm], (u(pm), u(hw), ob[calm]), 2, 2, u(cl)).tolist(); say(q + " | open faults, calm hours", R[q + "_open_calm"])
    sv = np.digitize(v, [.7, 1.3, SEVERE]).reshape(-1)[i]; t = {q: curve(y, (pm, hw, ob, sv), 3, 1, cl, lv)[3].tolist() for q, y, lv in (("new", n, (.025, .975)), ("repairs", c, (.05, .95)))}; R["T2"] = dict(**t, passed=bool(t["repairs"][1] > .9 and t["repairs"][2] < 1.1 and t["new"][1] > 1.25), severe_hours=int((sv == 3).sum())); print("T2 severe hours: new faults x %.2f [%.2f, %.2f], repairs x %.2f [%.2f, %.2f] (90%%)" % (*t["new"], *t["repairs"]), "PASSED" if R["T2"]["passed"] else "NOT passed")
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")
    return R


if __name__ == "__main__":
    main(*sys.argv[1:])
