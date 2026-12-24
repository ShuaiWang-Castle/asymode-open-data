"""The waiting line: hours out per customer = tau + kappa x storm size. Crews x m divide the second part by m.

If repairs queue, a storm of size A costs W = tau A + kappa A^2 / m customer-hours (theory: square law). tau (repair) and kappa (queue) are read off past
storms repaired with today's crews; no crew data are used. Then, with the waiting share w = kappa A / (tau + kappa A),
    crews x m save w (1 - 1/m);    lines that avoid a share h of the damage save 1 - (1 - h)(1 - w h).
Checked in worlds drawn at random: crew level, share of crews tied to a county, outside help, service order, night shift and county sizes. Repairs are done
fault by fault by jobsim.py, which does not use the line. 120 past storms give the line; 100 other storms are repaired again under every plan.

size, two ways   forecast: damage seen or expected per crew pool; counts: the net number out at the pool's peak, hours counted from the peak on
control worlds   enough crews (nothing to gain from crews); harder repairs (repair time grows with the storm, crews never run out): here the line is wrong
                 by design, and only fault records can tell

rivals           seven forecasters trained on the same 120 storms (hourly, county by county), asked for crews by shrinking the storm, as "no effect", as "every
                 repair m times faster", or by the crew multiplier inside their load

usage: python line_worlds.py world <first seed> <last seed> | rivals <first> <last> | direct <first> <last> | control | read <first> <last> [name]
"""
from __future__ import annotations

import json
import sys

import numpy as np

import jobsim as J
from probe import RES
from whatif import H0, OUT, T

MS, HS, TS = (1.25, 1.5, 2.0), (.1, .2, .3, .4), (.25, .5, .75)
PLANS = [(1.0, 0.0)] + [(m, 0.0) for m in MS] + [(1.0, h) for h in HS] + [(1 + t, (1 - t) * H) for H in HS for t in TS]      # nothing; crews; lines; mixes of one budget
BUDGET = np.array([[4 + i, *(8 + 3 * i + np.arange(3)), 3] for i in range(4)])                                             # per H: all lines, three mixes, all crews
PAST, FUTURE = 120, 100
SIZE0 = .02                                                                                                                # share of customers hit at which `power` leaves the work as recorded


def draw(seed):
    g = np.random.default_rng([20261601, seed]); return dict(c=float(np.exp(g.uniform(np.log(.5), np.log(2)))), local=float(g.uniform(.2, 1)), aid=float(g.uniform(0, .6)), order=str(g.choice(["switch first", "largest first", "oldest first", "random"])), night=float(g.uniform(.2, 1)))


def simulate(seed, w, harder=0.0, power=0.0):
    """Hours after hour 12 per pool (share of customers x hours) for past storms and, under every plan, for future storms; sizes; the same from the peak on."""
    F = dict(np.load(J.BANK)); rng = np.random.default_rng([20261602, seed]); N, pool = J.region(rng); C = J.crews(N, pool, w["c"]); J.NIGHT = w["night"]; NP = np.bincount(pool, N); kw = dict(order=w["order"], local=w["local"], aid=w["aid"]); P = lambda o: np.stack([o[pool == q].sum(0) / NP[q] for q in range(J.POOLS)]); t = np.arange(J.HOURS + 1); A = dict(size=[], past=[], peak=[], past_peak=[], plans=[], plans_peak=[], size_future=[], peak_future=[], X=[], Y=[]); k = 0  # noqa: E731
    while len(A["past"]) + len(A["plans"]) < PAST + FUTURE:
        s = J.storm(N, pool, F, np.random.default_rng([20261603, seed, k])); k += 1
        if power: s = dict(s, **{q: s[q] * (s["n"].sum() / N.sum() / SIZE0) ** power for q in ("w1", "w2")})                # work per fault grows with the storm (worlds2.py)
        if harder: s = dict(s, w2=s["w2"] * (1 + harder * 100 * s["n"].sum() / N.sum()), w1=s["w1"] * (1 + harder * 100 * s["n"].sum() / N.sum()))
        out = J.repair(s, N, pool, C, **kw)["out"]; y = P(out)
        if (y[:, :H0 + 1].max(1) * NP).sum() / NP.sum() < .003: continue
        A["X"].append(s["x"].astype(np.float32)); A["Y"].append((out / N[:, None]).astype(np.float32))
        e = np.exp(s["x"]); d = np.maximum(out[:, :H0 + 1].max(1), e[:, :H0].sum(1) * N) + e[:, H0:H0 + T].sum(1) * N; size = np.array([d[pool == q].sum() / NP[q] for q in range(J.POOLS)]); pk = np.maximum(y.argmax(1), H0); top = y[np.arange(J.POOLS), pk]; cut = lambda v: v[:, H0 + 1:H0 + T + 1].sum(1); aft = lambda v: np.where(t[None] >= pk[:, None], v, 0).sum(1)  # noqa: E731, B023
        if len(A["past"]) < PAST: A["size"].append(size); A["past"].append(cut(y)); A["peak"].append(top); A["past_peak"].append(aft(y))
        else:
            Y = [y] + [P(J.repair(s, N, pool, C, harden=np.full(len(N), h) if h else None, m=m, **kw)["out"]) for m, h in PLANS[1:]]; A["plans"].append([cut(v) for v in Y]); A["plans_peak"].append([aft(v) for v in Y[:4]]); A["size_future"].append(size); A["peak_future"].append(top)
    return {k_: np.array(v) for k_, v in A.items()} | dict(NP=NP, N=N, pool=pool)


def world(a, b):
    for seed in range(int(a), int(b) + 1): np.savez_compressed(OUT / f"line_{seed}.npz", **simulate(seed, draw(seed)), **{f"w_{k}": v for k, v in draw(seed).items()}); print(seed, draw(seed)["order"], flush=True)


def control():
    base = dict(c=1.0, local=.8, aid=0.0, order="switch first", night=1.0)
    for i, (nm, w, h) in enumerate((("enough crews", base | dict(c=30.0), 0.0), ("harder repairs", base | dict(c=30.0), .1))): np.savez(OUT / f"line_control{i}.npz", **simulate(900 + i, w, h)); print(nm, flush=True)


def line(size, hours, weight):
    """tau, kappa >= 0 by Poisson pseudo-likelihood on total customer-hours (a storm counts by its hours)."""
    from scipy.optimize import minimize
    ok = size > 1e-5; a, y, w = size[ok], hours[ok], weight[ok]; f = lambda v: float((w * (a * np.exp(v[0]) * (1 + a * np.exp(v[1])) - y * np.log(a * np.exp(v[0]) * (1 + a * np.exp(v[1]))))).sum() / (w * y).sum()); r = min((minimize(f, [np.log((w * y).sum() / (w * a).sum()) - .5, s], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10, maxiter=2000)) for s in (0, 3, 6)), key=lambda r: r.fun).x; return float(np.exp(r[0])), float(np.exp(r[0] + r[1]))  # noqa: E731


def predict(tau, kap, size, m, h=0.0): return tau * (1 - h) * size + kap * ((1 - h) * size) ** 2 / m


def evaluate(Z):
    NP = Z["NP"]; wt = np.broadcast_to(NP, Z["past"].shape); out = {}; tot = lambda v: (v * NP).sum()  # noqa: E731
    tau, kap = line(Z["size"].ravel(), Z["past"].ravel(), wt.ravel()); W = np.array([tot(Z["plans"][:, i]) for i in range(len(PLANS))]); V = np.array([tot(predict(tau, kap, Z["size_future"], m, h)) for m, h in PLANS]); L = np.array([tot(predict(tau, kap, Z["size"], m, h)) for m, h in PLANS]); f = lambda v: 100 * (1 - v[1:8] / v[0])  # noqa: E731
    out["forecast"] = dict(tau=tau, kappa=kap, true=f(W).tolist(), line=f(V).tolist())
    s = lambda v: 100 * (1 - (v[:, 1:4] * NP).sum(2) / (v[:, :1] * NP).sum(2)); ps = np.stack([predict(tau, kap, Z["size_future"], m, h) for m, h in PLANS[:4]], 1); u = (Z["plans"][:, 0] * NP).sum(1); out["forecast"]["per_storm"] = float((np.abs(s(ps) - s(Z["plans"])).mean(1) * u).sum() / u.sum())  # noqa: E731
    t2, k2 = line(Z["peak"].ravel(), Z["past_peak"].ravel(), wt.ravel()); W2 = np.array([tot(Z["plans_peak"][:, i]) for i in range(4)]); V2 = np.array([tot(predict(t2, k2, Z["peak_future"], m)) for m, _ in PLANS[:4]]); out["counts"] = dict(tau=t2, kappa=k2, true=(100 * (1 - W2[1:] / W2[0])).tolist(), line=(100 * (1 - V2[1:] / V2[0])).tolist())
    B = W[BUDGET]; best, pick = B.min(1), {"line": L[BUDGET].argmin(1), "all lines": np.zeros(4, int), "all crews": np.full(4, 4), "half and half": np.full(4, 2), "every repair m times faster": np.array([[(1 - h) / m for m, h in np.array(PLANS)[r]] for r in BUDGET]).argmin(1)}; out["budget"] = {k: dict(choice=v.tolist(), missed=(100 * (B[np.arange(4), v] - best) / (W[0] - best)).tolist()) for k, v in pick.items()}
    return out


WAYS = ("shrunk", "no effect", "faster", "inside the load")
KINDS = ("none-w", "own-w", "contagion", "frozen-w", "shared-w")


def rivals(a, b, steps=300):
    """Season totals over the future storms (plans 0-7) and over the past storms (all plans), [way, plan], per forecaster."""
    import torch
    import whatif as Q
    from whatif_confirm import limit, shrink
    torch.set_num_threads(1)
    for seed in range(int(a), int(b) + 1):
        Z = np.load(OUT / f"line_{seed}.npz"); N, pool = Z["N"], Z["pool"]; W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); inp = lambda i: Q.inputs(dict(X=Z["X"], Y=Z["Y"]), i[None], N, pool); B0, T0 = inp(np.arange(PAST)), inp(np.arange(PAST, PAST + FUTURE)); out = {}  # noqa: B023, E731
        for kind in KINDS:
            k, B = limit(kind, B0); P = {q: v[:1].detach().clone().requires_grad_() for q, v in Q.init(k, 12, 3).items()}; opt = torch.optim.Adam(P.values(), lr=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, .003)
            for _ in range(steps): loss = (Q.roll(k, P, B, W) - B["y"]).abs().mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            with torch.no_grad():
                tot = lambda B, sc, **kw: float((Q.roll(k, P, limit(kind, shrink(B, sc))[1], W, **kw)[0].sum((0, -1)).numpy() * N).sum())  # noqa: B023, E731
                for nm, B_, pl in (("future", T0, PLANS[:8]), ("past", B0, PLANS)): out[f"{kind}|{nm}"] = np.array([[m * tot(B_, (1 - h) / m) for m, h in pl], [tot(B_, 1 - h) for m, h in pl], [tot(B_, 1 - h, faster=m) for m, h in pl], [tot(B_, 1 - h, m=m) if k in ("own", "frozen", "shared") else np.nan for m, h in pl]])
        np.savez(OUT / f"line_rivals_{seed}.npz", **out); print(seed, "rivals", flush=True)


def direct(a, b):
    import lightgbm as lgb
    from whatif import around
    for seed in range(int(a), int(b) + 1):
        Z = np.load(OUT / f"line_{seed}.npz"); N, pool = Z["N"], Z["pool"]; W = around(N, pool); y = Z["Y"][..., H0 + 1:H0 + T + 1].sum(-1).astype(float); e = np.exp(Z["X"].astype(float)); V = np.stack([Z["Y"][..., H0], Z["Y"][..., :H0 + 1].max(-1), e[..., :H0].sum(-1), e[..., H0:H0 + T].sum(-1)], -1).astype(float); out = {}
        def feat(v): return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", W, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", W, v[..., 1:2] + v[..., 3:4])], -1).reshape(-1, 10) + 1e-5)  # noqa: B023
        F, g = feat(V[:PAST]), np.log(y[:PAST].ravel() + 1e-5); b_ = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], g, rcond=None)[0]; G = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=0), lgb.Dataset(F, g), 200)
        f = {"loglinear": lambda q, sc: float((np.exp(np.c_[np.ones(len(q) * len(N)), feat(V[q] * sc)[:, [8, 9, 0]]] @ b_).reshape(len(q), -1) @ N).sum()), "boost": lambda q, sc: float((np.exp(G.predict(feat(V[q] * sc), num_threads=1)).reshape(len(q), -1) @ N).sum())}  # noqa: B023
        for kind, h_ in f.items():
            for nm, q, pl in (("future", np.arange(PAST, PAST + FUTURE), PLANS[:8]), ("past", np.arange(PAST), PLANS)): out[f"{kind}|{nm}"] = np.array([[m * h_(q, (1 - h) / m) for m, h in pl], [h_(q, 1 - h) for m, h in pl], [h_(q, 1 - h) / m for m, h in pl], [np.nan] * len(pl)])
        np.savez(OUT / f"line_direct_{seed}.npz", **out); print(seed, "direct", flush=True)


def rival_errors(seeds, R):
    """[world, forecaster x way]: mean error of the season's crew savings, and the share of the budget's possible saving that is missed."""
    nm, E, M = [], [], []
    for s in seeds:
        Z = np.load(OUT / f"line_{s}.npz"); r = R[str(s)]; T3 = np.array(r["forecast"]["true"][:3]); W = np.array([(Z["plans"][:, i] * Z["NP"]).sum() for i in range(len(PLANS))]); B = W[BUDGET]; best = B.min(1); D = {**np.load(OUT / f"line_rivals_{s}.npz"), **np.load(OUT / f"line_direct_{s}.npz")}; e, m_ = [], []; nm = []
        for k in (*KINDS, "loglinear", "boost"):
            for i, way in enumerate(WAYS):
                f, p = D[f"{k}|future"][i], D[f"{k}|past"][i]
                if not np.isfinite(f).all(): continue
                nm.append(f"{k}, {way}"); e.append(np.abs(100 * (1 - f[1:4] / f[0]) - T3).mean()); c = p[BUDGET].argmin(1); m_.append((100 * (B[np.arange(4), c] - best) / (W[0] - best)).mean())
        E.append(e); M.append(m_)
    return nm, np.array(E), np.array(M)


def read(a, b, name=None):
    R = {}; Zs = [(str(s), OUT / f"line_{s}.npz") for s in range(int(a), int(b) + 1)]
    for s, p in Zs: R[s] = evaluate(dict(np.load(p))) | dict(world={k: (v if isinstance(v, str) else round(v, 2)) for k, v in draw(int(s)).items()})
    g = lambda v: "/".join(f"{x:.0f}" for x in v)  # noqa: E731
    for s, r in R.items(): x, y = r["forecast"], r["counts"]; print(f"{s:>4s} {r['world']['order']:13s} crews {r['world']['c']:.1f} local {r['world']['local']:.1f} help {r['world']['aid']:.1f} night {r['world']['night']:.1f} | true {g(x['true'][:3])} line {g(x['line'][:3])} | lines 10-40% true {g(x['true'][3:])} line {g(x['line'][3:])} | per storm {x['per_storm']:.1f} | counts only: true {g(y['true'])} line {g(y['line'])}")
    E = np.array([np.abs(np.array(r["forecast"]["line"][:3]) - r["forecast"]["true"][:3]).mean() for r in R.values()]); Sg = np.array([(np.array(r["counts"]["line"]) - r["counts"]["true"]).mean() for r in R.values()]); Hd = np.array([np.abs(np.array(r["forecast"]["line"][3:]) - r["forecast"]["true"][3:]).mean() for r in R.values()]); ci = lambda v: [round(float(v.mean()), 2), *[round(float(q), 2) for q in np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975])]]  # noqa: E731
    M = {k: np.array([np.mean(r["budget"][k]["missed"]) for r in R.values()]) for k in next(iter(R.values()))["budget"]}; S = dict(crews_season_error=ci(E), lines_season_error=ci(Hd), per_storm_error=ci(np.array([r["forecast"]["per_storm"] for r in R.values()])), counts_signed_error=ci(Sg), counts_largest_overstatement=round(float(Sg.max()), 1), budget_missed={k: ci(v) for k, v in M.items()}, budget_line_minus={k: ci(M["line"] - v) for k, v in M.items() if k != "line"}); print(json.dumps(S, indent=1))
    if all((OUT / f"line_rivals_{q}.npz").exists() and (OUT / f"line_direct_{q}.npz").exists() for q in R):
        nm, Er, Mr = rival_errors(list(R), R); o = np.argsort(Er.mean(0)); S["rivals"] = {nm[j]: dict(season_error=ci(Er[:, j]), line_minus=ci(E - Er[:, j]), budget_missed=ci(Mr[:, j]), budget_line_minus=ci(M["line"] - Mr[:, j])) for j in o}
        print("\nforecaster and way of asking: season error of the crew savings; line minus it; budget: share of the possible saving missed; line minus it"); f3 = lambda v: f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"  # noqa: E731
        for k, v in S["rivals"].items(): print(f"   {k:28s} {v['season_error'][0]:5.1f} | {f3(v['line_minus']):22s} | {v['budget_missed'][0]:5.1f}% | {f3(v['budget_line_minus'])}")
    for i, nm in enumerate(("enough crews", "harder repairs")):
        p = OUT / f"line_control{i}.npz"
        if p.exists(): c = evaluate(dict(np.load(p))); R[nm] = c; print(f"control, {nm}: true {g(c['forecast']['true'][:3])} line {g(c['forecast']['line'][:3])}")
    if name: (RES / f"{name}.json").write_text(json.dumps(dict(summary=S, worlds=R), indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]; {"world": world, "rivals": rivals, "direct": direct, "control": control, "read": read}[a[0]](*a[1:])
