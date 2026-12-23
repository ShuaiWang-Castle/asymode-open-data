"""Does a better forecast give a better price of crews? (exploratory; notes/WAITING_LINE_SCOPE_20261223_ZH.md, addition 3)

The 20 random worlds of line_worlds.py. Every forecaster is trained on the same 120 storms and judged on the same 100 later storms, twice:
  forecast   customer-hours per crew pool and storm under today's crews: sum of absolute errors / sum of the truth
  crews      the season's savings for 1.25, 1.5 and 2 times the crews, asked as a smaller storm: mean absolute error in points
  smaller    the season's customer-hours if every storm were 20% smaller: absolute error in points of the season's total
Forecasters: the seven of line_worlds.py (refitted with the same seeds; season totals must agree with the stored ones) and two standard networks added
here: a recurrent network per county (gru) and the same with messages between the counties of a pool (graph gru).
Reading fixed before the run: rank correlation, within a world, between forecast error and crew error over the nine forecasters, mean over worlds.

usage: python line_skill.py ode <first> <last> | nets <first> <last> | direct <first> <last> | read <first> <last> [name]
"""
from __future__ import annotations

import json
import sys

import numpy as np

import jobsim as J
import line_worlds as L
from probe import RES
from whatif import H0, OUT, T

ASK = (1.0, 1 / 1.25, 1 / 1.5, 1 / 2.0)                                                 # today's storm, and the storm shrunk to 1/m
NETS = dict(steps=900, batch=16, hidden=24, lr=.01)


def pools(p, N, pool): return np.stack([(p * N)[..., pool == q].sum(-1) for q in range(J.POOLS)], -1)      # [storm, county] share-hours -> [storm, pool] customer-hours


def ode(a, b, steps=300):
    import torch
    import whatif as Q
    from whatif_confirm import limit, shrink
    torch.set_num_threads(1)
    for seed in range(int(a), int(b) + 1):
        Z = np.load(OUT / f"line_{seed}.npz"); N, pool = Z["N"], Z["pool"]; W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); inp = lambda i: Q.inputs(dict(X=Z["X"], Y=Z["Y"]), i[None], N, pool); B0, T0 = inp(np.arange(L.PAST)), inp(np.arange(L.PAST, L.PAST + L.FUTURE)); out = {}  # noqa: B023, E731
        for kind in L.KINDS:
            k, B = limit(kind, B0); P = {q: v[:1].detach().clone().requires_grad_() for q, v in Q.init(k, 12, 3).items()}; opt = torch.optim.Adam(P.values(), lr=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, .003)
            for _ in range(steps): loss = (Q.roll(k, P, B, W) - B["y"]).abs().mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            with torch.no_grad(): out[kind] = np.stack([pools(Q.roll(k, P, limit(kind, shrink(T0, s))[1], W)[0].sum(-1).numpy(), N, pool) for s in ASK])
            old = np.load(OUT / f"line_rivals_{seed}.npz")[f"{kind}|future"][0]; new = np.array([m * out[kind][i].sum() for i, m in enumerate((1.0, *L.MS))]); assert np.allclose(new, old[:4], rtol=2e-3), (seed, kind, new, old[:4])
        np.savez(OUT / f"skill_ode_{seed}.npz", **out); print(seed, "ode", flush=True)


def nets(a, b):
    """gru: per county, hourly inputs (log damage rate, storm maximum, clock) and the state at the origin. graph gru: a second layer reads the customers-weighted mean
    of the first layer over the other counties of the pool. Output: share out per hour."""
    import torch
    import whatif as Q
    from whatif_confirm import shrink
    torch.set_num_threads(1); H = NETS["hidden"]
    class Net(torch.nn.Module):
        def __init__(s, graph): super().__init__(); s.graph = graph; s.g1 = torch.nn.GRU(6, H, batch_first=True); s.g2 = torch.nn.GRU(2 * H + 6, H, batch_first=True) if graph else None; s.out = torch.nn.Linear(H, 1); torch.nn.init.constant_(s.out.bias, -4.0)
        def forward(s, B, W):
            z = torch.cat([B["z"], (torch.log(B["p0"] + 1e-4)[..., None, None] / 3).expand(*B["z"].shape[:-1], 1), (torch.log(B["D0"] + 1e-4)[..., None, None] / 3).expand(*B["z"].shape[:-1], 1)], -1)[0]; S, I, T_, C = z.shape; h = s.g1(z.reshape(S * I, T_, C))[0]
            if s.graph: m = torch.einsum("ij,sjth->sith", W, h.view(S, I, T_, -1)).reshape(S * I, T_, -1); h = s.g2(torch.cat([h, m, z.reshape(S * I, T_, C)], -1))[0]
            return (1 - torch.exp(-torch.exp(torch.clamp(s.out(h)[..., 0], -14, 2)))).view(1, S, I, T_)
    for seed in range(int(a), int(b) + 1):
        Z = np.load(OUT / f"line_{seed}.npz"); N, pool = Z["N"], Z["pool"]; W = torch.as_tensor(Q.around(N, pool), dtype=torch.float32); inp = lambda i: Q.inputs(dict(X=Z["X"], Y=Z["Y"]), i[None], N, pool); A0, T0 = inp(np.arange(L.PAST)), inp(np.arange(L.PAST, L.PAST + L.FUTURE)); out = {}  # noqa: B023, E731
        for name, graph in (("gru", False), ("graph gru", True)):
            torch.manual_seed(3); f = Net(graph); opt = torch.optim.Adam(f.parameters(), lr=NETS["lr"]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, NETS["steps"], NETS["lr"] / 20); g = np.random.default_rng([seed, 7])
            for _ in range(NETS["steps"]): i = torch.as_tensor(g.choice(L.PAST, NETS["batch"], False)); B = {q: v[:, i] for q, v in A0.items()}; loss = (f(B, W) - B["y"]).abs().mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0); opt.step(); sch.step()
            with torch.no_grad(): out[name] = np.stack([pools(f(shrink(T0, s), W)[0].sum(-1).numpy(), N, pool) for s in ASK])
        np.savez(OUT / f"skill_nets_{seed}.npz", **out); print(seed, "nets", flush=True)


def direct(a, b):
    import lightgbm as lgb
    from whatif import around
    for seed in range(int(a), int(b) + 1):
        Z = np.load(OUT / f"line_{seed}.npz"); N, pool = Z["N"], Z["pool"]; W = around(N, pool); y = Z["Y"][..., H0 + 1:H0 + T + 1].sum(-1).astype(float); e = np.exp(Z["X"].astype(float)); V = np.stack([Z["Y"][..., H0], Z["Y"][..., :H0 + 1].max(-1), e[..., :H0].sum(-1), e[..., H0:H0 + T].sum(-1)], -1).astype(float); q = np.arange(L.PAST, L.PAST + L.FUTURE)
        def feat(v): return np.log(np.concatenate([v, np.einsum("ij,sjk->sik", W, v), v[..., 1:2] + v[..., 3:4], np.einsum("ij,sjk->sik", W, v[..., 1:2] + v[..., 3:4])], -1).reshape(-1, 10) + 1e-5)  # noqa: B023
        F, g = feat(V[:L.PAST]), np.log(y[:L.PAST].ravel() + 1e-5); b_ = np.linalg.lstsq(np.c_[np.ones(len(F)), F[:, [8, 9, 0]]], g, rcond=None)[0]; G = lgb.train(dict(objective="l2", learning_rate=.05, num_leaves=15, min_data_in_leaf=20, monotone_constraints=[1] * 10, num_threads=1, verbose=-1, seed=0), lgb.Dataset(F, g), 200); out = {}
        for kind, h in (("loglinear", lambda x: np.c_[np.ones(len(x)), x[:, [8, 9, 0]]] @ b_), ("boost", lambda x: G.predict(x, num_threads=1))):  # noqa: B023
            out[kind] = np.stack([pools(np.exp(h(feat(V[q] * s))).reshape(len(q), -1), N, pool) for s in ASK]); old = np.load(OUT / f"line_direct_{seed}.npz")[f"{kind}|future"][0]; new = np.array([m * out[kind][i].sum() for i, m in enumerate((1.0, *L.MS))]); assert np.allclose(new, old[:4], rtol=1e-6), (seed, kind)
        np.savez(OUT / f"skill_direct_{seed}.npz", **out); print(seed, "direct", flush=True)


def read(a, b, name=None):
    from scipy.stats import spearmanr
    seeds = range(int(a), int(b) + 1); R = {}
    for s in seeds:
        Z = np.load(OUT / f"line_{s}.npz"); NP = Z["NP"]; tr = Z["plans"] * NP; W0 = tr[:, 0]; T3 = 100 * (1 - tr[:, 1:4].sum((0, 2)) / W0.sum()); small = tr[:, L.PLANS.index((1.0, .2))].sum() / W0.sum(); D = {k: v for f in ("ode", "nets", "direct") for k, v in np.load(OUT / f"skill_{f}_{s}.npz").items()}; tau, kap = L.line(Z["size"].ravel(), Z["past"].ravel(), np.broadcast_to(NP, Z["past"].shape).ravel()); D["line"] = np.stack([L.predict(tau, kap, Z["size_future"] * k, 1.0) * NP for k in ASK])
        for k, v in D.items(): t = v.sum((1, 2)); R.setdefault(k, []).append((100 * np.abs(v[0] - W0).sum() / W0.sum(), np.abs(100 * (1 - np.array(L.MS) * t[1:] / t[0]) - T3).mean(), 100 * (t[1] / t[0] - small)))
    R = {k: np.array(v) for k, v in R.items()}; nm = [k for k in R if k != "line"]; ci = lambda v: [round(float(np.mean(v)), 2), *[round(float(q), 2) for q in np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975])]]  # noqa: E731
    out = dict(forecasters={k: dict(forecast_error=ci(R[k][:, 0]), crew_error=ci(R[k][:, 1]), smaller_storm_signed=ci(R[k][:, 2]), line_minus=ci(R["line"][:, 1] - R[k][:, 1])) for k in sorted(R, key=lambda k: R[k][:, 0].mean())}); rho = np.array([spearmanr([R[k][i, 0] for k in nm], [R[k][i, 1] for k in nm])[0] for i in range(len(R["line"]))]); out["rank correlation within a world"] = ci(rho); out["most accurate forecaster also prices best, worlds"] = int(sum(min(nm, key=lambda k: R[k][i, 0]) == min(nm, key=lambda k: R[k][i, 1]) for i in range(len(rho)))); out["worlds"] = len(rho); best = np.array([R[min(nm, key=lambda k: R[k][i, 0])][i, 1] for i in range(len(rho))]); out["crew error of the most accurate forecaster of each world"] = ci(best); out["line minus it"] = ci(R["line"][:, 1] - best); out["by_world"] = {k: R[k].round(2).tolist() for k in R}
    for k, v in out["forecasters"].items(): print(f"{k:12s} forecast error {v['forecast_error'][0]:5.1f}% | crews {v['crew_error'][0]:5.1f} points | 20% smaller storm, answer minus truth {v['smaller_storm_signed'][0]:+.1f} | line minus it {v['line_minus']}")
    print({k: v for k, v in out.items() if k not in ("forecasters", "by_world")})
    if name: (RES / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]; {"ode": ode, "nets": nets, "direct": direct, "read": read}[a[0]](*a[1:])
