"""Fewer crews, never seen: the two-flow model is trained on working days only and then asked for weekends (info_ceiling/br_flows.py).

    python br_shift.py <year tag> fit <full | rates> [seed]
    python br_shift.py <year tag> read [out.json]

No model sees a weekend, a holiday or any crew data in training. m is the share of its crews that a pool keeps at weekends, from ordinary
days (info_ceiling/br_crews.py). From Saturday 06:00 the open faults of the next 48 hours are forecast, with the recorded new faults.
Ways to answer:
  ceiling   AsymODE with its ceiling times m: repairs r B / (1 + k B / m)
  slower    every repair at m times its speed, in the model without a ceiling (the usual assumption)
  same      the roster is ignored
Registered readings (notes/TWO_FLOWS_SCOPE_20261224_ZH.md), busy weekends (size at least 1.5), first 24 hours, R = repairs forecast / recorded:
  T1   |log R| of `slower` in the model without a ceiling minus |log R| of `ceiling` in AsymODE: 95% interval above 0
  T1b  R of AsymODE: 95% interval inside [0.95, 1.05] (reported)"""
import json, sys
from pathlib import Path
import numpy as np

import br_flows as F

HOURS = (6, 12, 24, 36, 48)


def roster(tag, ok):
    """weekend crews over weekday crews at equal size on ordinary days, per pool of the hourly panel; nan if unknown or vehicle codes overlap"""
    import br_crews as C
    f = C.days(tag); s = f["new"] / f["usual_new"]; lg = np.log; we = (f["weekday"] >= 5).astype(float); c, S = np.maximum(f["crews"], 1), np.maximum(f["S"], 1); z = f["ok"] & (f["overlap"] < .25) & (s >= .7) & (s < 1.3); m = np.full(len(ok), np.nan)
    for i, p in enumerate(ok):
        q = z & (f["pool"] == p)
        if we[q].sum() >= 5: m[i] = np.exp(C.ols(lg(c[q]), [we[q], lg(S[q])], f["new"][q], f["cell"][q], f["cell"][q])[0][0])
    return m


def fit(tag, kind, seed=0):
    import torch
    net, D = F.fit(tag, kind, seed, weekdays=True); m = roster(tag, D["ok"]); cal = D["cal"]; T = D["T"]; noon = lambda d, j: cal[d * 24 + 12, j]; days = range(F.START, T // 24 - 7)
    sat = [d * 24 + 5 for d in days if noon(d, 0) and noon(d + 1, 1)]; tue = [d * 24 + 5 for d in days if noon(d + 4, 0) and not cal[d * 24:(d + 2) * 24 + 6].any()]; use = np.flatnonzero(np.isfinite(m)); G = np.concatenate([np.stack(np.meshgrid(use, x, [k], indexing="ij"), -1).reshape(-1, 3) for k, x in ((1, sat), (0, tue))])
    w, hr, L, past, B, N = (torch.from_numpy(D[k]) for k in ("w", "hr", "L", "past", "B", "N")); tt = torch.arange(1, F.HOURS + 1); M = torch.from_numpy(m.astype(np.float32)); at = [h - 1 for h in HOURS]; out = {k: [] for k in ("same", "ceiling", "slower")}
    with torch.no_grad():
        for j in range(0, len(G), 4096):
            p, o, _ = torch.from_numpy(G[j:j + 4096].T.copy()); q = o[:, None] + tt; a = (p, w[p[:, None], q], hr[q], torch.zeros(len(p), F.HOURS, 3), L[p, o], past[p, o], B[p, o]); g = N[p[:, None], q]
            for k, e in (("same", {}), ("ceiling", dict(m=M[p])), ("slower", dict(slow=M[p][:, None]))): out[k].append(net(*a, given=g, **e)[1].cumsum(1)[:, at].numpy())
    np.savez(F.DATA / tag / f"shift_{kind}_{seed}.npz", G=G, m=m, k=torch.nn.functional.softplus(net.k).detach().numpy(), **{"p_" + k: np.concatenate(v) for k, v in out.items()})


def read(tag, out=None, B=2000):
    """repairs and open faults over 48 weekend hours, given the recorded new faults: forecast against record, by size of the storm"""
    D = F.load(tag); Z = {k: np.load(F.DATA / tag / f"shift_{k}_0.npz") for k in ("full", "rates")}; G = Z["full"]["G"]; p, o, w = G.T; m = Z["full"]["m"][p]; cum = lambda k: (lambda c: np.stack([c[p, o + 1 + h] - c[p, o + 1] for h in HOURS], 1))(np.concatenate([np.zeros((len(D["s"]), 1)), np.cumsum(D[k].astype(float), 1)], 1)); Y, n = cum("C"), cum("N"); b0 = D["B"][p, o]
    size = b0 + n[:, -1]; med = {i: np.median(size[(p == i) & (w == 0)]) for i in np.unique(p)}; s = size / np.array([med[i] for i in p]); g = np.unique(D["utility"][p] * 60 + o // 168, return_inverse=True)[1]; K = g.max() + 1; cnt = np.random.default_rng(0).multinomial(K, np.full(K, 1 / K), B); R = {}
    W = {"AsymODE, ceiling x m": Z["full"]["p_ceiling"], "AsymODE, roster ignored": Z["full"]["p_same"], "no ceiling, repairs x m": Z["rates"]["p_slower"], "no ceiling, roster ignored": Z["rates"]["p_same"]}
    sums = lambda x, z: np.bincount(g[z], x[z], K); boot = lambda a, b: (a.sum() / b.sum(), *np.quantile((cnt @ a) / (cnt @ b), [.025, .975])); v = D["s"][p]
    for nm, z in {"working days, all": w == 0, "working days, busy": (w == 0) & (s >= 1.5), "weekends, all": w == 1, "weekends, quiet (size under 0.75)": (w == 1) & (s < .75), "weekends, usual size": (w == 1) & (s >= .75) & (s < 1.5), "weekends, busy (over 1.5)": (w == 1) & (s >= 1.5), "weekends, busy, roster under 0.85": (w == 1) & (s >= 1.5) & (m < .85), "weekends, storms (over 2.5)": (w == 1) & (s >= 2.5)}.items():
        print(nm, int(z.sum()), "forecasts, mean roster %.2f" % m[z].mean()); R[nm] = dict(n=int(z.sum()))
        for k, x in W.items():
            t = [boot(sums(v * x[:, j], z), sums(v * Y[:, j], z)) for j in (2, 4)]; e = [boot(sums(np.abs((b0 + n[:, j] - x[:, j]) - (b0 + n[:, j] - Y[:, j])), z), sums(np.ones(len(p)), z)) for j in (2, 4)]; R[nm][k] = {q: [float(i) for i in u] for q, u in zip(("repairs_24", "repairs_48", "error_24", "error_48"), (*t, *e))}
            print("   %-28s repairs forecast / recorded, 24 h %.3f [%.3f, %.3f]  48 h %.3f [%.3f, %.3f] | error of open faults, 24 h %.2f  48 h %.2f" % (k, *t[0], *t[1], e[0][0], e[1][0]))
    z = (w == 1) & (s >= 1.5); q = {k: sums(v * W[k][:, 2], z) for k in ("AsymODE, ceiling x m", "no ceiling, repairs x m")}; y = sums(v * Y[:, 2], z); f = lambda c: np.abs(np.log(c(q["no ceiling, repairs x m"]) / c(y))) - np.abs(np.log(c(q["AsymODE, ceiling x m"]) / c(y))); d = f(lambda x: cnt @ x); a = R["weekends, busy (over 1.5)"]["AsymODE, ceiling x m"]["repairs_24"]
    R["T1"] = [float(f(np.sum)), *np.quantile(d, [.025, .975]).tolist()]; R["T1_passed"] = bool(R["T1"][1] > 0); R["T1b_passed"] = bool(a[1] > .95 and a[2] < 1.05); R["pools"] = int(len(np.unique(p))); R["utilities"] = int(len(np.unique(D["utility"][p]))); print("T1 %.3f [%.3f, %.3f]" % tuple(R["T1"]), "PASSED" if R["T1_passed"] else "NOT passed", "| T1b", "inside" if R["T1b_passed"] else "not inside", "|", R["pools"], "pools", R["utilities"], "utilities")
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")
    return R


if __name__ == "__main__":
    tag, what = sys.argv[1:3]
    if what == "fit": fit(tag, sys.argv[3], *[int(x) for x in sys.argv[4:5]])
    else: read(tag, *sys.argv[3:4])
