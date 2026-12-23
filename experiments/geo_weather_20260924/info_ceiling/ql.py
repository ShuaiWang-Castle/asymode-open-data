"""QL: the shared repair load as the storm's accumulated damage (notes/QUEUE_LOAD_SCOPE_20261222_ZH.md). Public panel D.

  python ql.py build   edges between county-events of the same storm within 300 km -> data/interim/panel_v1/queue_v1D.npz
  python ql.py smoke   identities of the coupled recursion, gradient check, old arms unchanged (no outcome is scored)
  python ql.py score [seed]   registered readings on the N1 protocol -> results/v1/info_ceiling/ql_s<seed>.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from probe import EXP, FEAT, RES, ROOT

sys.path.insert(0, str(EXP))

RUNS = ROOT / "runs" / "geo_weather_20260924"
PANEL = ROOT / "data" / "interim" / "panel_v1"
RINGS = (50, 150, 300)


def build() -> None:
    import pandas as pd
    z = np.load(FEAT, allow_pickle=False)
    fips, sysv, cust, pc = z["fips"].astype(str), z["system"].astype(str), z["cust"].astype(float), z["pi_c"].astype(float)
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    gz["GEOID"] = gz.GEOID.str.zfill(5); gz = gz.drop_duplicates("GEOID").set_index("GEOID")
    la, lo = (np.radians(gz[c].reindex(fips).to_numpy(float)) for c in ("INTPTLAT", "INTPTLONG"))
    out = []
    for q in np.unique(sysv):
        ii = np.where(sysv == q)[0]; a, o = la[ii], lo[ii]
        d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((a[:, None] - a) / 2) ** 2 + np.cos(a)[:, None] * np.cos(a) * np.sin((o[:, None] - o) / 2) ** 2))
        i, j = np.where((d <= RINGS[-1]) & ~np.eye(len(ii), dtype=bool))
        out.append(np.c_[ii[i], ii[j], np.digitize(d[i, j], RINGS[:2], right=True)])
    e = np.concatenate(out)
    w = (cust / pc)[e[:, 1]]                                  # customers of the source county / its sampling rate in the storm
    np.savez_compressed(PANEL / "queue_v1D.npz", fips=z["fips"], system=z["system"], ring_km=np.array(RINGS), dst=e[:, 0].astype(np.int64),
                        src=e[:, 1].astype(np.int64), ring=e[:, 2].astype(np.int8), w=w.astype(np.float32))
    print("edges", len(e), "by ring", np.bincount(e[:, 2]).tolist(), "units without any edge", int((np.bincount(e[:, 0], minlength=len(fips)) == 0).sum()))


def simulate(u, r, y0, m0, base, kap, dst, src, ring, w, crew=1.0, H=None):
    """Reference recursion in numpy, one hour at a time; crew = the crew multiplier m (1 in training)."""
    p, D, Dk = y0.astype(float).copy(), m0.astype(float).copy(), base.astype(float).copy(); out = []
    for s in range(H or u.shape[1]):
        hit = u[:, s] * (1 - p); load = kap[0] * D + Dk @ kap[1:]
        p = np.clip(p + hit - r[:, s] * p / (1 + load / crew), 0, 1); out.append(p)
        D = D + hit; np.add.at(Dk, (dst, ring), w * hit[src])
    return np.stack(out, 1)


def smoke() -> None:
    import screen
    import torch
    from asymode import asym_host as A, gcrk_train as G
    torch.set_num_threads(2); rng = np.random.default_rng(1)
    F0 = screen.load("v1D"); Fs = screen.attach_queue(screen.shift_origin(F0, 48), "v1D", 48)
    sysv = F0["system"].astype(str); idx = np.where(np.isin(sysv, np.unique(sysv)[:4]))[0]
    e = G.Engine(Fs, idx, None, 0, "W+Cin+QL"); q = e.fit["queue"]
    e.model.rest.open = False; p_host = e.model(e.fit)["P"].detach()
    e.model.rest.open = True; o = e.model(e.fit)
    print("theta = 0 equals the host:", float((o["P"].detach() - p_host).abs().max()))
    u, r, y0 = (t.detach() for t in (o["u"], o["r"], e.fit["y0"])); kap = np.array([12.0, 9.0, 25.0, 8.0])
    with torch.no_grad():
        e.model.rest.theta_l.fill_(kap[0] / 100); e.model.rest.theta_b.copy_(torch.tensor(kap[1:] / 100, dtype=torch.float32))
    P = e.model(e.fit)["P"].detach().numpy()
    ref = simulate(u.numpy().astype(float), r.numpy().astype(float), y0.numpy(), q["m0"].numpy(), q["base"].numpy(), kap,
                   q["dst"].numpy(), q["src"].numpy(), q["ring"].numpy(), q["w"].numpy().astype(float))
    print("coupled path vs the numpy reference:", float(np.abs(P - ref).max()), "| moved by the load:", float(np.abs(P - p_host.numpy()).max()))
    tot = np.zeros((len(idx), 3)); np.add.at(tot, (q["dst"].numpy(), q["ring"].numpy()), q["w"].numpy())
    print("ring weights sum to 0 or 1:", sorted(set(np.round(tot.ravel(), 5).tolist())))
    no = torch.zeros(0, dtype=torch.long)                      # constant load, no new damage in it = the frozen-burden path
    a = A.stock_path_queue(u, r, y0, torch.zeros_like(y0), torch.tensor(0.0), torch.full_like(y0, .7), torch.zeros(0), no, no)
    print("no growth equals the frozen-burden path:", float((a - A.stock_path_capacity(u, r, y0, torch.tensor(0.0), torch.full_like(y0, .7))).abs().max()))
    B, T = 6, 12; mk = lambda *s: torch.tensor(rng.random(s), dtype=torch.float64)  # noqa: E731
    dst, src = torch.tensor([0, 0, 1, 2, 3, 5]), torch.tensor([1, 2, 0, 4, 5, 3])
    args = [(.2 * mk(B, T)).requires_grad_(), (.3 * mk(B, T)).requires_grad_(), .4 * mk(B), .5 * mk(B), mk().requires_grad_(), mk(B).requires_grad_(), mk(6).requires_grad_()]
    print("gradient check:", torch.autograd.gradcheck(lambda *x: A.stock_path_queue(*x, dst, src), args))
    from post_onset import collect, transfer
    n = len(sysv); lab = "v1r48_rkm_s0"
    P0 = collect(lab, n)[0]; P1 = transfer(F0, lab, "W+Cin+RK", True, 48, n, "real")
    ok = ~np.isnan(P0).any(1); print("existing arm reproduced from its checkpoint:", float(np.nanmax(np.abs(P0[ok] - P1[ok]))))


def rollout(F0, label, d, n):
    """Held-out rollouts at origin d of a QL model trained at +48 h, with the load restarted from what is seen at d."""
    import screen
    import torch
    from asymode import gcrk_train as G
    from probe import folds
    torch.set_num_threads(2)
    Fe = screen.attach_queue(screen.shift_origin(F0, d), "v1D", d); P = np.full((n, 144), np.nan)
    for k, dev, held in folds():
        ck = torch.load(RUNS / label / f"fold{k:02d}" / "final.pt", weights_only=False)
        e = G.Engine(Fe, dev[:64], None, 0, "W+Cin+QL"); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]; e.model.rest.open = True
        P[held] = G.export(e, Fe, held)["P"].astype(float)
    return P


def score(seed: str = "0") -> None:
    import evidence as E
    from post_onset import collect, panel, ratio_ci, H
    ctx = E.setup(); n, W = ctx["n"], ctx["W4"]; To, SEL = E.pooled_obs(ctx); lab = f"v1r48_qlm_s{seed}"
    T = {a: E.ode(ctx, a, seed) for a in ("RKM", "hostM")}
    T["QLM"] = np.concatenate([E.t90(ctx, lab, j, lambda d: rollout(ctx["F0"], lab, d, n)) for j in range(4)])
    ok = SEL & np.all([~np.isnan(v) for v in T.values()], 0); AE = {k: np.abs(v - To) for k, v in T.items()}; ctx_u = dict(ctx, W4=np.ones_like(W))
    res = {"seed": seed, "rows": int(ok.sum()), "mae_w": {k: E.mae(v, ok, W) for k, v in AE.items()}, "mae_u": {k: E.mae(v, ok, np.ones_like(W)) for k, v in AE.items()},
           "primary_QLM_vs_RKM": E.ci(AE["QLM"], AE["RKM"], ok, ctx), "unweighted_QLM_vs_RKM": E.ci(AE["QLM"], AE["RKM"], ok, ctx_u),
           "QLM_vs_hostM": E.ci(AE["QLM"], AE["hostM"], ok, ctx)}
    res["per_origin"] = {f"+{d}": {"QLM_vs_RKM": E.ci(AE["QLM"], AE["RKM"], ok & (ctx["O4"] == j), ctx), "rows": int((ok & (ctx["O4"] == j)).sum())} for j, d in enumerate(E.ORIGINS)}
    res["kappa"] = {k: json.loads((RUNS / lab / f"fold{k:02d}" / "DONE.json").read_text())["queue_kappa"] for k in range(1, 6)}
    s, w = ctx["s"], ctx["w"]; _, Fs, _ = panel(); y, m = Fs["y"].astype(float), Fs["m"].astype(float)
    P = {a: collect(l, n)[0] for a, l in (("RKM", f"v1r48_rkm_s{seed}"), ("QLM", lab))}
    av = np.all([~np.isnan(v[:, :H]).any(1) for v in P.values()], 0) & (m.sum(1) > 0)
    sae = {a: (m[:, :H] * np.abs(np.nan_to_num(v[:, :H]) - y[:, :H])).sum(1) for a, v in P.items()}
    res["trajectory_mae_96h"] = ratio_ci(sae["QLM"], sae["RKM"], av, w, ctx["keys"], ctx["g"], ctx["counts"])
    lo = res["primary_QLM_vs_RKM"][1]; res["verdict"] = "not worse than the frozen burden by 8% or more" if lo > -.08 else "not shown: the lower bound is at or below -8%"
    (RES / f"ql_s{seed}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("rows", "mae_w", "mae_u")}, indent=0)); print("primary", E.fmt(res["primary_QLM_vs_RKM"]), "->", res["verdict"])
    print("unweighted", E.fmt(res["unweighted_QLM_vs_RKM"]), "| vs host", E.fmt(res["QLM_vs_hostM"]), "|", {k: E.fmt(v["QLM_vs_RKM"]) for k, v in res["per_origin"].items()})
    print("kappa own, 0-50, 50-150, 150-300:", {k: [round(x, 1) for x in v] for k, v in res["kappa"].items()}, "| 96-h MAE", res["trajectory_mae_96h"])


if __name__ == "__main__":
    {"build": build, "smoke": smoke, "score": score}[sys.argv[1]](*sys.argv[2:])
