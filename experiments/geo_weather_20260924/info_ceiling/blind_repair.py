"""Exploratory: equation (2) on US counts with a repair network that does not read the weather (development storms only).

Why: in the simulated worlds 111-115 a repair network that also reads the weather blames it for the queue and undervalues crews (asym_worlds.py, "inputs"). The US
model's repair network reads 20 weather series, and its restoration times grow too little with the size of a storm (exchange_us.json, one_equation.json "response").
Question: without the weather in the repair network, does the response to storm size move towards the records, and what does the forecast lose?

The 20 weather columns of the repair inputs are set to zero (same initial weights, seed, folds, loss, steps as v1r48_open_s1); clock, county background and the
county's own outage history stay. Damage is unchanged.

usage: python blind_repair.py train <fold> | predict [number of the start time, 0-3] | merge | read [draws]
       python blind_repair.py new <mild|loaded> | read_new      the same five models on the storms drawn later (description; rows, weights and draws of equation_table.py)"""
from __future__ import annotations

import json
import sys

import numpy as np

if sys.argv[1:2] not in (["read"], ["read_new"]):                 # reading needs LightGBM, which must not meet torch in one process
    import new_storms  # noqa: F401  (puts the project's folders on the path)
    import screen

LABEL = "v1r48_openblind_s1"


def blind(F):
    names = [str(c) for c in F["recovery_features"]]; keep = {"clock_sin", "clock_cos"} | set(screen.HIST) | {"log_cust", "rucc", "log_pop_density", "coop_share", "log1p_n_utilities", "log1p_saidi"}; j = [i for i, c in enumerate(names) if c not in keep]
    assert len(j) == 20 and len(names) == 33, (len(j), len(names)); F = dict(F); F["xr"] = F["xr"].copy(); F["xr"][..., j] = 0; return F


def train(k):
    orig = screen.load; screen.load = lambda d: blind(orig(d)); sys.argv = ["screen.py", "--label", LABEL, "--arm", "W+Cin+QO", "--data", "v1D", "--design", "event", "--design-weights", "--origin-shift", "48", "--lr-recovery", "0.003", "--loss", "l1", "--seed", "1", "--steps", "900", "--lean", "--folds", k]
    screen.main()


def predict(only=None):
    """held-out forecasts at m = 1, and the answers for m times the crews and for a storm of 1/m the size (us_advice.py does the same for the other models)"""
    import torch
    import us_advice as A
    from asymode import gcrk_train as G
    torch.set_num_threads(1); X, L = A.hourly(); n = len(L["y0"]); MS = A.MS; T = {w: np.full((len(MS), 4, n), np.nan, np.float32) for w in ("load", "storm")}; P = np.full((4, n, 48), np.nan, np.float32); worst = 0.0
    for j, d in enumerate(A.E.ORIGINS):
        if only is not None and j != int(only): continue  # noqa: E701
        O = A.origin(L, d)
        for k, dev, held in A.folds():
            ck = torch.load(A.RUNS / LABEL / f"fold{k:02d}" / "final.pt", weights_only=False); e = base = None; ix = np.arange(len(held)); y = O["y0"][held].astype(float)
            for i, m in enumerate(MS):
                F = blind(A.inputs(X, L, O, held, d, None, "open", m))
                if e is None: e = G.Engine(F, np.arange(64), None, 0, "W+Cin+QO"); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]; e.model.eval(); e.model.rest.open = True  # noqa: E702
                with torch.no_grad():
                    s = G.make_batch(F, ix, e.stats, e.nodes); base = s if m == 1 else base; ref, p = A.path(e, base, "open", per_crew=m); q = A.path(e, s, "open", storm=m)[1]
                if m == 1: worst = max(worst, float((ref - p).abs().max())); P[j, held] = ref.numpy()[:, :48]  # noqa: E702
                for w, v in (("load", p), ("storm", q)): T[w][i, j, held] = A.E.t90_of(v.numpy()[:, :48].astype(float), y / (m if w == "storm" else 1.0))
        print("origin", d, "largest difference from the model's own path at m = 1: %.1e" % worst, flush=True)
    if only is None: save(P, T)
    else: np.savez_compressed(A.OUTD / f"blind_repair_part{int(only)}.npz", P=P[int(only)], **{w: v[:, int(only)] for w, v in T.items()})  # noqa: E701


def save(P, T):
    import us_advice as A
    np.save(A.E.CACHE / "path_QOblind_s1.npy", P); np.savez_compressed(A.OUTD / "blind_repair.npz", **{w: v.reshape(len(A.MS), -1) for w, v in T.items()})


def merge():
    import us_advice as A
    z = [np.load(A.OUTD / f"blind_repair_part{j}.npz") for j in range(4)]; save(np.stack([v["P"] for v in z]), {w: np.stack([v[w] for v in z], 1) for w in ("load", "storm")})


def read(B=400):
    sys.argv = ["exchange_us.py", "read"]; assert "torch" not in sys.modules     # LightGBM comes in here: never in one process with torch
    import evidence as E
    import exchange_us as X
    from post_onset import etr
    from probe import RES
    ctx = E.setup(); n, W = ctx["n"], ctx["W4"]; P = {k: np.load(E.CACHE / f"path_{q}.npy").astype(float).reshape(4 * n, 48) for k, q in {"blind": "QOblind_s1", "QO": "QO_s1", "none": "none_s1"}.items()}
    y0, sel, To = (np.concatenate([o[k] for o in ctx["org"]]) for k in ("y0", "sel", "To")); ok = sel & np.all([~np.isnan(p).any(1) for p in P.values()], 0); e = {k: np.abs(np.clip(etr(np.nan_to_num(p), y0, .1, 48), 1, 49) - To) for k, p in P.items()}
    R = dict(rows=int(ok.sum()), t90={k: float(np.average(v[ok], weights=W[ok])) for k, v in e.items()}, lower_than_equation_2=E.ci(e["blind"], e["QO"], ok, ctx), lower_than_none=E.ci(e["blind"], e["none"], ok, ctx)); print(json.dumps(R), flush=True)
    To, S = E.pooled_obs(ctx); Z, D = X.covariates(ctx); z = {k: np.load(E.CACHE / "advice" / f"{f}.npz") for k, f in (("equation 2", "AsymODE"), ("blind", "blind_repair"))}; H = {f"{k}: {w}": [v[w]] for k, v in z.items() for w in ("load", "storm")}
    ok = S & np.isfinite(Z).all(1) & np.all([np.isfinite(v[0]).all(0) for v in H.values()], 0); C = X.boot(ctx, int(B))[:, ok]; H = {k: [v[0][:, ok].astype(float)] for k, v in H.items()}
    v, z, across = X.job((To[ok], Z[ok], D[ok], W[ok], H, C, None)); q = lambda x, y, a: [float(x), *map(float, np.quantile(y, [a, 1 - a]))]; K = list(H)  # noqa: E731
    R["response"] = dict(rows=int(ok.sum()), draws=int(B), records=q(v[0], z[:, 0], .025), **{k: dict(shorter=q(v[i], z[:, i], .025), minus_records=q(v[i] - v[0], z[:, i] - z[:, 0], .025)) for i, k in enumerate(K, 1)}, **{f"blind minus equation 2: {w}": q(v[K.index(f"blind: {w}") + 1] - v[K.index(f"equation 2: {w}") + 1], z[:, K.index(f"blind: {w}") + 1] - z[:, K.index(f"equation 2: {w}") + 1], .025) for w in ("load", "storm")})
    print(json.dumps(R["response"], indent=1)); (RES / "blind_repair.json").write_text(json.dumps(R, indent=1) + "\n")


def new(s):
    import equation_table as Q
    import new_storms as N
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(1); name = Q.SETS[s]; z = np.load(N.OUT / f"features_{name}.npz"); F0 = {k: z[k] for k in z.files}; n = len(F0["y0"]); out = []
    for d in Q.E.ORIGINS:
        Fe = blind(Q.inputs(F0, name, d, None)); y0 = Fe["y0"].astype(float); out.append(np.stack([Q.E.t90_of(G.export(Q.engine(Fe, k, LABEL, "W+Cin+QO"), Fe, np.arange(n))["P"][:, :48].astype(float), y0) for k in range(1, 6)])); print(s, "origin", d, flush=True)
    np.save(Q.f_(s, "blind repair"), np.concatenate(out, 1))


def read_new():
    import equation_table as Q
    from probe import RES
    Q.OWN["blind repair"] = (LABEL, "W+Cin+QO", None); f = RES / "blind_repair.json"; R = json.loads(f.read_text())
    for s in ("mild", "loaded"):
        d = Q.one(s); m = d["models"]; R[s] = dict(rows=d["rows"], t90={k: m[q]["all"]["error"] for k, q in (("blind", "blind repair"), ("QO", "AsymODE"), ("none", "none"))}, equation_2_lower_than_blind=m["blind repair"]["all"]["lower_by"], equation_2_lower_than_none=m["none"]["all"]["lower_by"], cells={c: v for c, v in m["blind repair"].items() if c != "all"}); print(s, json.dumps(R[s]))
    f.write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"new": new, "read_new": read_new, "train": train, "predict": predict, "merge": merge, "read": read}[sys.argv[1]](*sys.argv[2:])
