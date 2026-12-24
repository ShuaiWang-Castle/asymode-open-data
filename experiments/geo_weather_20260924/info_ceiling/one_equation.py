"""The equation of the paper as the US forecaster: the neighbours' load moves hour by hour (notes/ONE_EQUATION_SCOPE_20261224_ZH.md).

  python one_equation.py edges <data>   edges between the county-events of new storms, by the definition of ql.build (first checked on the panel's file)
  python one_equation.py smoke <fold>   code check on one finished fold: shapes, no missing path, m = 1 gives the stored path; prints no error of a forecast
  python one_equation.py dev            reading A on the development storms   -> results/v1/info_ceiling/one_equation.json ["dev"]
  python one_equation.py loaded         reading B on the storms of loaded_storms.py, after its registered reading   -> ["loaded"]
  python one_equation.py new            report only: the same comparison on the milder new storms   -> ["new"]
  python one_equation.py price          report only: twice the crews asked directly, and as a storm of half the size   -> ["price"]
  python one_equation.py smaller        report only: the storm shrunk by 1, 1.25, 1.5, 2 (stored); then `response`: its elasticity beside the records   -> ["response"]
"""
from __future__ import annotations

import json
import sys

import numpy as np

import evidence as E
from post_onset import etr
from probe import EXP, RES, ROOT, RUNS, folds

LABEL, ARM, PANEL, RINGS = "v1r48_open_s1", "W+Cin+QO", ROOT / "data" / "interim" / "panel_v1", (50, 150, 300)


def save(key, r):
    f = RES / "one_equation.json"; R = json.loads(f.read_text()) if f.exists() else {}; R[key] = r; f.write_text(json.dumps(R, indent=1) + "\n")


def edge_list(z):
    """pairs of county-events of one storm within 300 km, their ring, and the source county's customers over its sampling rate (ql.build)"""
    import pandas as pd
    fips, sysv, cust, pc = z["fips"].astype(str), z["system"].astype(str), z["cust"].astype(float), z["pi_c"].astype(float); gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]; gz["GEOID"] = gz.GEOID.str.zfill(5); gz = gz.drop_duplicates("GEOID").set_index("GEOID"); la, lo = (np.radians(gz[c].reindex(fips).to_numpy(float)) for c in ("INTPTLAT", "INTPTLONG")); out = []
    for q in np.unique(sysv):
        ii = np.where(sysv == q)[0]; a, o = la[ii], lo[ii]; d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((a[:, None] - a) / 2) ** 2 + np.cos(a)[:, None] * np.cos(a) * np.sin((o[:, None] - o) / 2) ** 2)); i, j = np.where((d <= RINGS[-1]) & ~np.eye(len(ii), dtype=bool)); out.append(np.c_[ii[i], ii[j], np.digitize(d[i, j], RINGS[:2], right=True)])
    e = np.concatenate(out); return dict(fips=z["fips"], system=z["system"], ring_km=np.array(RINGS), dst=e[:, 0].astype(np.int64), src=e[:, 1].astype(np.int64), ring=e[:, 2].astype(np.int8), w=(cust / pc)[e[:, 1]].astype(np.float32))


def edges(data="v1N"):
    a, b = edge_list(np.load(PANEL / "features_v1D.npz")), np.load(PANEL / "queue_v1D.npz"); assert all(np.array_equal(a[k], b[k]) for k in b.files), "ql.build is not reproduced"
    q = edge_list(np.load(PANEL / f"features_{data}.npz")); np.savez_compressed(PANEL / f"queue_{data}.npz", **q); print("panel's edges reproduced;", data, "", len(q["dst"]), "edges, by ring", np.bincount(q["ring"]).tolist())


def engine(Fe, k):
    import torch
    from asymode import gcrk_train as G
    ck = torch.load(RUNS / LABEL / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fe, np.arange(min(64, len(Fe["y0"]))), None, 0, ARM); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]; e.model.rest.open = True; e.model.eval(); return e


def held_paths(F0, n, only=None):
    """held-out paths of the next 48 hours at the four origins on the development storms"""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2); out = []
    for d in E.ORIGINS:
        Fe = screen.attach_open(screen.shift_origin(F0, d), "v1D", d); P = np.full((n, 48), np.nan, np.float32)
        for k, dev, held in folds():
            if only in (None, k): P[held] = G.export(engine(Fe, k), Fe, held)["P"][:, :48]
        out.append(P)
    return np.stack(out)


def smoke(k="1"):
    import screen
    F0 = screen.load("v1D"); n = len(F0["y0"]); P = held_paths(F0, n, int(k)); h = np.concatenate([held for q, _, held in folds() if q == int(k)]); print("fold", k, "paths", P[:, h].shape, "missing", int(np.isnan(P[:, h]).sum()), "inside [0, 1]", bool((P[:, h] >= 0).all() and (P[:, h] <= 1).all()), "kappa", json.loads((RUNS / LABEL / f"fold{int(k):02d}" / "DONE.json").read_text())["queue_kappa"])
    o = asked(F0, n, 48, int(k), (1.0,)); print("m = 1 and the whole storm give the stored path: largest difference %.1e, %.1e" % tuple(np.nanmax(np.abs(o[w][1.0][h] - P[1, h])) for w in ("crews", "storm")))


def dev():
    import screen
    ctx = E.setup(); n, W = ctx["n"], ctx["W4"]; f = E.CACHE / "path_QO_s1.npy"
    if not f.exists(): np.save(f, held_paths(ctx["F0"], n))
    P = {k: np.load(E.CACHE / f"path_{q}.npy").astype(float).reshape(4 * n, 48) for k, q in {"QO": "QO_s1", "fixed": "AsymODE_s1", "none": "none_s1"}.items()}; Y, M = [], []
    for o in ctx["org"]: Fs = screen.shift_origin(ctx["F0"], o["d"]); Y.append(Fs["y"][:, :48].astype(float)); M.append(Fs["m"][:, :48].astype(float))
    Y, M, y0, sel, To = np.concatenate(Y), np.concatenate(M), *(np.concatenate([o[k] for o in ctx["org"]]) for k in ("y0", "sel", "To")); ok = sel & np.all([~np.isnan(p).any(1) for p in P.values()], 0); near = np.concatenate([screen.attach_burden(screen.shift_origin(ctx["F0"], d), "v1D", d, "real")["burden"][:, 1] for d in E.ORIGINS]); O = np.where(M > 0, Y, np.inf); t = lambda q, z: np.clip(etr(q, y0, z, 48), 1, 49)  # noqa: E731
    e = {k: dict(t90=np.abs(t(np.nan_to_num(p), .1) - To), t50=np.abs(t(np.nan_to_num(p), .5) - t(O, .5)), curve=(M * np.abs(np.nan_to_num(p) - np.where(M > 0, Y, 0))).sum(1)) for k, p in P.items()}; early = {k: float(np.average((To - t(np.nan_to_num(p), .1))[ok], weights=W[ok])) for k, p in P.items()}; base = (M * np.where(M > 0, Y, 0)).sum(1)
    err = {k: {q: float(np.average(v[q][ok], weights=W[ok])) for q in ("t90", "t50")} | dict(curve=float(100 * (W * v["curve"])[ok].sum() / (W * base)[ok].sum())) for k, v in e.items()}; R = dict(rows=int(ok.sum()), error=err, hours_early=early, primary=E.ci(e["QO"]["t90"], e["none"]["t90"], ok, ctx)); R["passed"] = bool(R["primary"][1] > 0)
    R["against none"] = {q: E.ci(e["QO"][q], e["none"][q], ok, ctx) for q in ("t50", "curve")}; R["against the fixed load"] = {q: E.ci(e["QO"][q], e["fixed"][q], ok, ctx) for q in ("t90", "t50", "curve")}; g = E.draws(e["QO"]["t90"], e["fixed"]["t90"], ok, ctx); R["against the fixed load, 90%"] = [float(np.nanquantile(g, q)) for q in (.05, .95)]; R["within 8% of the fixed load"] = bool(R["against the fixed load, 90%"][0] > -.08 and R["against the fixed load, 90%"][1] < .08)
    cuts = [0, *E.BCUTS, np.inf]; R["cells"] = {f"neighbours out {lo:g}-{hi:g}": {"rows": int((s := ok & (near >= lo) & (near < hi)).sum()), **{k: float(np.average(v["t90"][s], weights=W[s])) for k, v in e.items()}, "lower than none by": E.ci(e["QO"]["t90"], e["none"]["t90"], s, ctx), "lower than fixed by": E.ci(e["QO"]["t90"], e["fixed"]["t90"], s, ctx)} for lo, hi in zip(cuts[:-1], cuts[1:])}
    R["kappa own, 0-50, 50-150, 150-300 km"] = {k: json.loads((RUNS / LABEL / f"fold{k:02d}" / "DONE.json").read_text())["queue_kappa"] for k in range(1, 6)}; save("dev", R); f_ = lambda v: "%.1f%% [%.1f, %.1f]" % tuple(100 * x for x in v)  # noqa: E731
    print("rows", R["rows"], "errors", {k: {q: round(x, 2) for q, x in v.items()} for k, v in err.items()}); print("A, PRIMARY: 90%% restoration time, error lower than without the three asymmetries by %s  %s" % (f_(R["primary"]), "PASSED" if R["passed"] else "NOT passed")); print("against the fixed load:", {q: f_(v) for q, v in R["against the fixed load"].items()}, "90%% interval [%.1f, %.1f]" % tuple(100 * x for x in R["against the fixed load, 90%"]), "| within 8%:", R["within 8% of the fixed load"])
    for k, v in R["cells"].items(): print(" ", k, {q: (round(x, 2) if isinstance(x, float) else x if isinstance(x, int) else f_(x)) for q, x in v.items()})
    print("kappa", R["kappa own, 0-50, 50-150, 150-300 km"])


def new(data="v1N"):
    """rows, weights, five-fold mean error and bootstrap as in new_storms.read"""
    import new_storms as N
    import screen
    import torch
    from asymode import gcrk_train as G
    from post_onset import ratio_ci
    from probe import B, BOOT_SEED
    if data == "v1N": assert (RES / "new_storms.json").exists(), "the registered reading of the new storms comes first"
    torch.set_num_threads(2); z = np.load(PANEL / f"features_{data}.npz"); F0 = {k: z[k] for k in z.files}; n = len(F0["y0"]); reg, fam = F0["regime"].astype(str), F0["family"].astype(str); keys = sorted(set(zip(reg, fam))); gid = {k: j for j, k in enumerate(keys)}; g = np.array([gid[k] for k in zip(reg, fam)]); rng = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in N.REG:
        js = np.array([gid[k] for k in keys if k[0] == r], int)
        if len(js): counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    A, To, sel, near = {k: [] for k in ("QO", "AsymODE s1", "none s1")}, [], [], []
    for d in E.ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); t = etr(np.where(m > 0, y, np.inf), y0, .1, 48); To.append(t); sel.append((y0 >= .01) & (m[:, :48].sum(1) > 0)); near.append(screen.attach_burden(Fs, data, d, "real")["burden"][:, 1]); Fe = screen.attach_open(Fs, data, d)
        p = {"QO": np.stack([G.export(engine(Fe, k), Fe, np.arange(n))["P"][:, :48] for k in range(1, 6)]), **{k: N.rollout(F0, data, k, d) for k in ("AsymODE s1", "none s1")}}
        for k, v in p.items(): A[k].append(np.abs(np.stack([E.t90_of(q.astype(float), y0) for q in v]) - t).mean(0))
    A = {k: np.concatenate(v) for k, v in A.items()}; T, ok, near = np.concatenate(To), np.concatenate(sel), np.concatenate(near); ok &= np.all([~np.isnan(v) for v in A.values()], 0); W, G4 = np.tile(F0["w"].astype(float), 4), np.tile(g, 4); ci = lambda a, b, s: ratio_ci(A[a], A[b], s, W, keys, g=G4, counts=counts)  # noqa: E731
    R = dict(rows=int(ok.sum()), storms=int(len(set(G4[ok]))), error={k: float(np.average(v[ok], weights=W[ok])) for k, v in A.items()}, primary=ci("QO", "none s1", ok), against_fixed=ci("QO", "AsymODE s1", ok)); R["passed"] = bool(R["primary"][1] > 0); cuts = [0, *E.BCUTS, np.inf]; R["cells"] = {f"neighbours out {lo:g}-{hi:g}": dict(rows=int(s.sum()), lower_by=ci("QO", "none s1", s)) for lo, hi in zip(cuts[:-1], cuts[1:]) if (s := ok & (near >= lo) & (near < hi)).sum() > 9}
    if data == "v1N": save("new", R)
    print(json.dumps(R, indent=0) if data == "v1N" else {k: R[k] for k in ("rows", "storms")})


def t90_folds(F0, Y0, data):
    """90% restoration times of the five frozen models on rows that none of them has met [fold, origin x row]"""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2); n = len(F0["y0"]); out = []
    for j, d in enumerate(E.ORIGINS): Fe = screen.attach_open(screen.shift_origin(F0, d), data, d); out.append(np.stack([E.t90_of(G.export(engine(Fe, k), Fe, np.arange(n))["P"][:, :48].astype(float), Y0[j]) for k in range(1, 6)]))
    return np.concatenate(out, 1)


def loaded():
    import loaded_storms as L
    assert (RES / "loaded_storms.json").exists() and "loaded" not in json.loads((RES / "one_equation.json").read_text()), "after the registered reading, once"
    save("loaded", L.reading(["QO s1", "AsymODE s1", "none s1"], ("QO s1", "none s1"), (), extra={"QO s1": t90_folds}))


def asked(F0, n, d, only=None, ms=(1.0, 2.0)):
    """paths of the next 48 hours with m times the crews (load over m), and for the storm shrunk to 1/m (outage history, outages now, outages around and the model's own damage rate over m)"""
    import screen
    import torch
    from asymode import gcrk_train as G
    from asymode.asym_host import stock_path_open
    Fs = screen.attach_open(screen.shift_origin(F0, d), "v1D", d); names = [str(c) for c in F0["recovery_features"]]; hc = [names.index(c) for c in screen.HIST]; full, seen = F0["y_full"][:, d:d + 72].astype(np.float64), F0["obs_full"][:, d:d + 72].astype(bool); out = {w: {m: np.full((n, 48), np.nan) for m in ms} for w in ("crews", "storm")}
    for k, dev, held in folds():
        if only not in (None, k): continue
        e = engine(Fs, k); sc = e.model.rest.B_SCALE
        for m in ms:
            for w in ("crews", "storm"):
                S = dict(Fs)
                if w == "storm": S["xr"] = S["xr"].copy(); S["xr"][:, :, hc] = screen.hist_features(full / m, seen)[:, None, :].astype(np.float32); S["y0"] = S["y0"] / np.float32(m); S["queue"] = dict(S["queue"], base=S["queue"]["base"] / np.float32(m))
                with torch.no_grad():
                    b = G.make_batch(S, held, e.stats, e.nodes); o = e.model(b, diagnostics=False); q = b["queue"]; c = m if w == "crews" else 1.0; u = o["u"] / m if w == "storm" else o["u"]
                    P = stock_path_open(u, o["r"], b["y0"], sc * e.model.rest.theta_l / c, sc * e.model.rest.theta_b / c, q["base"], q["w"], q["ring"], q["dst"], q["src"])
                out[w][m][held] = P.numpy()[:, :48]
    return out


def price():
    ctx = E.setup(); n, F0 = ctx["n"], ctx["F0"]; cu = F0["cust"].astype(float) / F0["pi_c"].astype(float) * ctx["w"].astype(float) / np.maximum(ctx["w"].astype(float), 1e-12); g, C = ctx["g"], ctx["counts"]; K = len(ctx["keys"]); R = {}
    for d in E.ORIGINS:
        o = asked(F0, n, d); H = {(w, m): cu * v.sum(1) for w in o for m, v in o[w].items()}; ok = ~np.isnan(H["crews", 1.0]); s = lambda h: np.bincount(g[ok], h[ok], K); a, b, c = s(H["crews", 1.0]), s(H["crews", 2.0]), 2 * s(H["storm", 2.0]); f = lambda x: [float(1 - x.sum() / a.sum()), *map(float, np.quantile(1 - (C @ x) / (C @ a), [.025, .975]))]; R[f"+{d}"] = dict(asked_for_the_crews=f(b), asked_for_half_the_storm=f(c)); print("+%d h: twice the crews save" % d, "%.1f%% [%.1f, %.1f]" % tuple(100 * x for x in f(b)), "| through a storm of half the size", "%.1f%% [%.1f, %.1f]" % tuple(100 * x for x in f(c)), flush=True)
    save("price", R)


def smaller():
    """report only: restoration times for the storm shrunk by 1, 1.25, 1.5, 2, stored where exchange_us.py keeps those of the other models"""
    sys.argv = ["exchange_us.py", "predict", "ode"]                              # keeps LightGBM out: it must not follow torch in one process
    import exchange_us as X
    ctx = E.setup(); n = ctx["n"]; T = np.full((len(X.MS), 4, n), np.nan); V = T.copy()
    for j, d in enumerate(E.ORIGINS):
        o = asked(ctx["F0"], n, d, ms=X.MS)["storm"]
        for i, m in enumerate(X.MS): ok = ~np.isnan(o[m]).any(1); T[i, j, ok] = E.t90_of(o[m][ok], ctx["org"][j]["y0"][ok] / m); V[i, j, ok] = o[m][ok].sum(1)
        print("origin", d, "done", flush=True)
    np.savez_compressed(X.OUTD / "QO_s1.npz", T=T.reshape(len(X.MS), -1).astype(np.float32), V=V.reshape(len(X.MS), -1).astype(np.float32))


def response(B=200):
    """report only: hours for a storm 1% larger, as told by the literal equation and by the fixed load (same seed), beside the records; regression, weights and draws of exchange_us.read"""
    import exchange_us as X
    ctx = E.setup(); To, S = E.pooled_obs(ctx); Z, D = X.covariates(ctx); W = ctx["W4"]; H = {k: [np.load(X.OUTD / f"{f}.npz")["T"]] for k, f in (("literal equation s1", "QO_s1"), ("fixed load s1", "RKM_s1"))}; ok = S & np.isfinite(Z).all(1) & np.all([np.isfinite(v[0]).all(0) for v in H.values()], 0); C = X.boot(ctx, B)[:, ok]; H = {k: [v[0][:, ok].astype(float)] for k, v in H.items()}; R = dict(rows=int(ok.sum()))
    for name, w in (("design weights", W[ok]), ("every case once", np.ones(int(ok.sum())))):
        v, z, across = X.job((To[ok], Z[ok], D[ok], w, H, C, None)); q = lambda x, y, a: [float(x), *map(float, np.quantile(y, [a, 1 - a]))]; R[name] = dict(records=q(v[0], z[:, 0], .025), **{k: dict(smaller_storm=q(v[i], z[:, i], .025), minus_records_90=q(v[i] - v[0], z[:, i] - z[:, 0], .05), across_storms=across[k]) for i, k in enumerate(H, 1)}); print(name, json.dumps(R[name]), flush=True)
    save("response", R)


if __name__ == "__main__": {"edges": edges, "smoke": smoke, "dev": dev, "loaded": loaded, "new": new, "price": price, "smaller": smaller, "response": response}[sys.argv[1]](*sys.argv[2:])
