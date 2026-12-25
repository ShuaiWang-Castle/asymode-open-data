"""What each US model says about more crews, beside what the records say (exploratory; development storms, stored fits, one training seed; every version is printed).

By the exchange (Theorem 2) 1% more crews shorten the hours to 90% restored by as many per cent as a storm 1% larger lengthens them. The second number is
measured in the records (exchange_us.py, "design weights"). Here the models with and without the three asymmetries are asked for m times the crews directly:
  load       crews share the load: the load is divided by m (in models without a ceiling: the outage inputs, own and around, divided by m)
  speed      crews speed up every repair: r times m (models without a ceiling)
  storm      the storm shrunk to 1/m: outage inputs, outages now and new damage divided by m

usage: python us_advice.py predict | read [draws]"""
from __future__ import annotations

import json
import sys

import numpy as np

import new_storms  # noqa: F401  (puts the project's folders on the path)
import evidence as E
from evidence import RUNS
from probe import RES, folds

MS = (1.0, 1.25, 1.5, 2.0)
OUTD = E.CACHE / "advice"
#  name: label, arm, asym_off kind, kind of load
MODELS = {"AsymODE": ("v1r48_open_s1", "W+Cin+QO", None, "open"), "no populations": ("v1r48_opensir_s1", "W+Cin+QO", "population", "open"), "no inputs": ("v1r48_openinp_s1", "W+Cin+QOb", "inputs", "open"),
          "no rates s1": ("v1r48_binfm_s1", "W+Cin", None, "plain"), "no rates s2": ("v1r48_binfm_s2", "W+Cin", None, "plain"), "none": ("v1r48_symm_s1", "W+Cin", "all", "plain")}
STORED = {"AsymODE": "path_QO_s1", "none": "path_none_s1"}


def hourly():
    """the three hourly input arrays as memory-mapped files (the machine is short of memory)"""
    from pathlib import Path
    import screen
    D = Path(OUTD / "hourly"); D.mkdir(parents=True, exist_ok=True); z = np.load(screen.DATA["v1D"])
    for k in ("xu", "xr", "xo"):
        if not (D / f"{k}.npy").exists(): np.save(D / f"{k}.npy", z[k])
    return {k: np.load(D / f"{k}.npy", mmap_mode="r") for k in ("xu", "xr", "xo")}, {k: z[k] for k in z.files if k not in ("xu", "xr", "xo")}


def origin(L, d):
    """what depends on the origin only: outages now, outage history for each m, outages around, edges (screen.shift_origin, attach_open)"""
    import screen
    P = screen.ROOT / "data" / "interim" / "panel_v1"; zb, q = np.load(P / "burden_v1D.npz"), np.load(P / "queue_v1D.npz"); assert all(np.array_equal(v["fips"], L["fips"]) and np.array_equal(v["system"], L["system"]) for v in (zb, q))
    y, ok = L["y_full"].astype(np.float64), L["obs_full"].astype(bool); return dict(y0=np.where(ok[:, 71 + d], y[:, 71 + d], 0.0).astype(np.float32), hist={m: screen.hist_features(y[:, d:d + 72] / m, ok[:, d:d + 72]).astype(np.float32) for m in MS}, burden=zb["rings"][:, int(zb["col_origin"]) + d - 1].astype(np.float32), edges={k: q[k] for k in ("dst", "src", "ring", "w")})


def inputs(X, L, O, rows, d, off, load, m):
    """the rows' features at origin +d with the outage history and the load divided by m; y0 stays"""
    import screen
    names = [str(c) for c in L["recovery_features"]]; F = {k: v[rows] if isinstance(v, np.ndarray) and len(v) == len(L["y0"]) else v for k, v in L.items() if k not in ("y_full", "obs_full")}
    for k in X: v = np.asarray(X[k][rows]); F[k] = np.concatenate([v[:, d:], np.repeat(v[:, -1:], d, 1)], 1) if d else v.copy()
    F["xr"][:, :, [names.index(c) for c in screen.HIST]] = O["hist"][m][rows][:, None, :]; F["y0"] = O["y0"][rows]
    if load == "open":
        F = screen.asym_off(F, off) if off else F; at = np.full(len(L["y0"]), -1, np.int64); at[rows] = np.arange(len(rows)); q = O["edges"]; ds, sr = at[q["dst"]], at[q["src"]]; g = (ds >= 0) & (sr >= 0)
        F["queue"] = dict(m0=F["y0"], base=np.nan_to_num(O["burden"][rows]), dst=ds[g], src=sr[g], ring=q["ring"][g], w=q["w"][g]); return F
    b = O["burden"][rows] / np.float32(m)
    if off: return screen.asym_off(F, off, b)
    F["xr"] = np.concatenate([F["xr"], np.log1p(100.0 * b)[:, None, :].repeat(F["xr"].shape[1], 1).astype(np.float32)], -1); F["xr_extra"] = 3; return F


def path(e, b, load, per_crew=1.0, speed=1.0, storm=1.0):
    """the model's path; per_crew divides the load under the ceiling, speed multiplies the repair rate, storm divides outages now, load and new damage"""
    import torch
    from torch.nn import functional as F
    from asymode.asym_host import BKG_CAP, U_CAP, stock_path_loop, stock_path_open_off, stock_path_sir
    o = e.model(b, diagnostics=False); M = e.model; y0 = b["y0"] / storm; eps = None if M.seed_raw is None else F.softplus(M.seed_raw) / storm; u = o["u"] if eps is not None else o["u"] / storm; r = (speed * o["r"]).clamp(max=1.0)
    if load == "plain": return o["P"], (stock_path_loop(u, r, y0) if eps is None else stock_path_sir(u, r, y0, u.new_zeros(()), torch.zeros_like(y0), eps))
    q = b["queue"]; sc = M.rest.B_SCALE; ku = M.rest.U_SCALE * M.rest.theta_u if M.rest.side == "open both" else None
    return o["P"], stock_path_open_off(u, r, y0, sc * M.rest.theta_l / per_crew, sc * M.rest.theta_b / per_crew, q["base"] / storm, q["w"], q["ring"], q["dst"], q["src"], eps=eps, ku=ku, cap=U_CAP + BKG_CAP)


def predict():
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(1); OUTD.mkdir(exist_ok=True); X, L = hourly(); n = len(L["y0"]); Os = [origin(L, d) for d in E.ORIGINS]
    for name, (lab, arm, off, load) in MODELS.items():
        f = OUTD / f"{name.replace(' ', '_')}.npz"
        if f.exists(): print(name, "there"); continue
        ways = ("load", "storm") if load == "open" else ("load", "speed", "storm"); T = {w: np.full((len(MS), 4, n), np.nan, np.float32) for w in ways}; worst = 0.0; P1 = np.full((4, n, 48), np.nan, np.float32)
        for k, dev, held in folds():
            ck = torch.load(RUNS / lab / f"fold{k:02d}" / "final.pt", weights_only=False); e = None
            for j, d in enumerate(E.ORIGINS):
                y = Os[j]["y0"][held].astype(float); base = None; ix = np.arange(len(held))
                for i, m in enumerate(MS):
                    F = inputs(X, L, Os[j], held, d, off, load, m)
                    if e is None:
                        e = G.Engine(F, np.arange(64), None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]; e.model.eval()
                        if e.model.rest is not None: e.model.rest.open = True
                    with torch.no_grad():
                        s = G.make_batch(F, ix, e.stats, e.nodes); base = s if m == 1 else base
                        if load == "open": ref, p = path(e, base, load, per_crew=m); out = {"load": p}
                        else: ref, p = path(e, base, load, speed=m); out = {"speed": p, "load": path(e, s, load)[1]}
                        if m == 1: worst = max(worst, float((ref - p).abs().max())); P1[j, held] = ref.numpy()[:, :48]
                        out["storm"] = path(e, s, load, storm=m)[1]
                    for w, v in out.items(): T[w][i, j, held] = E.t90_of(v.numpy()[:, :48].astype(float), y / (m if w == "storm" else 1.0))
            print(" ", name, "fold", k, flush=True)
        note = ""
        if name in STORED: ref = np.load(E.CACHE / f"{STORED[name]}.npy").reshape(4, n, 48); note = "; from the stored paths %.1e" % float(np.nanmax(np.abs(ref - P1)))
        np.savez_compressed(f, **{w: v.reshape(len(MS), -1) for w, v in T.items()}); print(name, "done; largest difference from the model's own path at m = 1: %.1e" % worst + note, flush=True)


def read(B=100):
    sys.argv = ["exchange_us.py", "read"]; assert "torch" not in sys.modules     # LightGBM comes in here: never in one process with torch
    import exchange_us as X
    ctx = E.setup(); To, S = E.pooled_obs(ctx); Z, D = X.covariates(ctx); W = ctx["W4"]; H = {}
    for name in MODELS:
        z = np.load(OUTD / f"{name.replace(' ', '_')}.npz")
        for w in z.files: H[f"{name}: {w}"] = [z[w]]
    ok = S & np.isfinite(Z).all(1) & np.all([np.isfinite(v[0]).all(0) for v in H.values()], 0); C = X.boot(ctx, int(B))[:, ok]; H = {k: [v[0][:, ok].astype(float)] for k, v in H.items()}; q = lambda x, y, a: [float(x), *map(float, np.quantile(y, [a, 1 - a]))]  # noqa: E731
    v, z, across = X.job((To[ok], Z[ok], D[ok], W[ok], H, C, None)); R = dict(rows=int(ok.sum()), draws=int(B), records=q(v[0], z[:, 0], .025)); print("rows", R["rows"], "records: a storm 1% larger takes longer by (%)", np.round(R["records"], 2))
    gap = lambda i: (abs(v[i] - v[0]), np.abs(z[:, i] - z[:, 0])); g0 = gap(1); assert next(iter(H)) == "AsymODE: load"  # noqa: E731
    for i, k in enumerate(H, 1):
        g = gap(i); R[k] = dict(shorter=q(v[i], z[:, i], .025), minus_records=q(v[i] - v[0], z[:, i] - z[:, 0], .025), minus_asymode=q(v[i] - v[1], z[:, i] - z[:, 1], .025), further_from_the_records_than_asymode=q(g[0] - g0[0], g[1] - g0[1], .025), across_storms=across[k])
        print(f"  {k:24s} shorter by", np.round(R[k]["shorter"], 2), "| minus the records", np.round(R[k]["minus_records"], 2), "| minus AsymODE's own answer", np.round(R[k]["minus_asymode"], 2), "| further from the records than it by", np.round(R[k]["further_from_the_records_than_asymode"], 2))
    (RES / "us_advice.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"predict": predict, "read": read}[sys.argv[1]](*sys.argv[2:])
