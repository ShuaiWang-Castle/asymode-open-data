"""G1: ML-family baselines (notes/ML_FAMILY_BASELINES_SCOPE_20261215_ZH.md, registered before any fit).

Trajectory forecasters trained like the restoration-kernel model (origin +48 h, 144 rollout hours, L1 loss on observed
hours with the design weights, the host's input standardisation), transferred to the four origins, 90% restoration
time read from the first 48 h:
  GRU   per-county encoder-decoder (static encoder -> initial state; GRU decoder over the hourly host inputs and its own
        previous prediction; output = sigmoid(logit(y0) + delta), i.e. persistence at initialisation)
  GRUb  GRU + the three burden rings at the origin (log1p(100 b)) as static inputs
  GNN   diffusion-graph GRU: the gates read [h, A1 h, A2 h, A3 h], A_k the row-normalised adjacency of the storm's panel
        counties in distance ring k (0-50, 50-150, 150-300 km between county centroids); a storm's counties roll out jointly
  GNNb  GNN + the burden rings as static inputs
Neural survival models pooled over the four origins like AFT (nested CV over storm families):
  DH / DHb  discrete-time hazard MLP over 48 hourly intervals, right-censored beyond 48 h; prediction = median

    python ml_family.py fit <GRU|GRUb|GNN|GNNb> <1-5|xb> [smoke]
    python ml_family_dh.py <cv|xb> [smoke]       (DH / DHb; a separate process because it needs LightGBM's feature code,
                                                  and LightGBM and torch crash together unless LightGBM loads first)
    python ml_family.py score
T6 (notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md, registered before any fit): the same hosts without burden input, wrapped in the
origin-fixed burden as a time change of the trajectory, p(t) = p_host(g t), g = 1 / (1 + sum_k kappa_k b_k)
  GRUt / GNNt     real ring burden;  GRUtp / GNNtp  burden rows permuted over county-events (screen.attach_burden's null)
    python ml_family.py fit <GRUt|GNNt|GRUtp|GNNtp|GRUb|GNNb> xb [smoke] [seed=N]
    python ml_family.py score_t6 [seed]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from evidence import CACHE, ORIGINS, RES, ROOT, mae, pooled_obs, setup, t90_of
from probe import folds

TRAJ = ("GRU", "GRUb", "GNN", "GNNb")
CLOCK = ("GRUt", "GNNt", "GRUtp", "GNNtp")               # T6 wrapped hosts
B_SCALE, LR_CLOCK, PERM_SEED = 100.0, 3e-3, 20261002     # as the restoration kernel (kappa = 100 theta, lr 3e-3) and its null
DHS = ("DH", "DHb")
HID, LR, MAX_STEPS, EVAL_EVERY, STORMS_PER_STEP, SEED, D_TRAIN, T_ROLL = 64, 1e-3, 800, 50, 20, 0, 48, 144
RING_KM = (50, 150, 300)
DH_HIDDEN, DH_WD, DH_STEPS, DH_LR = (16, 64), (1e-4, 1e-2), 300, 1e-2
torch.set_num_threads(2)


def inner_splits(units_tr, fam_u, k_outer, seed=20261211):
    """Verbatim copy of baselines.inner_splits (same SEED): 4 inner folds over the training units, by storm family."""
    fams = np.unique(fam_u[units_tr]); rng = np.random.default_rng(seed + k_outer); rng.shuffle(fams)
    size = {f: int((fam_u[units_tr] == f).sum()) for f in fams}; load = np.zeros(4); grp = {}
    for f in sorted(fams, key=lambda f: -size[f]):
        g = int(np.argmin(load)); grp[f] = g; load[g] += size[f]
    return np.array([grp[f] for f in fam_u[units_tr]])


# ---------------------------------------------------------------- graph among a storm's panel counties
def centroids(fips):
    import pandas as pd
    st = pd.read_parquet(ROOT / "data" / "interim" / "panel_v1" / "county_statics_v1.parquet")[["fips", "lat", "lon"]]
    m = {str(f): (float(a), float(b)) for f, a, b in zip(st["fips"], st["lat"], st["lon"])}
    return np.array([m.get(str(f), (np.nan, np.nan)) for f in fips])


def storm_edges(ll):
    """Per ring: (dst, src, weight) among the rows of one storm (local indices), row-normalised within the ring."""
    lat, lon = np.radians(ll[:, 0]), np.radians(ll[:, 1])
    a = np.sin((lat[:, None] - lat[None]) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2
    D = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1))); np.fill_diagonal(D, np.inf)
    out, lo = [], 0.0
    for hi in RING_KM:
        M = (D >= lo) & (D < hi); deg = M.sum(1); dst, src = np.nonzero(M)
        out.append((dst, src, 1.0 / np.maximum(deg[dst], 1))); lo = hi
    return out


class Graph:
    """Storms of a unit set; edges assembled per minibatch of storms."""

    def __init__(self, units, event, ll):
        self.units = np.asarray(units); ev = np.asarray(event)[self.units]
        self.storms = []
        for e in np.unique(ev):
            loc = np.where(ev == e)[0]
            self.storms.append((loc, storm_edges(ll[self.units[loc]])))

    def batch(self, which):
        """Local row indices (into self.units) of the chosen storms and their edges re-indexed to the batch."""
        rows, edges, off = [], [[], [], []], 0
        acc = [([], [], []) for _ in RING_KM]
        for s in which:
            loc, E = self.storms[s]
            rows.append(loc)
            for k, (d, src, w) in enumerate(E):
                acc[k][0].append(d + off); acc[k][1].append(src + off); acc[k][2].append(w)
            off += len(loc)
        rows = np.concatenate(rows); N = len(rows)
        edges = [torch.sparse_coo_tensor(torch.as_tensor(np.stack([np.concatenate(a[0]), np.concatenate(a[1])]), dtype=torch.long),
                                         torch.as_tensor(np.concatenate(a[2]), dtype=torch.float32), (N, N)).coalesce() for a in acc]
        return rows, edges


def propagate(h, A):
    """A h for one ring: A[d, s] = 1 / deg(d) for s in ring of d (sparse; same as summing h[s] w over the edges)."""
    return torch.sparse.mm(A, h)


# ---------------------------------------------------------------- trajectory model
class Traj(nn.Module):
    def __init__(self, dx, ds, graph, H=HID):
        super().__init__()
        self.graph = graph; g = 1 + (len(RING_KM) if graph else 0)
        self.enc = nn.Sequential(nn.Linear(ds, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh())
        self.zr = nn.Linear(dx + 1 + g * H, 2 * H)
        self.c = nn.Linear(dx + 1 + g * H, H)
        self.out = nn.Linear(H, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)     # persistence at initialisation

    def agg(self, h, edges):
        return torch.cat([h] + [propagate(h, e) for e in edges], -1) if self.graph else h

    def forward(self, xs, xt, y0, edges, T):
        """xs [B, ds] static; xt [B, T, dx] hourly inputs over the rollout; y0 [B] stock at the origin."""
        h = self.enc(xs); base = torch.logit(y0.clamp(1e-4, 1 - 1e-4))[:, None]; p = y0[:, None]; P = []
        for t in range(T):
            x = torch.cat([xt[:, t], p], -1)
            z, r = torch.sigmoid(self.zr(torch.cat([x, self.agg(h, edges)], -1))).chunk(2, -1)
            c = torch.tanh(self.c(torch.cat([x, self.agg(r * h, edges)], -1)))
            h = (1 - z) * h + z * c
            p = torch.sigmoid(base + self.out(h)); P.append(p)
        return torch.cat(P, -1)


class Clock(nn.Module):
    """T6: the origin-fixed ring burden as a time change of the host's trajectory. p(t) = p_host(g t) on the hourly grid
    (p_host(0) = y0, linear interpolation), g = 1 / (1 + sum_k kappa_k b_k) <= 1, kappa = B_SCALE theta, theta >= 0
    (clamped after every step) and 0 at the start, so the wrapped host equals the host at step 0."""

    def __init__(self, host):
        super().__init__()
        self.host = host; self.theta = nn.Parameter(torch.zeros(len(RING_KM)))

    def kappa(self):
        return B_SCALE * self.theta.clamp_min(0.0)

    def forward(self, xs, xt, y0, edges, T, b):
        P = self.host(xs, xt, y0, edges, T)
        g = 1.0 / (1.0 + b @ self.kappa())
        Pe = torch.cat([y0[:, None], P], -1)
        tau = g[:, None] * torch.arange(1, T + 1, dtype=P.dtype)[None, :]
        lo = tau.floor().long().clamp(0, T - 1); w = tau - lo.to(P.dtype)
        return (1 - w) * Pe.gather(1, lo) + w * Pe.gather(1, lo + 1)


def clock_burden(d, perm):
    b = burden_at(d)
    return b[np.random.default_rng(PERM_SEED).permutation(len(b))] if perm else b


def tensors(Fs, units, stats, burden, clock_b=None):
    """Static and hourly inputs with the host's standardisation (gcrk_train.make_batch) for the given units."""
    from asymode import gcrk_train as G
    b = G.make_batch(Fs, units, stats)
    y0 = b["y0"]
    import screen
    names = [str(c) for c in Fs["recovery_features"]]
    hist = b["xr"][:, 0, [names.index(c) for c in screen.HIST]]          # the five pre-origin outage-history inputs (constant in the window)
    xs = [b["geo"], b["ctx"], y0[:, None], torch.log(y0.clamp_min(1e-4))[:, None], hist]
    if burden is not None:
        xs.append(torch.as_tensor(np.log1p(100.0 * burden[units]), dtype=torch.float32))
    xt = torch.cat([b["xu"][:, 72:], b["xr"][:, 72:], b["xo"][:, 72:]], -1)
    D = dict(xs=torch.cat(xs, -1), xt=xt, y0=y0, y=b["y"], m=b["m"], mt=b.get("m_train", b["m"]))
    if clock_b is not None:
        D["bc"] = torch.as_tensor(clock_b[units], dtype=torch.float32)
    return D


def burden_at(d):
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz")
    return np.nan_to_num(zb["rings"][:, int(zb["col_origin"]) + d - 1, :].astype(np.float64))


def split_of(where):
    if where == "xb":
        from extrapolation import xb_split
        return xb_split()
    for k, dev, held in folds():
        if str(k) == str(where):
            return dev, held
    raise ValueError(where)


def predict(model, D, graph, T, chunk_storms=40):
    """Joint rollout of all storms of a unit set (chunks of storms; storms are disconnected components)."""
    P = np.full((len(graph.units), T), np.nan, np.float32)
    S = np.arange(len(graph.storms))
    with torch.no_grad():
        for i in range(0, len(S), chunk_storms):
            rows, edges = graph.batch(S[i:i + chunk_storms])
            extra = (D["bc"][rows],) if "bc" in D else ()
            P[rows] = model(D["xs"][rows], D["xt"][rows, :T], D["y0"][rows], edges, T, *extra).numpy()
    return P


def fit(arm: str, where: str, *opts: str) -> None:
    """Inner early stopping on a quarter of the training families, then REFIT on all training families for the selected
    number of steps (as the host's protocol, gcrk_train), then export T90 at the four origins for the held-out units.
    opts: "smoke", "seed=N" (T6 replication; seed 0 keeps G1's tags)."""
    import screen
    from asymode import gcrk_train as G
    t0 = time.time(); smoke = "smoke" in opts
    sd = int(next((o.split("=")[1] for o in opts if o.startswith("seed=")), SEED))
    ctx = setup(); F0 = ctx["F0"]; n = ctx["n"]; fam_u = ctx["fam"]
    dev, held = split_of(where); ll = centroids(F0["fips"]); ev = np.asarray(F0["event"]).astype(str)
    graph, use_b = arm.startswith("GNN"), arm.endswith("b")
    clock, perm = arm in CLOCK, arm.endswith("tp")
    assert not clock or where == "xb", "T6: XB split only"
    g_u = inner_splits(dev, fam_u, 0 if where == "xb" else int(where))
    fit_u, val_u = dev[g_u != 0], dev[g_u == 0]
    Fs = screen.shift_origin(F0, D_TRAIN); B48 = burden_at(D_TRAIN) if use_b else None
    C48 = clock_burden(D_TRAIN, perm) if clock else None
    max_steps = 4 if smoke else MAX_STEPS; every = 2 if smoke else EVAL_EVERY
    j48 = ORIGINS.index(D_TRAIN); o48 = ctx["org"][j48]

    def train(units, steps, val=None):
        Ff = screen.design_weighted(Fs, units, l1=True); st = G.fit_stats(Ff, units)
        D = tensors(Ff, units, st, B48, C48); gr = Graph(units, ev, ll)
        torch.manual_seed(sd); rng = np.random.default_rng(sd)
        model = Traj(D["xt"].shape[-1], D["xs"].shape[-1], graph)
        if clock:
            model = Clock(model)
            opt = torch.optim.Adam([{"params": model.host.parameters(), "lr": LR}, {"params": [model.theta], "lr": LR_CLOCK}])
        else:
            opt = torch.optim.Adam(model.parameters(), lr=LR)
        best, trace = (np.inf, 0, None), []
        if val is not None:
            Dv = tensors(Ff, val, st, B48, C48); gv = Graph(val, ev, ll)
        for step in range(1, steps + 1):
            which = rng.choice(len(gr.storms), size=min(STORMS_PER_STEP, len(gr.storms)), replace=False)
            rows, edges = gr.batch(which)
            extra = (D["bc"][rows],) if clock else ()
            P = model(D["xs"][rows], D["xt"][rows], D["y0"][rows], edges, T_ROLL, *extra)
            mt = D["mt"][rows]; loss = ((P - D["y"][rows]).abs() * mt).sum() / mt.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
            if clock:
                with torch.no_grad():
                    model.theta.clamp_(min=0.0)
            if val is not None and step % every == 0:
                Pv = predict(model, Dv, gv, 48); Tv = t90_of(Pv.astype(float), Dv["y0"].numpy().astype(float))
                sel = o48["sel"][val] & np.isfinite(Tv)
                e = float(np.average(np.abs(Tv - o48["To"][val])[sel], weights=ctx["w"][val][sel])) if sel.any() else np.inf
                trace.append((step, e))
                if e < best[0]:
                    best = (e, step, None)
                print(f"  [{arm} {where}] step {step} train L1 {float(loss.detach()):.5f}", flush=True)   # validation value not printed (smoke rule)
        return model, st, best, trace

    _, _, best, trace = train(fit_u, max_steps, val_u)
    steps_star = max(best[1], every)
    model, st, _, _ = train(dev, steps_star)
    out = {}
    for d in ORIGINS:
        Fe = screen.shift_origin(F0, d); Bd = burden_at(d) if use_b else None
        D = tensors(Fe, held, st, Bd, clock_burden(d, perm) if clock else None); gh = Graph(held, ev, ll)
        P = predict(model, D, gh, 48)
        T = np.full(n, np.nan); T[held] = t90_of(P.astype(float), Fe["y0"][held].astype(float)); out[d] = T
    tag = f"ml_{arm}_{'xb' if where == 'xb' else 'f' + str(where)}{f'_s{sd}' if sd != SEED else ''}{'_smoke' if smoke else ''}"
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE / f"{tag}.npz", held=held, **{f"T{d}": out[d] for d in ORIGINS})
    meta = dict(arm=arm, where=where, steps_selected=int(steps_star), inner_trace=[(int(s), float(e)) for s, e in trace],
                fit_units=int(len(fit_u)), val_units=int(len(val_u)), dev_units=int(len(dev)), held_units=int(len(held)),
                params=int(sum(p.numel() for p in model.parameters())), seconds=round(time.time() - t0, 1), smoke=smoke, seed=sd,
                **({"kappa": model.kappa().detach().tolist()} if clock else {}))
    (CACHE / f"{tag}.json").write_text(json.dumps(meta) + "\n")
    print(f"[{arm} {where}] done: selected {steps_star} steps, {meta['params']} parameters, {meta['seconds']} s", flush=True)


# ---------------------------------------------------------------- readings (only after every fit has finished)
def traj_pooled(arm, where_list, n):
    T = {d: np.full(n, np.nan) for d in ORIGINS}
    for w_ in where_list:
        z = np.load(CACHE / f"ml_{arm}_{w_}.npz"); h = z["held"]
        for d in ORIGINS:
            T[d][h] = z[f"T{d}"][h]
    return np.concatenate([T[d] for d in ORIGINS])


def score() -> None:
    import extrapolation as X
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    res = {"design": "registered (notes/ML_FAMILY_BASELINES_SCOPE_20261215_ZH.md)"}
    ML = TRAJ + DHS
    # in distribution (five event folds)
    T = {"RKM": np.concatenate([np.load(CACHE / f"v1r48_rkm_s0_d{d}.npy") for d in ORIGINS])}
    for a in TRAJ:
        T[a] = traj_pooled(a, [f"f{k}" for k in range(1, 6)], n)
    for a in DHS:
        T[a] = np.load(CACHE / f"ml_{a}_cv.npy")
    ok = SEL & np.all([np.isfinite(v) for v in T.values()], 0)
    keys, g, counts = X.boot(ctx["R4"], ctx["F4"], ok)
    AE = {a: np.abs(v - To) for a, v in T.items()}
    G = lambda a, b, sub: X.gain(AE[a], AE[b], sub, W, g, counts)  # noqa: E731
    m_in = {a: mae(AE[a], ok, W) for a in AE}; best_in = min(ML, key=lambda a: m_in[a])
    gb = G("RKM", best_in, ok)
    res["in_distribution"] = {"rows": int(ok.sum()), "mae_w": m_in, "best_ml": best_in, "G1b": gb,
                              "G1b_reading": ("BETTER" if gb[1] > 0 else "NON-INFERIOR" if gb[1] > -0.10 else "WORSE" if gb[2] < 0 else "INCONCLUSIVE"),
                              "RKM_vs": {a: G("RKM", a, ok) for a in ML},
                              "GNN_vs_GRU": G("GNN", "GRU", ok), "GRUb_vs_GRU": G("GRUb", "GRU", ok), "DHb_vs_DH": G("DHb", "DH", ok)}
    # XB (held-out extreme families)
    dev, held = X.xb_split(); ar = np.arange(n); U4 = np.tile(ar, 4); HO = np.isin(U4, held) & SEL
    b4 = np.concatenate([X.rings(d)[:, 1] for d in ORIGINS]); trmax = float(b4[np.isin(U4, dev) & SEL].max())
    from evidence import t90_of as t90f
    Tx = {}
    t = []
    for j, d in enumerate(ORIGINS):
        z = np.load(CACHE / f"xb_RKM_d{d}.npz"); h = z["held"]; y0 = ctx["org"][j]["y0"]
        P = np.full((n, 48), np.nan); P[h] = z["P"]; tt = np.full(n, np.nan); tt[h] = t90f(P[h], y0[h]); t.append(tt)
    Tx["RKM"] = np.concatenate(t)
    for a in TRAJ:
        Tx[a] = traj_pooled(a, ["xb"], n)
    for a in DHS:
        Tx[a] = np.load(CACHE / f"ml_{a}_xb.npy")
    okx = HO & np.all([np.isfinite(v) for v in Tx.values()], 0)
    keys, gx, cx = X.boot(ctx["R4"], ctx["F4"], okx)
    AEx = {a: np.abs(v - To) for a, v in Tx.items()}
    Gx = lambda a, b, sub: X.gain(AEx[a], AEx[b], sub, W, gx, cx)  # noqa: E731
    m_x = {a: mae(AEx[a], okx, W) for a in AEx}; best_x = min(ML, key=lambda a: m_x[a])
    bcl = np.digitize(b4, [0.05, trmax]); beyond = okx & (bcl == 2)
    ga, gc = Gx("RKM", best_x, beyond), Gx("RKM", best_x, okx)
    rd = lambda v: "PASS" if v[1] > 0 else "FAIL" if v[2] < 0 else "TIE"  # noqa: E731
    res["xb"] = {"rows": int(okx.sum()), "beyond_rows": int(beyond.sum()), "training_max": trmax, "mae_w": m_x, "best_ml": best_x,
                 "G1a": ga, "G1a_reading": rd(ga), "G1c": gc, "G1c_reading": rd(gc),
                 "by_bin_mae_w": {nm: {a: mae(AEx[a], okx & (bcl == k), W) for a in AEx} for k, nm in enumerate(("b<0.05", "mid", "beyond"))},
                 "RKM_vs_by_bin": {nm: {a: Gx("RKM", a, okx & (bcl == k)) for a in ML} for k, nm in enumerate(("b<0.05", "mid", "beyond"))},
                 "bias_h": {a: float(np.average((Tx[a] - To)[okx], weights=W[okx])) for a in Tx},
                 "not_reached_w": {a: float(np.average(Tx[a][okx] >= 49, weights=W[okx])) for a in Tx} | {"observed": float(np.average(To[okx] >= 49, weights=W[okx]))}}
    res["params"] = {a: json.loads((CACHE / f"ml_{a}_f1.json").read_text())["params"] for a in TRAJ}
    (RES / "ml_family.json").write_text(json.dumps(res, indent=1) + "\n")
    print("in distribution:", {a: round(v, 2) for a, v in m_in.items()}, "| best ML", best_in, "| G1-b", fmt(gb), res["in_distribution"]["G1b_reading"])
    print("XB:", {a: round(v, 2) for a, v in m_x.items()}, "| best ML", best_x, "| G1-a (beyond)", fmt(ga), rd(ga), "| G1-c", fmt(gc), rd(gc))


def score_t6(seed: str = "0") -> None:
    """T6 readings (only after every T6 fit of the seed has finished): XB held-out rows as G1, beyond = G1's "beyond" bin."""
    import extrapolation as X
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W = ctx["W4"]; sd = int(seed)
    fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
    rd = lambda v: "PASS" if v[1] > 0 else "FAIL" if v[2] < 0 else "TIE"  # noqa: E731
    dev, held = X.xb_split(); U4 = np.tile(np.arange(n), 4); HO = np.isin(U4, held) & SEL
    b4 = np.concatenate([X.rings(d)[:, 1] for d in ORIGINS]); trmax = float(b4[np.isin(U4, dev) & SEL].max())
    sfx = "" if sd == SEED else f"_s{sd}"
    Tx = {}
    t = []
    for j, d in enumerate(ORIGINS):
        z = np.load(CACHE / f"xb_RKM_d{d}.npz"); h = z["held"]; y0 = ctx["org"][j]["y0"]
        P = np.full((n, 48), np.nan); P[h] = z["P"]; tt = np.full(n, np.nan); tt[h] = t90_of(P[h], y0[h]); t.append(tt)
    Tx["RKM"] = np.concatenate(t)
    for a in ("GRU", "GNN"):
        Tx[a] = traj_pooled(a, ["xb"], n)
    for a in ("GRUb", "GNNb") + CLOCK:
        Tx[a] = traj_pooled(a, [f"xb{sfx}"], n)
    aft = np.load(CACHE / "xb_AFT_burden.npy")
    okx = HO & np.all([np.isfinite(v) for v in Tx.values()], 0)
    keys, gx, cx = X.boot(ctx["R4"], ctx["F4"], okx)
    AE = {a: np.abs(v - To) for a, v in Tx.items()}; AE["AFT"] = np.abs(aft - To)
    Gx = lambda a, b, sub: X.gain(AE[a], AE[b], sub, W, gx, cx)  # noqa: E731
    bcl = np.digitize(b4, [0.05, trmax]); beyond, within = okx & (bcl == 2), okx & (bcl < 2)
    res = {"design": "registered (notes/CLOCK_CLAIMS_SCOPE_20261216_ZH.md, T6)", "seed": sd, "rows": int(okx.sum()),
           "beyond_rows": int(beyond.sum()), "within_rows": int(within.sum()), "training_max": trmax, "hosts": {}}
    for H in ("GRU", "GNN"):
        a6, n6, b6 = Gx(f"{H}t", f"{H}b", beyond), Gx(f"{H}t", f"{H}tp", beyond), Gx(f"{H}t", f"{H}b", within)
        sa = beyond & np.isfinite(aft)
        res["hosts"][H] = {"T6a": a6, "T6a_reading": rd(a6), "T6n": n6, "T6n_reading": rd(n6), "T6b": b6,
                           "T6b_reading": "NON-INFERIOR" if b6[1] > -0.10 else "NOT NON-INFERIOR",
                           "T6c": {"vs_host": Gx(f"{H}t", H, beyond), "vs_RKM": Gx(f"{H}t", "RKM", beyond), "vs_AFT": Gx(f"{H}t", "AFT", sa)},
                           "mae_beyond_w": {a: mae(AE[a], beyond, W) for a in (H, f"{H}b", f"{H}t", f"{H}tp", "RKM")},
                           "mae_within_w": {a: mae(AE[a], within, W) for a in (H, f"{H}b", f"{H}t", f"{H}tp", "RKM")},
                           "kappa": {a: json.loads((CACHE / f"ml_{a}_xb{sfx}.json").read_text()).get("kappa") for a in (f"{H}t", f"{H}tp")}}
    res["T6a_both_hosts"] = all(res["hosts"][H]["T6a_reading"] == "PASS" for H in ("GRU", "GNN"))
    res["T6n_both_hosts"] = all(res["hosts"][H]["T6n_reading"] == "PASS" for H in ("GRU", "GNN"))
    inside = okx & (b4 <= trmax); edges = np.quantile(b4[inside], [0.2, 0.4, 0.6, 0.8])
    cl = np.where(b4 > trmax, 5, np.digitize(b4, edges)); res["bins"] = []
    for k in range(6):
        s_ = okx & (cl == k)
        if s_.any():
            w = W[s_]
            res["bins"].append({"bin": k, "rows": int(s_.sum()), "b_mean_w": float(np.average(b4[s_], weights=w)),
                                "not_reached_w": {"observed": float(np.average(To[s_] >= 49, weights=w)), **{a: float(np.average(v[s_] >= 49, weights=w)) for a, v in Tx.items()}},
                                "t90_mean_w": {"observed": float(np.average(To[s_], weights=w)), **{a: float(np.average(v[s_], weights=w)) for a, v in Tx.items()}}})
    (RES / f"ml_clock_wrap{sfx}.json").write_text(json.dumps(res, indent=1) + "\n")
    for H in ("GRU", "GNN"):
        r = res["hosts"][H]
        print(f"{H}: T6-a {fmt(r['T6a'])} {r['T6a_reading']} | T6-n {fmt(r['T6n'])} {r['T6n_reading']} | T6-b {fmt(r['T6b'])} {r['T6b_reading']}"
              f" | beyond MAE {{{', '.join(f'{a}: {v:.2f}' for a, v in r['mae_beyond_w'].items())}}} | kappa {r['kappa']}", flush=True)
    print("both hosts: T6-a", res["T6a_both_hosts"], "| T6-n", res["T6n_both_hosts"], flush=True)


if __name__ == "__main__":
    _ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
    {"fit": fit, "score": score, "score_t6": score_t6}[_ARGS[0]](*_ARGS[1:])
