"""NS66 (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md, NS66 section): does the non-stationary congestion kernel (NSCK)
predict restoration curves better than the stationary ring kernel (RK) at scale? 66k independent county-episodes of sample
I (EAGLE-I 2018-2025, the R2X rows and folds of restoration_curves.py), restoration-only AsymODE in closed form:
  u(t) = exp(-lam g t),  lam = softplus(MLP[P, Z, S]) + 1e-4,  t = L - 0.5 at the 12 lags L = 1..72 h after the peak,
  RK66   g = 1 / (1 + sum_k kappa_k b_k),                 kappa_k = 100 theta_k, theta >= 0
  NS66   g = 1 / (1 + sum_k kappa_k exp(m_k(z)) b_k),     m = MLP(z) 6 -> 8 -> 3 (tanh), output zero at the start, clamp +-3
  NS66p  as NS66 with the rows of z permuted inside m only (null)
  BIN66  g = 1, the rings log1p(100 b) as plain inputs of the lam network (same information, no kernel; E3b)
b = burden rings at the peak (0-50, 50-150, 150-300 km); z = the six public county statics (as NSCK on the panel); P = own
size, customers, clock, month, year; S = arrival shape (R2G). Same seed, so RK66 / NS66 / NS66p start identical (theta = 0).
L1 over observed lags, 1500 full-batch Adam steps (lr 3e-3) per storm-grouped fold. No LightGBM in this process.
  python nsck66.py smoke   -> shapes, paired initialisation, a few steps (no readings)
  python nsck66.py run     -> out-of-fold curves to the evidence cache, then results/v1/info_ceiling/nsck66.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from probe import RES, ROOT  # noqa: E402
from restoration_curves import CACHE_DIR, LAGS, P, S, SEED, U, boot_gain, folds, load, prep  # noqa: E402

G = ["g0_d0", "g1_d0", "g2_d0"]
STATICS = ROOT / "experiments" / "geo_weather_20260924" / "data_v1" / "geography" / "county_statics_v1.parquet"
KINDS = ("RK66", "NS66", "NS66p", "BIN66")
STEPS, LR, HID, B_SCALE = 1500, 3e-3, 32, 100.0
PERM_SEED = 20261221
OUT = lambda smoke: CACHE_DIR / f"nsck66{'_smoke' if smoke else ''}.npz"  # noqa: E731


def context(D):
    """Six public county statics (as screen.attach_kctx), z-scored over counties; NaN -> 0; rows without a match -> 0."""
    st = pd.read_parquet(STATICS); st["fips"] = st.fips.astype(str).str.zfill(5)
    X = np.column_stack([st.log_cust, st.log_cust_density, st.rucc, st.coop_share, np.log1p(st.n_utilities), np.log1p(st.saidi)]).astype(np.float64)
    X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); X = np.nan_to_num(X, nan=0.0)
    ctx = {f_: X[k] for k, f_ in enumerate(st.fips)}; zero = np.zeros(X.shape[1])
    cty = D.county.astype(str).str.zfill(5)
    return np.stack([ctx.get(c, zero) for c in cty]).astype(np.float32), int((~cty.isin(set(st.fips))).sum())


def fit(kind, Xl, Z, Bk, Y, M, tr, te, seed, steps=STEPS, theta0=0.0):
    """One restoration form on rows tr; returns predictions on te [len(te), 12] and the ring weights kappa on te [len(te), 3]."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    t = torch.tensor([L - 0.5 for L in LAGS], dtype=torch.float32)
    xl = torch.tensor(Xl, dtype=torch.float32); z = torch.tensor(Z, dtype=torch.float32); b = torch.tensor(Bk, dtype=torch.float32)
    y, m = torch.tensor(np.nan_to_num(Y), dtype=torch.float32), torch.tensor(M, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(xl.shape[1], HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))
    theta = nn.Parameter(torch.full((3,), float(theta0)))      # theta0 > 0 only in the smoke check
    mod = nn.Sequential(nn.Linear(z.shape[1], 8), nn.Tanh(), nn.Linear(8, 3))       # created after net: net's init is shared
    with torch.no_grad():
        mod[2].weight.zero_(); mod[2].bias.zero_()
    params = list(net.parameters()) + ([theta] if kind != "BIN66" else []) + (list(mod.parameters()) if kind in ("NS66", "NS66p") else [])

    def kappa(ii):
        w = B_SCALE * theta
        if kind in ("NS66", "NS66p"):
            return w * torch.exp(mod(z[ii]).clamp(-3.0, 3.0))
        return w.expand(len(ii), 3)

    def fwd(ii):
        lam = nn.functional.softplus(net(xl[ii])).squeeze(-1) + 1e-4
        g = torch.ones_like(lam) if kind == "BIN66" else 1.0 / (1.0 + (kappa(ii) * b[ii]).sum(-1))
        return torch.exp(-(lam * g)[:, None] * t[None, :])

    opt = torch.optim.Adam(params, lr=LR); trt = torch.tensor(tr); loss = torch.tensor(float("nan"))
    for _ in range(steps):
        opt.zero_grad(); pr = fwd(trt)
        loss = ((pr - y[trt]).abs() * m[trt]).sum() / m[trt].sum(); loss.backward(); opt.step()
        with torch.no_grad():
            theta.clamp_(min=0.0)
    with torch.no_grad():
        tet = torch.tensor(te); pr = fwd(tet); kw = kappa(tet) if kind != "BIN66" else torch.zeros(len(te), 3)
    return pr.numpy(), kw.numpy(), float(loss.detach())


def inputs(D, tr, kind, Z, Zp):
    Xp = D[P + S].to_numpy(float)
    Graw = D[G].to_numpy(float); Graw = np.clip(np.nan_to_num(Graw, nan=0.0), 0.0, 1.0)
    Xl = np.c_[Xp, Z] if kind != "BIN66" else np.c_[Xp, Z, np.log1p(100.0 * Graw)]
    Xl = prep(Xl, tr)
    return Xl.astype(np.float32), (Zp if kind == "NS66p" else Z), Graw.astype(np.float32)


def setup(smoke):
    D = load(); g = D.storm.to_numpy(); Y = D[U].to_numpy(float); M = np.isfinite(Y).astype(float)
    if smoke:
        keep = np.isin(g, np.unique(g)[:300]); D, g, Y, M = D[keep].reset_index(drop=True), g[keep], Y[keep], M[keep]
    Z, miss = context(D); Zp = Z[np.random.default_rng(PERM_SEED).permutation(len(Z))]
    print("rows", len(D), "| storms", len(np.unique(g)), "| rows without county statics", miss, flush=True)
    return D, g, Y, M, Z, Zp


def smoke() -> None:
    D, g, Y, M, Z, Zp = setup(True)
    tr, te = folds(g)[0]
    out = {}
    for kind in KINDS:
        Xl, Zk, Bk = inputs(D, tr, kind, Z, Zp)
        out[kind] = fit(kind, Xl, Zk, Bk, Y, M, tr, te, SEED, steps=0, theta0=0.05)
    print("paired initialisation (0 steps, theta = 0.05): max |RK66 - NS66|", float(np.abs(out["RK66"][0] - out["NS66"][0]).max()),
          "| max |RK66 - NS66p|", float(np.abs(out["RK66"][0] - out["NS66p"][0]).max()), "| burden active:", float(np.abs(out["RK66"][0] - out["BIN66"][0]).max()) > 0)
    for kind in KINDS:
        Xl, Zk, Bk = inputs(D, tr, kind, Z, Zp)
        pr, kw, loss = fit(kind, Xl, Zk, Bk, Y, M, tr, te, SEED, steps=30)
        print(kind, "pred", pr.shape, "finite", bool(np.isfinite(pr).all()), "| kappa q10/50/90 per ring", np.quantile(kw, [.1, .5, .9], 0).round(2).tolist(), "| train loss", round(loss, 4))
    print("perm = rows permuted:", bool(np.array_equal(Zp, Z[np.random.default_rng(PERM_SEED).permutation(len(Z))])))


def run() -> None:
    D, g, Y, M, Z, Zp = setup(False)
    pred = {k: np.full(Y.shape, np.nan) for k in KINDS}; kw = {k: np.full((len(D), 3), np.nan) for k in KINDS}; losses = {k: [] for k in KINDS}
    for f, (tr, te) in enumerate(folds(g)):
        for kind in KINDS:
            Xl, Zk, Bk = inputs(D, tr, kind, Z, Zp)
            pr, w, loss = fit(kind, Xl, Zk, Bk, Y, M, tr, te, SEED + f)
            pred[kind][te] = pr; kw[kind][te] = w; losses[kind].append(loss)
        print(f"fold {f + 1} done", {k: round(v[-1], 4) for k, v in losses.items()}, flush=True)
    np.savez(OUT(False), **{k: v for k, v in pred.items()}, **{f"kw_{k}": v for k, v in kw.items()})
    analyse(D, g, Y, M, Z, pred, kw, losses)


def analyse(D, g, Y, M, Z, pred, kw, losses) -> None:
    E = {k: (np.abs(np.nan_to_num(v) - np.nan_to_num(Y)) * M).sum(1) for k, v in pred.items()}
    res = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (NS66)", "rows": int(len(D)), "storms": int(len(np.unique(g))),
           "mean_abs_err_per_obs_lag": {k: float(v.sum() / M.sum()) for k, v in E.items()}, "train_loss_last": losses}
    res["K66_1_NS66_vs_RK66"] = boot_gain(E["NS66"], E["RK66"], g, SEED)
    res["K66_2_NS66_vs_NS66p"] = boot_gain(E["NS66"], E["NS66p"], g, SEED + 1)
    res["K66_3_NS66_vs_BIN66"] = boot_gain(E["NS66"], E["BIN66"], g, SEED + 2)
    res["RK66_vs_BIN66"] = boot_gain(E["RK66"], E["BIN66"], g, SEED + 3)
    res["K66_1_pass"] = bool(res["K66_1_NS66_vs_RK66"][1] > 0); res["K66_2_pass"] = bool(res["K66_2_NS66_vs_NS66p"][1] > 0)
    res["transfer_worth"] = bool(res["K66_1_pass"] and res["K66_2_pass"] and res["K66_1_NS66_vs_RK66"][0] >= .01)
    b150 = D.b150.to_numpy(float); bc = np.digitize(np.nan_to_num(b150), [.005, .05])
    res["by_burden_class"] = {nm: {"rows": int((bc == c).sum()), "NS66_vs_RK66": boot_gain(E["NS66"][bc == c], E["RK66"][bc == c], g[bc == c], SEED + 10 + c)}
                              for c, nm in enumerate(("<0.5%", "0.5-5%", ">=5%"))}
    dz = Z[:, 1]; terc = np.digitize(dz, np.quantile(dz, [1 / 3, 2 / 3]))
    prof = {}
    for t_, nm in enumerate(("low", "mid", "high")):
        w = kw["NS66"][terc == t_]; tot = w.sum(1)
        prof[nm] = {"median_kappa": np.nanmedian(w, 0).round(3).tolist(),
                    "share_beyond_50km": float(np.nanmedian(np.where(tot > 0, (w[:, 1] + w[:, 2]) / np.where(tot > 0, tot, 1), np.nan)))}
    res["E5_learned_profile_by_density_tercile"] = prof
    res["E5_direction_as_R2C"] = bool(prof["low"]["share_beyond_50km"] > prof["high"]["share_beyond_50km"])
    res["rk66_kappa_median"] = np.nanmedian(kw["RK66"], 0).round(3).tolist()
    fmt = lambda v: f"{100 * v[0]:+.2f}% [{100 * v[1]:+.2f}, {100 * v[2]:+.2f}]"  # noqa: E731
    print("rows", res["rows"], "| storms", res["storms"], "| error per observed lag", {k: round(v, 5) for k, v in res["mean_abs_err_per_obs_lag"].items()})
    print("K66-1 NS66 vs RK66", fmt(res["K66_1_NS66_vs_RK66"]), "| K66-2 vs NS66p", fmt(res["K66_2_NS66_vs_NS66p"]),
          "| K66-3 vs BIN66", fmt(res["K66_3_NS66_vs_BIN66"]), "| RK66 vs BIN66", fmt(res["RK66_vs_BIN66"]))
    for nm, v in res["by_burden_class"].items():
        print(f"  burden {nm} ({v['rows']}): NS66 vs RK66 {fmt(v['NS66_vs_RK66'])}")
    print("  learned profile by density tercile:", prof, "| RK66 kappa", res["rk66_kappa_median"])
    print("pass K66-1", res["K66_1_pass"], "K66-2", res["K66_2_pass"], "| transfer worth", res["transfer_worth"], "| E5 direction as R2C", res["E5_direction_as_R2C"])
    (RES / "nsck66.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"smoke": smoke, "run": run}[_ARGS[0]]()
