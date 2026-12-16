"""S2 post hoc (not registered; added 12-16 after the S2 readings, two-numbers rule): S2 effect error of a zero-effect predictor (predicts no intervention effect anywhere),
same rows, weights and bootstrap as s2_intervention.score; plus the pooled error without the no-coupling world."""
import lightgbm  # noqa: F401
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import numpy as np
import s1_sim as S
import s2_intervention as T
import extrapolation as X
from evidence import CACHE, t90_of
J48 = T.J48
tr = np.load(CACHE / "s2_truth.npz"); dev, held = S.xb_units("N")
pred, rows, keep = {}, {}, {}
for world in "NCD":
    ctx = S.world_ctx(world); n = ctx["n"]; y0 = ctx["org"][J48]["y0"]; sel = ctx["org"][J48]["sel"]
    r = np.zeros(n, bool); r[held] = sel[held]; rows[world] = r; keep[world] = ctx
    for arm in ("rkbm", "rkm", "rkum"):
        z = np.load(CACHE / f"s1_{world}_{arm}.npz"); h = z["held"]
        Tt = {k: np.full(n, np.nan) for k in ("f", "r", "u")}
        Tt["f"][h] = t90_of(z["P48"].astype(float), y0[h]); Tt["r"][h] = t90_of(z["P48_off_r"].astype(float), y0[h]); Tt["u"][h] = t90_of(z["P48_off_u"].astype(float), y0[h])
        pred[(world, arm, "IR")] = Tt["r"] - Tt["f"]; pred[(world, arm, "ID")] = Tt["u"] - Tt["f"]
    dz = np.load(CACHE / f"s2_direct_{world}.npz")
    for m in ("AFT_burden", "GBM_burden"):
        eff = (dz[f"{m}_b0"] - dz[m])[J48 * n:(J48 + 1) * n]
        pred[(world, m, "IR")] = eff; pred[(world, m, "ID")] = eff
    for i in ("IR", "ID"):
        pred[(world, "zero", i)] = np.zeros(n)
models = ("rkbm", "rkm", "rkum", "AFT_burden", "GBM_burden", "zero")
n = keep["N"]["n"]; w = keep["N"]["w"]; reg = keep["N"]["reg"]; fam = keep["N"]["fam"]
E = {m: np.concatenate([np.abs(pred[(wd, m, i)] - tr[f"{wd}_{i}"]) for wd, i in T.CELLS]) for m in models}
ok = np.concatenate([rows[wd] for wd, _ in T.CELLS]) & np.all([np.isfinite(v) for v in E.values()], 0)
W6, R6, F6 = np.tile(w, 6), np.tile(reg, 6), np.tile(fam, 6)
keys, g, counts = X.boot(R6, F6, ok)
fmt = lambda v: f"{100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"  # noqa: E731
print("pooled (h):", {m: round(float(np.average(E[m][ok], weights=W6[ok])), 3) for m in models})
for a in ("rkbm", "rkm", "rkum", "AFT_burden"):
    print(f"{a} vs zero: {fmt(X.gain(E[a], E['zero'], ok, W6, g, counts))}")
noN = ok.copy(); noN[:2 * n] = False
print("without N world (h):", {m: round(float(np.average(E[m][noN], weights=W6[noN])), 3) for m in models})
for a, b in (("rkbm", "AFT_burden"), ("rkbm", "zero")):
    print(f"without N: {a} vs {b}: {fmt(X.gain(E[a], E[b], noN, W6, g, counts))}")
nz = np.zeros(6 * n, bool)
for c, (wd, i) in enumerate(T.CELLS):
    if (wd, i) in (("C", "IR"), ("D", "ID")): nz[c * n:(c + 1) * n] = ok[c * n:(c + 1) * n]
print("nonzero cells only (h):", {m: round(float(np.average(E[m][nz], weights=W6[nz])), 3) for m in models})
