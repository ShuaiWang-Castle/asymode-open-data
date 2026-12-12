"""R2N-F (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): the restoration progress of the neighbouring counties before the
forecast origin, as a signal of the event-level restoration field, split by whether the neighbour shares a utility (EIA-861).
  python field_signal.py export   -> data/interim/panel_v1/field_v1D.npz (per unit: neighbours within 300 km with an outage)
  python field_signal.py smoke    -> coverage only (no target)
  python field_signal.py info     -> results/v1/info_ceiling/field_signal_info.json (registered information test)
Window as the burden export: 168 hourly columns from 24 h before the origin; origin shift d -> last observed column 24 + d - 1.
"""
from __future__ import annotations

import json
import sys

import lightgbm  # noqa: F401  (load before anything that might import torch)
import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from probe import FEAT, RES, ROOT  # noqa: E402

FIELD = ROOT / "data" / "interim" / "panel_v1" / "field_v1D.npz"
RADIUS_KM = 300.0
T = 168
ORIG = (24, 48, 72, 96)
MIN_ANY = 0.005                     # stored neighbours: at least 0.5 % out at some hour before the last origin
SEED_PLACEBO = 20261216


def export() -> None:
    import pandas as pd
    from regional_field_org import utility_incidence
    z = np.load(FEAT, allow_pickle=False)
    fips, sysv = z["fips"].astype(str), z["system"].astype(str)
    origin = pd.to_datetime(z["origin"].astype(str))
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]; gz["GEOID"] = gz.GEOID.str.zfill(5)
    cust = pd.read_parquet(ROOT / "data" / "interim" / "eaglei_county_customers_2024.parquet")["customers"]
    cust.index = cust.index.astype(str).str.zfill(5)
    gz = gz[gz.GEOID.isin(cust.index)].reset_index(drop=True)
    cty = gz.GEOID.to_numpy(); col = {g: j for j, g in enumerate(cty)}
    la, lo = np.radians(gz.INTPTLAT.to_numpy()), np.radians(gz.INTPTLONG.to_numpy()); cu = cust.reindex(cty).to_numpy(float)
    M_u, miss, n_et = utility_incidence(cty); Mi = M_u.astype(np.int32)
    state = np.array([c[:2] for c in cty])
    last = 24 + max(ORIG) - 1
    n = len(fips); blocks = {}; rows = 0
    for q in np.unique(sysv):
        ii = np.where(sysv == q)[0]; t0 = origin[ii[0]] - pd.Timedelta(hours=24); t1 = t0 + pd.Timedelta(hours=T)
        parts = [pd.read_parquet(ROOT / "data" / "interim" / f"eaglei_outages_{yy}.parquet", columns=["fips", "ts", "customers_out"],
                                 filters=[("ts", ">=", t0), ("ts", "<", t1)]) for yy in sorted({t0.year, (t1 - pd.Timedelta(minutes=1)).year})]
        df = pd.concat(parts, ignore_index=True); df = df[(df.ts >= t0) & (df.ts < t1)]
        df["j"] = df.fips.astype(str).str.zfill(5).map(col); df = df.dropna(subset=["j", "customers_out"])
        df["h"] = ((df.ts - t0) / pd.Timedelta(hours=1)).astype(int)
        g = df.groupby(["j", "h"]).customers_out.sum() / 4.0
        M = np.zeros((len(cty), T), np.float32); M[g.index.get_level_values(0).astype(int), g.index.get_level_values(1)] = g.to_numpy(float)
        frac = M / np.maximum(cu[:, None], 1.0)
        anyout = frac[:, :last + 1].max(1) >= MIN_ANY
        for i in ii:
            c = col.get(fips[i])
            if c is None:
                continue
            d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la - la[c]) / 2) ** 2 + np.cos(la[c]) * np.cos(la) * np.sin((lo - lo[c]) / 2) ** 2))
            nb = np.where((d <= RADIUS_KM) & anyout)[0]; nb = nb[nb != c]
            inter = (Mi[nb] @ Mi[c]).astype(float); uni = Mi[nb].sum(1) + Mi[c].sum() - inter
            blocks[i] = (nb.astype(np.int32), d[nb].astype(np.float32), (inter > 0).astype(np.int8), (inter / np.maximum(uni, 1)).astype(np.float32),
                         (state[nb] == state[c]).astype(np.int8), cu[nb].astype(np.float32), frac[nb].astype(np.float32))
            rows += len(nb)
        print(q, len(ii), "pairs so far", rows, flush=True)
    off = np.zeros(n + 1, np.int64)
    for i in range(n):
        off[i + 1] = off[i] + (len(blocks[i][0]) if i in blocks else 0)
    cat = lambda k_, dt: np.concatenate([blocks[i][k_] for i in range(n) if i in blocks]).astype(dt)  # noqa: E731
    np.savez_compressed(FIELD, fips=z["fips"], system=z["system"], off=off, nb=cat(0, np.int32), dist_km=cat(1, np.float32),
                        share=cat(2, np.int8), jaccard=cat(3, np.float32), same_state=cat(4, np.int8), cust=cat(5, np.float32),
                        frac=cat(6, np.float32), county_fips=cty.astype("U5"), radius_km=np.array(RADIUS_KM), col_origin=np.array(24),
                        eia_rows=np.array(n_et), eia_unmatched=np.array(miss))
    print(FIELD.name, "units", n, "pairs", int(off[-1]), "units without a matched county", int(n - len(blocks)))


def load():
    return dict(np.load(FIELD, allow_pickle=False))


def signals(Z: dict, d: int, share_override: np.ndarray | None = None, ell_km: float = 100.0):
    """Field signals at origin shift d for every unit: kernel-weighted means of the neighbours' restoration rate since their
    peak (log-decline per hour) and progress (share of the peak restored), over all eligible neighbours (Fd), those sharing a
    utility (Fu) and those not (Fn), plus the log weight mass of each. Eligible: >= 1 % out at the pre-origin peak, peak at
    least 3 h before the last observed hour, >= 500 customers out at the peak. Kernel weight: Gaussian in distance (ell_km)
    times the customers out at the neighbour's peak. Only columns <= 24 + d - 1 are used."""
    h = 24 + d - 1; off = Z["off"]; n = len(off) - 1
    f = Z["frac"][:, :h + 1]
    m = f.max(1); tau = h - f.argmax(1); cur = f[:, h]
    elig = (m >= 0.01) & (tau >= 3) & (m * Z["cust"] >= 500)
    rate = np.clip(np.log((m + 1e-3) / (cur + 1e-3)) / np.maximum(tau, 1), 0, 0.5)
    prog = np.clip(1 - cur / np.maximum(m, 1e-9), 0, 1)
    w = np.exp(-0.5 * (Z["dist_km"] / ell_km) ** 2) * Z["cust"] * m * elig
    sh = Z["share"].astype(bool) if share_override is None else share_override
    unit = np.repeat(np.arange(n), np.diff(off))
    out = {}
    for tag, sel in (("d", np.ones_like(sh)), ("u", sh), ("n", ~sh)):
        ww = w * sel
        W = np.bincount(unit, weights=ww, minlength=n)
        for nm, v in (("rate", rate), ("prog", prog)):
            out[f"F{tag}_{nm}"] = np.where(W > 0, np.bincount(unit, weights=ww * v, minlength=n) / np.maximum(W, 1e-12), np.nan)
        out[f"F{tag}_mass"] = np.log1p(W / 1000.0)
    return out


def placebo_share(Z: dict) -> np.ndarray:
    """Null for the utility split: within each unit, the share flags are permuted among neighbours in the same 50-km band,
    so each unit keeps its number of sharing neighbours per band but loses which neighbours they are."""
    rng = np.random.default_rng(SEED_PLACEBO); off = Z["off"]; sh = Z["share"].astype(bool).copy()
    band = np.minimum((Z["dist_km"] // 50).astype(int), 5)
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        for k in np.unique(band[a:b]):
            idx = a + np.where(band[a:b] == k)[0]
            sh[idx] = sh[rng.permutation(idx)]
    return sh


def smoke() -> None:
    Z = load(); off = Z["off"]; n = len(off) - 1
    print("units", n, "pairs", int(off[-1]), "median neighbours per unit", float(np.median(np.diff(off))), "share flag rate", float(Z["share"].mean()))
    for d in ORIG:
        s = signals(Z, d)
        print(f"origin +{d} h: units with any eligible neighbour {np.isfinite(s['Fd_rate']).mean():.3f}, with a sharing one {np.isfinite(s['Fu_rate']).mean():.3f}, "
              f"with a non-sharing one {np.isfinite(s['Fn_rate']).mean():.3f}")



# ---------------------------------------------------------------- registered information test (R2N-F)
GBM_SEEDS = (20261211, 20261212, 20261213)


def _gbm(Xtr, Ttr, wtr, Xte, nl, md, r, seed):
    import lightgbm as lgb
    p = dict(objective="l1", learning_rate=0.05, num_leaves=nl, min_data_in_leaf=md, feature_fraction=0.8, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=1.0, seed=seed, num_threads=2, verbose=-1)
    return lgb.train(p, lgb.Dataset(Xtr, Ttr, weight=wtr), r).predict(Xte)


def info() -> None:
    """LightGBM (L1) on the pooled N1 rows (T90 within 48 h after the origin), event folds as the main-table baselines.
    Hyperparameters per outer fold by the baselines' inner CV on the base inputs A = S+B+H+W only, then reused for every arm
    (conservative for the added signals); each arm's prediction = mean over 3 LightGBM seeds, rounded to the hour.
      A    : S+B+H+W (burden rings, own history, weather, size)
      AF   : A + Fd (all eligible neighbours: rate, progress, mass)
      AFU  : A + Fu + Fn (the same signal split by sharing a utility)
      AFP  : A + Fu' + Fn' (placebo split: share flags permuted among each unit's neighbours within 50-km bands)"""
    from baselines import GBM_GRID, GBM_ROUNDS, features, gbm_fit_predict, inner_splits
    from evidence import ORIGINS, ci, fmt, mae, pooled_obs, setup
    from probe import folds
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W4 = ctx["W4"]; fam_u = ctx["fam"]; U4 = np.tile(np.arange(n), 4)
    blk = features(ctx); A = np.column_stack([blk[g] for g in ("S", "B", "H", "W")])
    Z = load(); ph = placebo_share(Z)
    keys = ("rate", "prog", "mass")

    def stack(tags, share=None):
        cols = []
        for d in ORIGINS:
            sg = signals(Z, d, share_override=share)
            cols.append(np.column_stack([sg[f"F{t}_{k}"] for t in tags for k in keys]))
        return np.concatenate(cols)
    X = {"A": A, "AF": np.column_stack([A, stack(("d",))]), "AFU": np.column_stack([A, stack(("u", "n"))]),
         "AFP": np.column_stack([A, stack(("u", "n"), share=ph)])}
    print("inputs", {k: v.shape for k, v in X.items()}, "| rows with a target", int(SEL.sum()), flush=True)
    pred = {k: np.full(4 * n, np.nan) for k in X}; chosen = {}
    for k, dev, held in folds():
        tr = np.isin(U4, dev) & SEL; te = np.isin(U4, held) & SEL
        g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, k); g4 = g_u[U4]
        sc = {}
        for nl, md in GBM_GRID:
            err = {r: [0.0, 0.0] for r in GBM_ROUNDS}
            for gi in range(4):
                a, b = tr & (g4 != gi), tr & (g4 == gi)
                P = gbm_fit_predict(A[a], To[a], W4[a], A[b], nl, md)
                for r in GBM_ROUNDS:
                    err[r][0] += float(np.sum(W4[b] * np.abs(P[r] - To[b]))); err[r][1] += float(W4[b].sum())
            for r in GBM_ROUNDS:
                sc[(nl, md, r)] = err[r][0] / err[r][1]
        nl, md, r = min(sc, key=sc.get); chosen[f"fold{k}"] = {"num_leaves": nl, "min_data_in_leaf": md, "rounds": r}
        for arm, Xa in X.items():
            pr = np.mean([_gbm(Xa[tr], To[tr], W4[tr], Xa[te], nl, md, r, sd) for sd in GBM_SEEDS], 0)
            pred[arm][te] = np.clip(np.rint(pr), 1, 49)
        print(f"fold {k}: {chosen[f'fold{k}']}", flush=True)
    ok = SEL & np.all([np.isfinite(v) for v in pred.values()], 0)
    AE = {k: np.abs(v - To) for k, v in pred.items()}
    ctx_u = dict(ctx, W4=np.ones_like(W4))
    both = lambda a, b, sub=ok: {"weighted": ci(AE[a], AE[b], sub, ctx), "unweighted": ci(AE[a], AE[b], sub, ctx_u)}  # noqa: E731
    F0 = ctx["F0"]; dep = []
    for o in ctx["org"]:
        d = o["d"]; y, ob = F0["y_full"][:, d:d + 72].astype(float), F0["obs_full"][:, d:d + 72].astype(bool)
        with np.errstate(all="ignore"):
            m0 = np.nan_to_num(np.nanmax(np.where(ob, y, np.nan), 1), nan=0.0)
        dep.append(np.where(m0 > 0, o["y0"] / np.maximum(m0, o["y0"]), 1.0))
    dc = np.digitize(np.concatenate(dep), [.5, .9]); og = np.repeat(np.arange(4), n)
    res = {"design": "notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md (R2N-F)", "rows": int(ok.sum()), "chosen": chosen,
           "mae_h": {k: {"w": mae(v, ok, W4), "u": mae(v, ok, np.ones_like(W4))} for k, v in AE.items()},
           "I1_AF_vs_A": both("AF", "A"), "I2_AFU_vs_AF": both("AFU", "AF"), "I3_AFU_vs_AFP": both("AFU", "AFP"),
           "AFP_vs_AF": both("AFP", "AF"), "AFU_vs_A": both("AFU", "A")}
    res["I1"] = bool(res["I1_AF_vs_A"]["weighted"][1] > 0); res["I2"] = bool(res["I2_AFU_vs_AF"]["weighted"][1] > 0)
    res["I3"] = bool(res["I3_AFU_vs_AFP"]["weighted"][1] > 0); res["organisational_signal"] = bool(res["I2"] and res["I3"])
    res["by_depletion"] = {nm: {"rows": int((ok & (dc == c)).sum()), "AF_vs_A": ci(AE["AF"], AE["A"], ok & (dc == c), ctx),
                                "AFU_vs_AF": ci(AE["AFU"], AE["AF"], ok & (dc == c), ctx), "AFU_vs_AFP": ci(AE["AFU"], AE["AFP"], ok & (dc == c), ctx)}
                           for c, nm in enumerate(("y0/m0 < 0.5", "0.5-0.9", ">= 0.9"))}
    res["by_origin"] = {f"+{d}h": {"rows": int((ok & (og == j)).sum()), "AF_vs_A": ci(AE["AF"], AE["A"], ok & (og == j), ctx),
                                   "AFU_vs_AF": ci(AE["AFU"], AE["AF"], ok & (og == j), ctx)} for j, d in enumerate(ORIGINS)}
    print("rows", res["rows"], "| MAE h (w/u):", {k: f"{v['w']:.2f}/{v['u']:.2f}" for k, v in res["mae_h"].items()})
    for kk in ("I1_AF_vs_A", "I2_AFU_vs_AF", "I3_AFU_vs_AFP", "AFP_vs_AF", "AFU_vs_A"):
        print(kk, "w", fmt(res[kk]["weighted"]), "u", fmt(res[kk]["unweighted"]))
    for nm, v in res["by_depletion"].items():
        print("  depletion", nm, v["rows"], "| AF vs A", fmt(v["AF_vs_A"]), "| AFU vs AF", fmt(v["AFU_vs_AF"]), "| AFU vs AFP", fmt(v["AFU_vs_AFP"]))
    for nm, v in res["by_origin"].items():
        print("  origin", nm, v["rows"], "| AF vs A", fmt(v["AF_vs_A"]), "| AFU vs AF", fmt(v["AFU_vs_AF"]))
    print("I1", res["I1"], "I2", res["I2"], "I3", res["I3"], "-> organisational signal at the origin:", res["organisational_signal"])
    (RES / "field_signal_info.json").write_text(json.dumps(res, indent=1) + "\n")
    from evidence import CACHE
    for arm in ("A", "AF"):                                  # RRF F3: the direct model given the same field information
        np.save(CACHE / f"base_GBM_field_{arm}.npy", np.where(ok, pred[arm], np.nan))


if __name__ == "__main__":
    {"export": export, "smoke": smoke, "info": info}[_ARGS[0]]()
