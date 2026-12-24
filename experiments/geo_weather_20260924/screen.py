"""Quick screen (program.md): outer folds 1-2 of the county-grouped design of the twelve-event panel, a fixed
number of training steps on all development units, seed 0, then the held-out counties' open-loop rollouts.

  python screen.py --label base_e3r2 --data e3r2 --arm W+Cin
  python screen.py --label pop_v3p   --data v3p  --arm W+Cin
Every arm of the same seed shares the host initialisation (paired init). Outputs (not in git):
runs/geo_weather_20260924/<label>/fold0<k>/{outer.npz, DONE.json}; evaluate with evaluate_screen.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_n, "2")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asymode import gcrk_train as G  # noqa: E402

RUNS = ROOT / "runs" / "geo_weather_20260924"
SPLITS = ROOT / "experiments" / "open_gcrk_20260919" / "splits_e3r2.json"
DATA = {"e3r2": ROOT / "data" / "interim" / "open_gcrk" / "features_e3r2.npz",
        "v3p": ROOT / "data" / "interim" / "geo_weather" / "features_v3p.npz",
        "w1": ROOT / "data" / "interim" / "geo_weather" / "features_w1.npz",
        "w2d": ROOT / "data" / "interim" / "geo_weather" / "features_w2d.npz",
        "w2e": ROOT / "data" / "interim" / "geo_weather" / "features_w2e.npz",
        "w2e23": ROOT / "data" / "interim" / "geo_weather" / "features_w2e23.npz",
        "v1D": ROOT / "data" / "interim" / "panel_v1" / "features_v1D.npz",
        **{f"s1{w}": ROOT / "data" / "interim" / "panel_v1" / f"features_s1{w}.npz" for w in "NCD"},   # S1 semi-synthetic worlds
        **{f"pl{w}": ROOT / "data" / "interim" / "panel_v1" / f"features_pl{w}.npz" for w in ("N", "C", "D", "NU", "CU")}}   # PL plasmode worlds (real burden; NU/CU: amendment PL-U)
SPLIT_FILES = {"e3r2": SPLITS, "v3p": SPLITS, "w1": HERE / "splits_w1.json", "w2d": HERE / "splits_w2d.json",
               "w2e": HERE / "splits_w2e.json", "w2e23": HERE / "splits_w2e23.json", "v1D": HERE / "splits_v1D.json"}
PANEL = {"e3r2": "", "v3p": "", "w1": "w1_", "w2d": "w2d_", "w2e": "w2e_", "w2e23": "w2e23_", "v1D": "v1D_"}   # prefix of the eih_ and train_mask files


def load(data: str) -> dict:
    z = np.load(DATA[data])
    return {k: z[k] for k in z.files}


def attach_phi(F: dict, variant: str, keep: str | None = None) -> dict:
    """Exposure-integrated hazard features eih_<variant>.npz (build_eih.py) as F['phi']; `keep` = a regex on the
    feature names to use a subset."""
    import re
    z = np.load(ROOT / "data" / "interim" / "geo_weather" / f"eih_{variant}.npz")
    assert np.array_equal(z["fips"], F["fips"]) and np.array_equal(z["event"], F["event"])
    names = z["names"].astype(str)
    cols = np.arange(len(names)) if keep is None else np.array([i for i, n in enumerate(names) if re.search(keep, n)])
    F = dict(F); F["phi"] = z["phi"][..., cols]; F["phi_names"] = names[cols]
    return F


HIST = ["p71", "p_max_prefix", "p_mean_66_71", "p_trend_65_71", "prefix_active_share"]
RING_KM = (50, 150, 300)


def hist_features(y: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """The five outage-history inputs of x^R from the 72 observed hours before the origin (as open_gcrk build_features)."""
    import pandas as pd
    v = np.where(obs, y, np.nan)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        p71 = v[:, 71]
        pmax = np.nanmax(v, 1)
        pm6 = np.nanmean(v[:, 66:72], 1)
        p65 = pd.DataFrame(v).T.ffill().T.to_numpy()[:, 65]
        trend = p71 - np.where(np.isnan(p65), p71, p65)
        active = np.nanmean((v > 0.005).astype(float) + 0 * v, 1)
    return np.stack([p71, pmax, pm6, trend, active], 1)


def shift_origin(F: dict, d: int) -> dict:
    """Later forecast origin (RESTORATION_KERNEL_DESIGN): hour 72 + d of the window becomes the origin. The hourly inputs
    move d hours to the left (the last d hours repeat the final hour and are masked), the stock at the new origin and
    the five outage-history inputs are recomputed from the 72 observed hours before it; a county-event whose stock is
    not observed in the hour before the new origin is masked. d = 0 returns the panel unchanged (checked)."""
    names = [str(c) for c in F["recovery_features"]]
    cols = [names.index(c) for c in HIST]
    y, obs = F["y_full"].astype(np.float64), F["obs_full"].astype(bool)
    hist = hist_features(y[:, d:d + 72], obs[:, d:d + 72])
    if d == 0:
        ref = F["xr"][:, 0, cols].astype(np.float64)
        assert np.allclose(np.nan_to_num(hist, nan=-9.0), np.nan_to_num(ref, nan=-9.0), atol=1e-6), "history inputs not reproduced"
        return F
    G = dict(F)
    for k in ("xu", "xr", "xo"):
        G[k] = np.concatenate([F[k][:, d:], np.repeat(F[k][:, -1:], d, 1)], 1)
    G["xr"][:, :, cols] = hist[:, None, :].astype(np.float32)
    ok = obs[:, 71 + d]
    G["y0"] = np.where(ok, y[:, 71 + d], 0.0).astype(np.float32)
    pad = np.zeros((len(y), d), np.float32)
    G["y"] = np.concatenate([F["y"][:, d:], pad], 1)
    G["m"] = (np.concatenate([F["m"][:, d:], pad], 1) * ok[:, None]).astype(F["m"].dtype)
    assert not any(k in F for k in ("phi", "space", "m_train")), "hourly side inputs are not shifted"
    return G


def attach_burden(F: dict, data: str, d: int, mode: str) -> dict:
    """Outage fraction of the other counties in three distance rings in the hour before the origin
    (info_ceiling/restore_capacity.py export). perm: rows permuted over the county-events (null)."""
    z = np.load(ROOT / "data" / "interim" / "panel_v1" / f"burden_{data}.npz")
    assert np.array_equal(z["fips"], F["fips"]) and np.array_equal(z["system"], F["system"]) and tuple(z["ring_km"]) == RING_KM
    b = z["rings"][:, int(z["col_origin"]) + d - 1].astype(np.float32)
    if mode == "perm":
        b = b[np.random.default_rng(20261002).permutation(len(b))]
    F = dict(F); F["burden"] = b
    return F


def attach_queue(F: dict, data: str, d: int) -> dict:
    """QL (notes/QUEUE_LOAD_SCOPE_20261222_ZH.md): what the shared repair load starts from at the origin, and the edges that
    let it grow with the panel's own simulated damage. m0 = the unit's largest outage in the 72 h before the origin; base =
    the largest outage fraction so far of the other counties in the three rings (same 72 h, from 24 h before the panel's
    first origin); edges = pairs of county-events of the same storm within 300 km (info_ceiling/ql.py build). No hour after
    the origin is read."""
    import warnings
    z = np.load(ROOT / "data" / "interim" / "panel_v1" / f"queue_{data}.npz")
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / f"burden_{data}.npz")
    for q in (z, zb):
        assert np.array_equal(q["fips"], F["fips"]) and np.array_equal(q["system"], F["system"]) and tuple(q["ring_km"]) == RING_KM
    y, obs = F["y_full"].astype(np.float64), F["obs_full"].astype(bool)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = np.nan_to_num(np.nanmax(np.where(obs[:, d:d + 72], y[:, d:d + 72], np.nan), 1), nan=0.0)
    c1 = int(zb["col_origin"]) + d
    base = np.nan_to_num(zb["rings"][:, max(c1 - 72, 0):c1]).max(1)
    F = dict(F); F["queue"] = dict(m0=np.maximum(m0, F["y0"]).astype(np.float32), base=base.astype(np.float32), dst=z["dst"], src=z["src"], ring=z["ring"], w=z["w"])
    return F


def attach_open(F: dict, data: str, d: int) -> dict:
    """QO (notes/ONE_EQUATION_SCOPE_20261224_ZH.md): the edges of attach_queue; the load starts from the rings' outage in the hour
    before the origin (the same numbers as attach_burden), not from the largest outage so far."""
    b = attach_burden(F, data, d, "real")["burden"]
    F = attach_queue(F, data, d); F["queue"] = dict(F["queue"], base=np.nan_to_num(b).astype(np.float32))
    return F


ONSET_SEED = 20261212             # GRAN: the permuted-onset null's permutation over county-events
WSHAPE_SEED = 20261213            # WS: the permuted null's permutation of the shape features over county-events
RFRAIL_SEED = 20261214            # RF: the permuted null's permutation of the frailty features over county-events
DRATE_SEED = 20261215             # DR: the permuted null's joint permutation of (depletion ratio, burden features)
FIELD_SEED = 20261217             # RRF: the null's permutation of the neighbour blocks over county-events
FIELD_M = 32                      # RRF: nearest eligible neighbours per county-event
KCTX_SEED = 20261220              # NSCK: the null's permutation of the kernel context over county-events


def onset_block(F: dict, data: str, d: int, mode: str) -> np.ndarray:
    """GRAN (notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md): outage-arrival and restoration-step features of every
    county-event at origin shift d (info_ceiling/onset_panel.py, 15-min data in the 72 h before the origin), fixed
    transforms (counts and hours log1p / 2), missing (no outage in the window) = 0. perm: rows permuted (null)."""
    z = np.load(ROOT / "data" / "interim" / "panel_v1" / f"onset_{data}.npz")
    assert np.array_equal(z["fips"], F["fips"]) and np.array_equal(z["system"], F["system"])
    names = list(z["names"].astype(str)); X = z["X"][:, list(z["origins"]).index(d)].astype(np.float64)
    for c in ("Ninc5", "rise_h", "Ndec5", "tpk_h"):
        X[:, names.index(c)] = np.log1p(np.clip(X[:, names.index(c)], 0, None)) / 2.0
    X = np.nan_to_num(X, nan=0.0)
    if mode == "perm":
        X = X[np.random.default_rng(ONSET_SEED).permutation(len(X))]
    return X.astype(np.float32)


def attach_onset(F: dict, data: str, d: int, mode: str) -> dict:
    F = dict(F); F["onset"] = onset_block(F, data, d, mode)
    return F


def attach_onset_input(F: dict, data: str, d: int, mode: str) -> dict:
    """GRAN control: the same features as plain recovery inputs (constant over the rollout, zero initial weights)."""
    X = onset_block(F, data, d, mode)
    F = dict(F); F["xr"] = np.concatenate([F["xr"], np.repeat(X[:, None, :], F["xr"].shape[1], 1)], -1); F["xr_extra"] = X.shape[-1]
    return F


def attach_wshape(F: dict, d: int, mode: str) -> dict:
    """WS (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): shape features z = log1p(100 b) of the regional burden in the
    three rings in the hour before the origin (F["burden"], attached first) and the unit's maximum stock m0 in the 72
    observed hours before the origin (physical units; the window of hist_features, so no hour after the origin enters).
    perm: the rows of z permuted over county-events (null); the RK burden and m0 are never permuted."""
    import warnings
    assert "burden" in F, "attach_burden first"
    y, obs = F["y_full"].astype(np.float64), F["obs_full"].astype(bool)
    v = np.where(obs[:, d:d + 72], y[:, d:d + 72], np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = np.nan_to_num(np.nanmax(v, 1), nan=0.0)
    z = np.log1p(100.0 * np.asarray(F["burden"], np.float64))
    if mode in ("realc", "permc"):  # WS2: + the standardised log customer count (static, no outcome; over all county-events)
        lc = np.log(np.asarray(F["cust"], np.float64))
        z = np.c_[z, (lc - lc.mean()) / lc.std()]
    if mode in ("perm", "permc"):   # null: whole rows of z permuted over county-events
        z = z[np.random.default_rng(WSHAPE_SEED).permutation(len(z))]
    F = dict(F); F["wz"] = z.astype(np.float32); F["m0"] = m0.astype(np.float32)
    return F


def attach_rfrail(F: dict, d: int, mode: str) -> dict:
    """RF (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): frailty features z = log1p(100 b) of the regional burden in the
    three rings in the hour before the origin (F["burden"], attached first) and the unit's maximum stock m0 in the 72
    observed hours before the origin (as attach_wshape). perm: the rows of z permuted over county-events (null); the RK
    burden and m0 are never permuted."""
    G = attach_wshape(F, d, "real")
    z = np.asarray(G["wz"], np.float64)
    if mode == "perm":
        z = z[np.random.default_rng(RFRAIL_SEED).permutation(len(z))]
    G = dict(G); del G["wz"]; G["fz"] = z.astype(np.float32)
    return G


_FIELD_CACHE: dict = {}


def _field_obs(Z: dict, d: int):
    """Per stored neighbour at origin shift d (columns <= 24 + d - 1 only): eligibility, raw observation log(rate + 0.005)
    (rate = log-decline per hour since the neighbour's pre-origin peak, as field_signal.signals) and reliability w in (0, 1]."""
    h = 24 + d - 1; f = Z["frac"][:, :h + 1]
    m = f.max(1); tau = h - f.argmax(1); cur = f[:, h]
    elig = (m >= 0.01) & (tau >= 3) & (m * Z["cust"] >= 500)
    rate = np.clip(np.log((m + 1e-3) / (cur + 1e-3)) / np.maximum(tau, 1), 0, 0.5)
    w = (1.0 - np.exp(-m * Z["cust"] / 2000.0)) * (1.0 - np.exp(-tau / 12.0))
    return elig, np.log(rate + 0.005), w


def _field_tables():
    if "Z" not in _FIELD_CACHE:
        import pandas as pd
        Z = dict(np.load(ROOT / "data" / "interim" / "panel_v1" / "field_v1D.npz", allow_pickle=False))
        ys = [y[e] for e, y, _ in (_field_obs(Z, d) for d in (24, 48, 72, 96))]           # fixed constants (covariates only)
        mu, sd = float(np.mean(np.concatenate(ys))), float(np.std(np.concatenate(ys)))
        st = pd.read_parquet(HERE / "data_v1" / "geography" / "county_statics_v1.parquet")
        st["fips"] = st.fips.astype(str).str.zfill(5)
        X = np.column_stack([st.log_cust, st.log_cust_density, st.rucc, st.coop_share, np.log1p(st.n_utilities), np.log1p(st.saidi)]).astype(np.float64)
        X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); X = np.nan_to_num(X, nan=0.0)
        ll = np.radians(st[["lat", "lon"]].to_numpy(np.float64))
        _FIELD_CACHE.update(Z=Z, mu=mu, sd=sd, ctx={f_: X[k] for k, f_ in enumerate(st.fips)}, dz=X.shape[1],
                            ll={f_: ll[k] for k, f_ in enumerate(st.fips)})
    return _FIELD_CACHE


def _chord_km(p):
    """Chordal distances (km) among the rows of p = [k, 2] (lat, lon in radians): Euclidean distance between the points
    on the sphere in R^3. A Gaussian of the chordal distance is positive definite on the sphere (restriction of an R^3
    kernel); a Gaussian of the great-circle distance is not in general (Gneiting 2013). Within 300 km they differ < 0.1 km."""
    la, lo = p[:, 0], p[:, 1]
    xyz = 6371.0 * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    return np.sqrt(np.clip(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1), 0, None))


def attach_field(F: dict, d: int, mode: str) -> dict:
    """RRF (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): for every county-event, the FIELD_M nearest eligible
    neighbours within 300 km at origin shift d (columns before the origin only): the chordal distances among the
    county and these neighbours fD [M+1, M+1] (county centroids), standardised observation fy, reliability fw, mask fm,
    and the inputs of the kernel's amplitude: the public county context of the county (fzu) and of each neighbour (fzn),
    each joined with the regional state of the neighbourhood, log1p(100 b) of the county's three burden rings at the origin
    (R2N-F2: the field's information grows with the regional burden).
    perm: the neighbour blocks (fD, fy, fw, fm, neighbours' context) permuted over county-events (null: a field read from
    someone else's neighbourhood); the county's own context, its regional state, the RK burden and the rest never permuted."""
    T = _field_tables(); Z = T["Z"]
    assert np.array_equal(Z["fips"], F["fips"]) and np.array_equal(Z["system"], F["system"])
    elig, yraw, wrel = _field_obs(Z, d); off = Z["off"]; n = len(off) - 1; M = FIELD_M; dz = T["dz"]
    fD = np.zeros((n, M + 1, M + 1), np.float32); fy = np.zeros((n, M), np.float32); fw = np.ones((n, M), np.float32)
    fm = np.zeros((n, M), np.float32); zn = np.zeros((n, M, dz), np.float32); zu = np.zeros((n, dz), np.float32)
    zero = np.zeros(dz); cf = Z["county_fips"]; dmax = 0.0
    for i in range(n):
        own = str(F["fips"][i]).zfill(5)
        zu[i] = T["ctx"].get(own, zero)
        a, b = off[i], off[i + 1]
        k = a + np.where(elig[a:b])[0]
        if len(k) == 0:
            continue
        k = k[np.argsort(Z["dist_km"][k], kind="stable")[:M]]; L = len(k); nbf = [str(c) for c in cf[Z["nb"][k]]]
        D = _chord_km(np.stack([T["ll"][own]] + [T["ll"][c] for c in nbf]))
        dmax = max(dmax, float(np.abs(D[0, 1:] - Z["dist_km"][k]).max()))
        fD[i, :L + 1, :L + 1] = D
        fy[i, :L] = (yraw[k] - T["mu"]) / T["sd"]; fw[i, :L] = wrel[k]; fm[i, :L] = 1.0
        zn[i, :L] = np.stack([T["ctx"].get(c, zero) for c in nbf])
    if mode == "perm":
        pi = np.random.default_rng(FIELD_SEED).permutation(n)
        fD, fy, fw, fm, zn = fD[pi], fy[pi], fw[pi], fm[pi], zn[pi]
    _FIELD_CACHE["dist_check_km"] = dmax                 # largest centroid-distance disagreement with field_v1D (smoke check)
    assert "burden" in F, "attach_burden first"
    st = np.log1p(100.0 * np.asarray(F["burden"], np.float64)).astype(np.float32)          # [n, 3] regional state at the origin
    zu = np.concatenate([zu, st], 1); zn = np.concatenate([zn, np.broadcast_to(st[:, None], (n, M, st.shape[1]))], 2)
    G = dict(F); G.update(fD=fD, fy=fy, fw=fw, fm=fm, fzu=zu, fzn=np.ascontiguousarray(zn))
    return G


COHORT_SEED = 20261222


def attach_cohorts(F: dict, d: int, mode: str) -> dict:
    """CK (notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md): the pre-origin net arrivals of each county-event over the 72
    observed hours before the origin (the window of hist_features, so no hour after the origin enters). The observed path is
    carried forward over reporting gaps (0 before the first report); its positive hourly increments, with the first hour's
    level counted as an arrival in that hour, are the net arrivals pre_inc [N, 72] (oldest first). The model runs them
    through its phases to split the stock at the origin (asym_host.stock_path_coxian).
      real     real arrival times; stationary kernel (no context)
      restart  all pre-origin arrivals put in the last hour: the clock restarts at the origin (the cohort clock's null)
      restartz restart with the real context cz (the cohort clock's null when the kernel uses context)
      realz    real arrival times; kernel rates from cz = (log1p(100 b) of the three rings, standardised log customers)
      permz    real arrival times; rows of cz permuted over county-events (the non-stationary kernel's null)"""
    import pandas as pd
    assert "burden" in F, "attach_burden first"
    y, obs = F["y_full"].astype(np.float64), F["obs_full"].astype(bool)
    v = np.where(obs[:, d:d + 72], y[:, d:d + 72], np.nan)
    v = pd.DataFrame(v.T).ffill().fillna(0.0).to_numpy().T
    inc = np.clip(np.diff(np.c_[np.zeros(len(v)), v], axis=1), 0.0, None)
    if mode in ("restart", "restartz"):
        inc = np.c_[np.zeros((len(inc), inc.shape[1] - 1)), inc.sum(1)]
    G = dict(F)
    G["pre_inc"] = inc.astype(np.float32)
    if mode in ("realz", "permz", "restartz"):
        lc = np.log(np.asarray(F["cust"], np.float64))
        z = np.c_[np.log1p(100.0 * np.asarray(F["burden"], np.float64)), (lc - lc.mean()) / lc.std()]
        if mode == "permz":
            z = z[np.random.default_rng(COHORT_SEED).permutation(len(z))]
        G["cz"] = z.astype(np.float32)
    return G


def attach_kctx(F: dict, mode: str) -> dict:
    """NSCK (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): standardised public context of the receiving county for the
    ring weights of the restoration kernel (log customers, log customer density, RUCC, co-op share, log1p utilities,
    log1p SAIDI; county statics, no outcome). perm: the rows permuted over county-events (null: a ring profile unrelated to
    the county); the RK burden and everything else are never permuted."""
    import pandas as pd
    st = pd.read_parquet(HERE / "data_v1" / "geography" / "county_statics_v1.parquet"); st["fips"] = st.fips.astype(str).str.zfill(5)
    X = np.column_stack([st.log_cust, st.log_cust_density, st.rucc, st.coop_share, np.log1p(st.n_utilities), np.log1p(st.saidi)]).astype(np.float64)
    X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); X = np.nan_to_num(X, nan=0.0)
    ctx = {f_: X[k] for k, f_ in enumerate(st.fips)}; zero = np.zeros(X.shape[1])
    kz = np.stack([ctx.get(str(f_).zfill(5), zero) for f_ in F["fips"]]).astype(np.float32)
    if mode == "perm":
        kz = kz[np.random.default_rng(KCTX_SEED).permutation(len(kz))]
    G = dict(F); G["kz"] = kz
    return G


def attach_drate(F: dict, d: int, mode: str) -> dict:
    """DR (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): RF's features (z = log1p(100 b) of the three rings, m0 the
    72-h observed maximum before the origin) plus the depletion ratio fr = y0 / max(m0, y0) at the origin (1 where the
    unit had no outage in the 72 h). perm: the rows of (fr, z) permuted jointly over county-events (null: a slowing
    factor with the same distribution, unrelated to the unit); the RK burden, y0 and m0 are never permuted."""
    G = attach_rfrail(F, d, "real")
    y0, m0 = np.asarray(G["y0"], np.float64), np.asarray(G["m0"], np.float64)
    with np.errstate(all="ignore"):
        fr = np.where(m0 > 0, y0 / np.maximum(m0, y0), 1.0)
    fr = np.clip(np.nan_to_num(fr, nan=1.0), 1e-6, 1.0); z = np.asarray(G["fz"], np.float64)
    if mode == "perm":
        pi = np.random.default_rng(DRATE_SEED).permutation(len(fr)); fr, z = fr[pi], z[pi]
    G = dict(G); G["fr"] = fr.astype(np.float32); G["fz"] = z.astype(np.float32)
    return G


def attach_rfrail_input(F: dict, d: int) -> dict:
    """RF control (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, RF amendment 1): RF's information as plain recovery
    inputs of the RK arm, constant over the rollout, zero initial weights: log(y0 / m0) of the stock at the origin
    (m0 as attach_wshape; 1 where the unit had no outage in the 72 h; clipped to [0.01, 1]) and z = log1p(100 b) of the
    three rings. No frailty structure: the rate cannot fall as the residual is worked down."""
    G = attach_wshape(F, d, "real")
    y0, m0 = np.asarray(G["y0"], np.float64), np.asarray(G["m0"], np.float64)
    with np.errstate(all="ignore"):
        ratio = np.where(m0 > 0, y0 / np.maximum(m0, y0), 1.0)
    X = np.c_[np.log(np.clip(ratio, 0.01, 1.0)), np.asarray(G["wz"], np.float64)].astype(np.float32)
    F = dict(F); F["xr"] = np.concatenate([F["xr"], np.repeat(X[:, None, :], F["xr"].shape[1], 1)], -1); F["xr_extra"] = X.shape[-1]
    return F


def burden_path(F: dict, data: str, d: int, dev: np.ndarray) -> np.ndarray:
    """RKD (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md): b_k(t) = b_k(origin - 1) x D_k(t) for rollout hour t, where
    D_k(t) = sum w b_k(origin - 1 + t) / sum w b_k(origin - 1) over the TRAINING units of the same regime and origin-burden
    class (<0.5%, 0.5-5%, >=5% in ring k), pooled over regimes when a cell has fewer than 5 training units (ratio of
    design-weighted means, as RKE2); held after the last available hour; b_k(origin - 1) = 0 gives a zero path. For a
    held-out unit only its own burden in the hour before the origin is read. Returns [N, 144, 3] float32."""
    z = np.load(ROOT / "data" / "interim" / "panel_v1" / f"burden_{data}.npz")
    assert np.array_equal(z["fips"], F["fips"]) and np.array_equal(z["system"], F["system"]) and tuple(z["ring_km"]) == RING_KM
    rings = np.nan_to_num(z["rings"].astype(np.float64)); c0 = int(z["col_origin"])
    fut = rings[:, c0 + d - 1:, :]; b0 = fut[:, 0, :]; ta = fut.shape[1]
    w, reg = F["w"].astype(np.float64), np.asarray(F["regime"]).astype(str)
    isdev = np.zeros(len(w), bool); isdev[dev] = True
    D = np.zeros((len(w), 144, b0.shape[1]))
    for k in range(b0.shape[1]):
        cls = np.digitize(b0[:, k], [.005, .05]); pos = b0[:, k] > 0
        for r in np.unique(reg):
            for c in range(3):
                te = (reg == r) & (cls == c) & pos
                if not te.any():
                    continue
                tr = isdev & te
                if tr.sum() < 5:
                    tr = isdev & (cls == c) & pos
                cur = (w[tr, None] * fut[tr, :, k]).sum(0) / max((w[tr] * b0[tr, k]).sum(), 1e-300)
                full = np.r_[cur, np.repeat(cur[-1], max(144 - ta, 0))][:144]
                D[te, :, k] = full[None, :]
    return (b0[:, None, :] * D).astype(np.float32)


def mix_origins(F0: dict, data: str, ds: list, burden: str | None, seed: int = 20261210) -> dict:
    """RO (notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md): each county-event enters once, at one forecast origin
    drawn uniformly from ds with a fixed generator (the same draw for every arm); its row is that origin's shifted panel
    (shift_origin, + the burden in the hour before that origin). Same rows and compute as single-origin training."""
    N = len(F0["fips"]); pick = np.random.default_rng(seed).integers(0, len(ds), N)
    G_ = None
    for j, d in enumerate(ds):
        Fd = shift_origin(F0, d) if d else F0
        if burden:
            Fd = attach_burden(Fd, data, d, burden)
        if G_ is None:
            G_ = {k: (v.copy() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == N else v) for k, v in Fd.items()}
        rows = pick == j
        for k, v in Fd.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == N:
                G_[k][rows] = v[rows]
    G_["ro_origin"] = np.asarray(ds)[pick]
    return G_


def stack_origins(F: dict, F0: dict, data: str, ds: list, burden: str | None) -> tuple[dict, np.ndarray]:
    """MO (notes/MULTI_ORIGIN_SCOPE_20261211_ZH.md): append, for each extra origin d, the county-events that are out at d
    (stock >= 1% at the origin and observed in its first 48 h, the N1 rows) as extra rows of the panel F, which is already
    shifted to its own origin; each appended row is that origin's shifted panel (+ the burden in the hour before it).
    Every array with one row per county-event is extended. Returns the panel and the source county-event of each
    appended row (main adds an appended row to a fold's training rows only when its county-event is a training unit)."""
    N = len(F["fips"]); src = []
    parts = {k: [v] for k, v in F.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == N}
    for d in ds:
        Fd = shift_origin(F0, d) if d else F0
        if burden:
            Fd = attach_burden(Fd, data, d, burden)
        rows = np.where((Fd["y0"] >= .01) & (Fd["m"][:, :48].sum(1) > 0))[0]
        src.append(rows)
        for k in parts:
            parts[k].append(Fd[k][rows])
    G = dict(F); G.update({k: np.concatenate(v) for k, v in parts.items()})
    return G, np.concatenate(src)


def attach_hist(F: dict, mode: str) -> dict:
    """County outage record in EAGLE-I 2014-2017 (info-ceiling block H; perm = its county-permuted version Hp):
    log1p, standardised over all county-events (pre-frame data, no outcome), missing values set to 0, plus two
    missing-value indicators (no record; no fraction columns)."""
    z = np.load(ROOT / "runs" / "geo_weather_20260924" / "info_ceiling_20260930" / "static.npz", allow_pickle=False)
    assert np.array_equal(z["fips"].astype(str), np.asarray(F["fips"]).astype(str))
    Hm = np.log1p(np.clip(z["H" if mode == "real" else "Hp"].astype(np.float64), 0, None))
    ind = np.c_[np.isnan(Hm[:, 0]), np.isnan(Hm[:, -1]) & ~np.isnan(Hm[:, 0])].astype(np.float64)
    Z = np.nan_to_num((Hm - np.nanmean(Hm, 0)) / (np.nanstd(Hm, 0) + 1e-9), nan=0.0)
    F = dict(F); F["hist"] = np.c_[Z, ind].astype(np.float32)
    return F


def design_weighted(F: dict, dev: np.ndarray, l1: bool = False) -> dict:
    """DATASET_DESIGN v1 section 1 and amendment 2 S7: the training loss weighs county-event i of regime r by
    w_i / Z_r, Z_r = the design-weighted all-zero SSE of r over the training units (regimes with Z_r = 0 left out),
    scaled so the mean weight over observed training cells is 1. l1 (MED): Z_r = the all-zero absolute error."""
    w, reg = F["w"].astype(float), F["regime"].astype(str)
    m, y = F["m"].astype(float), F["y"].astype(float)
    u = np.zeros(len(w))
    for r in sorted(set(reg[dev])):
        ii = dev[reg[dev] == r]
        Z = float((w[ii, None] * m[ii] * (np.abs(y[ii]) if l1 else y[ii] ** 2)).sum())
        if Z > 0:
            u[ii] = w[ii] / Z
    scale = m[dev].sum() / max((m[dev] * u[dev, None]).sum(), 1e-300)
    Ff = dict(F)
    Ff["m_train"] = (m * (u * scale)[:, None]).astype(np.float32)
    return Ff


ASYM_OFF = ("population", "inputs", "all")


def asym_off(F: dict, kind: str, burden=None) -> dict:
    """AsymODE with one asymmetry switched off (notes/THREE_ASYMMETRIES_SCOPE_20261223_ZH.md); call it after shift_origin and
    attach_burden.
      population  SIR type: both flows scale with the customers already out, with a learned seed
      inputs      both networks read the union of the two input lists (arm W+Cin+RKb: the neighbours' outages enter both flows)
      all         SIR type, the same inputs incl. the neighbours' outages as plain inputs, equal width, no ceiling (arm W+Cin)
    Appended inputs start with zero weights."""
    F = dict(F)
    if kind == "population":
        F["sir"] = True; return F
    un, rn = [str(x) for x in F["damage_features"]], [str(x) for x in F["recovery_features"]]
    statics = set(rn[G.N_WEATHER:G.N_WEATHER + G.N_STATIC])                 # the damage network has them as context
    a = [j for j, x in enumerate(rn) if x not in un and x not in statics]; c = [j for j, x in enumerate(un) if x not in rn]
    xu, xr = [F["xu"], F["xr"][..., a]], [F["xr"], F["xu"][..., c]]
    if kind == "all":
        rings = np.log1p(100.0 * burden)[:, None, :].repeat(F["xr"].shape[1], 1).astype(np.float32); xu.append(rings); xr.append(rings)
        F["sir"], F["hidden_r"] = True, 32
    nu, nr = F["xu"].shape[-1], F["xr"].shape[-1]
    F["xu"], F["xr"] = np.concatenate(xu, -1), np.concatenate(xr, -1); F["xu_extra"], F["xr_extra"] = F["xu"].shape[-1] - nu, F["xr"].shape[-1] - nr
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--data", default="e3r2", choices=sorted(DATA))
    ap.add_argument("--arm", default="W+Cin")
    ap.add_argument("--phi", default=None, help="exposure-integrated hazard variant (arm W+Cin+H)")
    ap.add_argument("--keep", default=None, help="regex on hazard feature names")
    ap.add_argument("--train-mask", action="store_true", help="drop EAGLE-I artefact-flagged hours from the training loss")
    ap.add_argument("--mask-placebo", action="store_true", help="with --train-mask: the matched random placebo mask")
    ap.add_argument("--ctx-geo", nargs="*", default=None, help="geographic descriptors added to the county context")
    ap.add_argument("--xu-phi", default=None, help="regex of eih features appended to the damage inputs (hours 72+)")
    ap.add_argument("--xu-phi-variant", default="area")
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--design", default="main", choices=["main", "event", "xb"], help="county-grouped or event-grouped folds; xb: one split from --split-file")
    ap.add_argument("--split-file", default=None, help="XB: split file in this folder holding the --design key (notes/EXTREME_EXTRAPOLATION_SCOPE_20261215_ZH.md)")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--design-weights", action="store_true", help="DATASET_DESIGN v1 loss (design weights, regime-normalised)")
    ap.add_argument("--vuln", default=None, choices=["real", "perm"], help="county vulnerability vector for the DKV arms (perm: county-permuted null)")
    ap.add_argument("--origin-shift", type=int, default=0, help="hours by which the forecast origin is moved later (RESTORATION_KERNEL_DESIGN)")
    ap.add_argument("--burden", default=None, choices=["real", "perm"], help="regional outage burden before the origin for the spatial restoration arms (perm: null)")
    ap.add_argument("--burden-input", default=None, choices=["real", "perm"], help="control: the burden as three plain recovery inputs (zero initial weights), no kernel")
    ap.add_argument("--lr-recovery", type=float, default=None, help="control: learning rate of the recovery network (default: the host's 3e-4)")
    ap.add_argument("--hist", default=None, choices=["real", "perm"], help="pre-frame outage history for arm W+Cin+VH (perm: county-permuted null)")
    ap.add_argument("--onset", default=None, choices=["real", "perm"], help="GRAN: arrival / restoration-step features for the granular-stock arm W+Cin+RK+GS (perm: null)")
    ap.add_argument("--onset-input", default=None, choices=["real", "perm"], help="GRAN control: the same features as plain recovery inputs (zero initial weights)")
    ap.add_argument("--drate", default=None, choices=["real", "perm"], help="DR: depletion ratio and frailty features of the arm W+Cin+RK+DR (perm: joint null)")
    ap.add_argument("--field", default=None, choices=["real", "perm"], help="RRF: neighbours' restoration progress for the arm W+Cin+RK+FLD (perm: neighbour blocks permuted, null)")
    ap.add_argument("--kctx", default=None, choices=["real", "perm"], help="NSCK: county context of the ring weights for the arm W+Cin+RK+NS (perm: rows permuted, null)")
    ap.add_argument("--cohort", default=None, choices=["real", "restart", "realz", "permz", "restartz"], help="CK: pre-origin cohorts for the arm W+Cin+RK+CK (restart: ages 0, null of the cohort clock; realz/permz: kernel context real / permuted)")
    ap.add_argument("--rfrail-input", action="store_true", help="RF control: log(y0/m0) and the burden rings as plain recovery inputs of the RK arm")
    ap.add_argument("--rfrail", default=None, choices=["real", "perm"], help="RF: frailty features (regional burden) of the residual-frailty arm W+Cin+RK+RF (perm: null)")
    ap.add_argument("--wshape", default=None, choices=["real", "perm", "realc", "permc"],
                    help="WS: shape features (regional burden) of the Weibull-shape arm W+Cin+RK+WS (perm: null); WS2: realc / permc add the county size")
    ap.add_argument("--burden-dyn", action="store_true", help="RKD: with --burden real, the burden evolves along the training units' class curve")
    ap.add_argument("--loss", default="mse", choices=["mse", "l1"], help="training loss; l1 = MED, the conditional median trajectory (notes/MEDIAN_TRAJECTORY_SCOPE_20261211_ZH.md)")
    ap.add_argument("--stack-origins", default=None, help="MO: comma-separated extra origins whose out county-events (stock >= 1%%, observed in the first 48 h) are appended as training rows, e.g. 24,72,96 (with --origin-shift)")
    ap.add_argument("--random-origin", default=None, help="RO: comma-separated origin shifts, each county-event trained at one of them drawn at random, e.g. 24,48,72,96 (replaces --origin-shift; evaluate with post_onset.py transfers)")
    ap.add_argument("--asym-off", default=None, choices=ASYM_OFF, help="control: AsymODE with one asymmetry (or all) switched off (notes/THREE_ASYMMETRIES_SCOPE_20261223_ZH.md)")
    ap.add_argument("--lean", action="store_true", help="same training with less memory and time: one fold, inputs freed once the batches are built, masked hours dropped")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.lr_recovery is not None:
        G.LR_RECOVERY = a.lr_recovery
    G.LOSS = a.loss
    F = load(a.data); F0 = F if a.stack_origins else None
    ro = [int(x) for x in a.random_origin.split(",")] if a.random_origin else None
    if ro:
        assert not a.origin_shift and not a.burden_dyn and not a.burden_input and not a.hist and not a.phi, "RO: plain host or RK arms only"
        F = mix_origins(F, a.data, ro, a.burden)
    if a.origin_shift:
        F = shift_origin(F, a.origin_shift)
    if a.burden and not ro:
        F = attach_burden(F, a.data, a.origin_shift, a.burden)
    if a.burden_input:               # control: the same burden as three plain recovery inputs, log1p(100 b), no kernel
        Fb = attach_burden(F, a.data, a.origin_shift, a.burden_input)
        extra = np.log1p(100.0 * Fb["burden"])[:, None, :].repeat(F["xr"].shape[1], 1).astype(np.float32)
        F = dict(F); F["xr"] = np.concatenate([F["xr"], extra], -1); F["xr_extra"] = extra.shape[-1]
    if a.asym_off:
        assert not ro and not a.stack_origins and not a.burden_input and not a.burden_dyn, "asymmetry controls: single origin"
        assert a.arm in {"population": ("W+Cin", "W+Cin+RK", "W+Cin+QO"), "inputs": ("W+Cin+RKb", "W+Cin+QOb"), "all": ("W+Cin",)}[a.asym_off]
        F = asym_off(F, a.asym_off, attach_burden(F, a.data, a.origin_shift, "real")["burden"] if a.asym_off == "all" else None)
    if a.onset or a.onset_input:     # GRAN (notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md)
        assert not ro and not a.stack_origins and not a.burden_input and not (a.onset and a.onset_input), "GRAN: single origin, one onset mode"
        assert bool(a.onset) == a.arm.endswith("+GS"), "--onset goes with the granular-stock arm only"
        F = attach_onset(F, a.data, a.origin_shift, a.onset) if a.onset else attach_onset_input(F, a.data, a.origin_shift, a.onset_input)
    if a.wshape or a.arm.endswith("+WS"):   # WS (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md)
        assert a.wshape and a.arm.endswith("+WS") and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input, \
            "WS: the +WS arm with --wshape, real burden, single origin"
        F = attach_wshape(F, a.origin_shift, a.wshape)
    if a.rfrail or a.arm.endswith("+RF"):   # RF (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md)
        assert a.rfrail and a.arm.endswith("+RF") and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input and not a.wshape, \
            "RF: the +RF arm with --rfrail, real burden, single origin"
        F = attach_rfrail(F, a.origin_shift, a.rfrail)
    if a.drate or a.arm.endswith("+DR"):    # DR (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md)
        assert a.drate and a.arm.endswith("+DR") and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input \
            and not a.wshape and not a.rfrail and not a.rfrail_input, "DR: the +DR arm with --drate, real burden, single origin"
        F = attach_drate(F, a.origin_shift, a.drate)
    if a.kctx or a.arm.endswith("+NS"):     # NSCK (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md)
        assert a.kctx and a.arm.endswith("+NS") and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input \
            and not a.wshape and not a.rfrail and not a.rfrail_input and not a.drate and not a.field and not (a.onset or a.onset_input), \
            "NSCK: the +NS arm with --kctx, real burden, single origin"
        F = attach_kctx(F, a.kctx)
    if a.cohort or a.arm.endswith("+CK"):   # CK (notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md)
        assert a.cohort and a.arm.endswith("+CK") and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input \
            and not a.wshape and not a.rfrail and not a.rfrail_input and not a.drate and not a.field and not a.kctx and not (a.onset or a.onset_input), \
            "CK: the +CK arm with --cohort, real burden, single origin"
        F = attach_cohorts(F, a.origin_shift, a.cohort)
    if a.field or a.arm.endswith("+FLD"):   # RRF (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md)
        assert a.field and a.arm.endswith("+FLD") and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input \
            and not a.wshape and not a.rfrail and not a.rfrail_input and not a.drate and not (a.onset or a.onset_input), \
            "RRF: the +FLD arm with --field, real burden, single origin"
        F = attach_field(F, a.origin_shift, a.field)
    if a.rfrail_input:               # RF control (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, RF amendment 1)
        assert a.arm == "W+Cin+RK" and a.burden == "real" and not ro and not a.stack_origins and not a.burden_input and not a.rfrail \
            and not a.wshape and not (a.onset or a.onset_input), "RF control: the RK arm with real burden, single origin"
        F = attach_rfrail_input(F, a.origin_shift)
    if a.arm == "W+Cin+QL":          # QL (notes/QUEUE_LOAD_SCOPE_20261222_ZH.md): shared load = accumulated damage
        assert not (a.burden or a.burden_input or a.burden_dyn or ro or a.stack_origins), "QL: single origin, no frozen burden"
        F = attach_queue(F, a.data, a.origin_shift)
    if a.arm in ("W+Cin+QO", "W+Cin+QOb"):          # QO (notes/ONE_EQUATION_SCOPE_20261224_ZH.md): shared load = outage still open, hour by hour
        assert not (a.burden or a.burden_input or a.burden_dyn or ro or a.stack_origins), "QO: single origin, no frozen burden"
        F = attach_open(F, a.data, a.origin_shift)
    if a.phi:
        F = attach_phi(F, PANEL[a.data] + a.phi, a.keep)
    if a.hist:                       # notes/RESTORATION_TAIL_AND_WARNING_SCOPE_20261210_ZH.md, VH1
        F = attach_hist(F, a.hist)
    if a.vuln:                       # county vulnerability vector (info_ceiling/vuln_prior.py)
        zv = np.load(ROOT / "data" / "interim" / "panel_v1" / f"vuln_{a.data}.npz")
        assert np.array_equal(zv["fips"], F["fips"]) and np.array_equal(zv["system"], F["system"])
        F = dict(F); F["vuln"] = zv["z" if a.vuln == "real" else "z_perm"].astype(np.float32)
    if a.arm == "STGCRK+Cin":        # neighbour table of the spatio-temporal GCRK (panel_v1/space_v1.py)
        zs = np.load(ROOT / "data" / "interim" / "panel_v1" / f"space_{a.data}.npz")
        assert np.array_equal(zs["fips"], F["fips"]) and np.array_equal(zs["system"], F["system"])
        F = dict(F); F["space"] = dict(nbr=zs["nbr"], wd=zs["wd"], up=zs["up"])
    if a.ctx_geo:
        gi = [list(F["geo_features"].astype(str)).index(g) for g in a.ctx_geo]
        F = dict(F); F["ctx_extra"] = F["geo"][:, gi].astype(np.float32)
    if a.xu_phi:
        import re
        z = np.load(ROOT / "data" / "interim" / "geo_weather" / f"eih_{PANEL[a.data]}{a.xu_phi_variant}.npz")
        assert np.array_equal(z["fips"], F["fips"]) and np.array_equal(z["event"], F["event"])
        names = z["names"].astype(str); cols = [i for i, n in enumerate(names) if re.search(a.xu_phi, n)]
        extra = np.zeros(F["xu"].shape[:2] + (len(cols),), np.float32)
        extra[:, 72:] = z["phi"][..., cols].astype(np.float32)
        F = dict(F); F["xu"] = np.concatenate([F["xu"], extra], -1); F["xu_extra"] = len(cols)
        print("appended to xu:", list(names[cols]), flush=True)
    if a.train_mask:
        tm = ("train_mask_e3" if PANEL[a.data] == "" else f"train_mask_{PANEL[a.data].rstrip('_')}") + \
             ("_placebo" if a.mask_placebo else "") + ".npz"
        F = dict(F); F["m_train"] = np.load(ROOT / "data" / "interim" / "geo_weather" / tm)["m_train"]
        assert F["m_train"].shape == F["m"].shape and (F["m_train"] <= F["m"]).all()
    so = [int(x) for x in a.stack_origins.split(",")] if a.stack_origins else None
    N0 = len(F["fips"])
    if so:
        assert a.origin_shift and not ro and not a.burden_dyn and not a.burden_input and not a.hist and not a.phi and not a.vuln \
            and not a.train_mask and not a.xu_phi and not a.ctx_geo and a.arm in ("W+Cin", "W+Cin+RK"), "MO: plain host or RK arms only"
        assert a.origin_shift not in so
        F, src_app = stack_origins(F, F0, a.data, so, a.burden)
        print(f"MO: {len(src_app)} rows appended from origins {so}", flush=True)
    assert (a.design == "xb") == bool(a.split_file), "XB: --design xb goes with --split-file"
    sp = json.loads((HERE / a.split_file if a.split_file else SPLIT_FILES[a.data]).read_text())
    assert sp["n_units"] == N0
    for k in a.folds:
        out = RUNS / a.label / f"fold{k:02d}"
        if (out / "DONE.json").exists():
            continue
        run = out / "RUNNING"            # scheduling guard: a fold another worker is training right now is skipped
        if run.exists():
            try:
                os.kill(int(run.read_text().strip()), 0); alive = True
            except (ValueError, ProcessLookupError):
                alive = False
            except PermissionError:
                alive = True
            if alive:
                print(f"[{a.label} f{k}] in progress in another process, skipped", flush=True)
                continue
        # I20 never reuses a partial directory, including an existing empty one.
        out.mkdir(parents=True, exist_ok=a.arm != "CRK+Cin")
        run.write_text(str(os.getpid()))
        dev, held = np.array(sp[a.design][str(k)]["dev"]), np.array(sp[a.design][str(k)]["outer"])
        n_app = 0
        if so:                           # MO: appended rows of training county-events only; held-out rows stay at the base origin
            app = N0 + np.where(np.isin(src_app, dev))[0]; n_app = len(app); dev = np.concatenate([dev, app])
        if a.arm == "CRK+Cin" and len(np.unique(F["fips"][dev])) < 32:
            raise ValueError("I20 real training requires at least 32 unique fitting counties")
        t0 = time.time()
        log = lambda s: print(f"[{a.label} f{k}] {s}", flush=True)  # noqa: E731
        Fk = F
        if a.burden_dyn:                 # RKD: per-fold burden path from the training units' curves
            assert a.burden == "real" and a.arm == "W+Cin+RK", "RKD: the time-varying burden goes with the restoration-side kernel only"
            Fk = dict(F); Fk["burden"] = burden_path(F, a.data, a.origin_shift, dev)
        Ff = design_weighted(Fk, dev, l1=a.loss == "l1") if a.design_weights else Fk
        if a.lean:
            assert len(a.folds) == 1 and not a.burden_dyn, "--lean: one fold per process"
            e = G.Engine(Ff, dev, None, a.seed, a.arm); e.trim(144 - a.origin_shift); hb = G.make_batch(Ff, held, e.stats, e.nodes)
            for D in (F, Fk, Ff):
                for q in ("xu", "xr", "xo"): D.pop(q, None)
            e = G.refit(None, None, a.steps, a.seed, a.arm, log=log, engine=e); res = G.export(e, None, held, batch=hb)
        else:
            e = G.refit(Ff, dev, a.steps, a.seed, a.arm, log=log)
            res = G.export(e, Ff, held)
        np.savez_compressed(out / "outer.npz", **res)
        torch.save(dict(model_state=e.model.state_dict(), stats=e.stats, arm=a.arm, steps=a.steps), out / "final.pt")
        extra = {}
        if e.model.dose is not None:
            dk = e.model.dose
            extra = dict(dose_beta=dk.beta.detach().tolist(), dose_eta=dk.eta.detach().tolist(), dose_tau=dk.tau().detach().tolist(),
                         dose_theta_u=dk.theta_u.detach().tolist(), dose_theta_r=dk.theta_r.detach().tolist(), vuln=a.vuln)
            if dk.d_vuln:
                extra.update(dose_gamma_u=dk.gamma_u.detach().tolist(), dose_gamma_r=dk.gamma_r.detach().tolist())
        if e.model.rest is not None:
            rk = e.model.rest
            extra = dict(rest_kappa_l=float(rk.L_SCALE * rk.theta_l.detach()), rest_kappa_b=(rk.B_SCALE * rk.theta_b.detach()).tolist(), burden=a.burden)
            if rk.side in ("queue", "open", "open both"):       # QL, QO: the own weight is on the accumulated damage, same scale as the rings
                extra["rest_kappa_l"] = None; extra["queue_kappa"] = [float(rk.B_SCALE * rk.theta_l.detach()), *(rk.B_SCALE * rk.theta_b.detach()).tolist()]
            if rk.side in ("both", "open both"):
                extra["rest_damage_coef"] = (rk.U_SCALE * rk.theta_u.detach()).tolist()
        if e.model.gran is not None:
            gs = e.model.gran
            rc, rf = gs.rates()
            extra.update(gran_rho_c=float(rc.detach()), gran_rho_f=float(rf.detach()), gran_a=float(gs.a.detach()), gran_w=gs.w.detach().tolist(),
                         gran_phi_mean_held=float(np.mean(res["phi"])) if "phi" in res else None)
        if e.model.wshape is not None:
            ws = e.model.wshape
            extra.update(wshape_a=float(ws.a.detach()), wshape_w=ws.w.detach().tolist(),
                         wshape_k_median_held=float(np.median(res["kshape"])) if "kshape" in res else None)
        extra["wshape"] = a.wshape
        if e.model.rfrail is not None:
            rf = e.model.rfrail
            extra.update(rfrail_c=float(rf.c.detach()), rfrail_v=rf.v.detach().tolist(),
                         rfrail_theta_median_held=float(np.median(res["theta_frail"])) if "theta_frail" in res else None)
        extra["rfrail"] = a.rfrail
        extra["rfrail_input"] = a.rfrail_input
        extra["drate"] = a.drate
        if e.model.field is not None:
            fl = e.model.field
            extra.update(field_beta=float(fl.beta.detach()), field_ell_km=float(torch.exp(fl.log_ell.detach())), field_s=float(torch.exp(fl.log_s.detach())),
                         field_mean_held_q=[float(np.quantile(res["field_mean"], q)) for q in (.1, .5, .9)] if "field_mean" in res else None)
        extra["field"] = a.field
        if e.model.rest is not None and e.model.rest.mod is not None:
            with torch.no_grad():
                wr = e.model.rest.ring_weights(torch.from_numpy(np.ascontiguousarray(Ff["kz"][held].astype(np.float32)))).numpy() * e.model.rest.B_SCALE
            extra.update(nsck_kappa_held_q={f"ring{j}": [float(np.quantile(wr[:, j], q)) for q in (.1, .5, .9)] for j in range(wr.shape[1])})
        if e.model.cohort is not None:    # CK: learned phase rates (restoration relative to the host's, progression) on held units
            ck = e.model.cohort
            with torch.no_grad():
                zc = torch.from_numpy(np.ascontiguousarray(Ff["cz"][held].astype(np.float32))) if "cz" in Ff else None
                mu_, nu_ = (t_.numpy() for t_ in ck(zc))
            extra.update(ck_a=ck.a.detach().tolist(), ck_c=ck.c.detach().tolist(),
                         ck_mu_held_q=[[float(np.quantile(mu_[:, j], q)) for q in (.1, .5, .9)] for j in range(mu_.shape[1])],
                         ck_nu_held_q=[[float(np.quantile(nu_[:, j], q)) for q in (.1, .5, .9)] for j in range(nu_.shape[1])])
        extra["cohort"] = a.cohort
        extra["kctx"] = a.kctx
        extra["onset"] = a.onset
        extra["onset_input"] = a.onset_input
        extra["origin_shift"] = a.origin_shift
        extra["burden_dyn"] = bool(a.burden_dyn)
        extra["random_origin"] = ro
        if so:
            extra["stack_origins"] = so; extra["stack_rows_train"] = n_app
        extra["lr_recovery"] = G.LR_RECOVERY
        extra["burden_input"] = a.burden_input
        if a.asym_off:
            extra["asym_off"] = a.asym_off
            if e.model.seed_raw is not None:
                extra["sir_seed"] = float(torch.nn.functional.softplus(e.model.seed_raw.detach()))
        if a.loss != "mse":
            extra["loss"] = a.loss
        if a.arm == "CRK+Cin":
            extra.update(kernel_trace=e.training_trace, microbatch=e.microbatch_size)
        if e.model.haz_beta is not None:
            beta = e.model.haz_beta.detach().numpy()
            top = np.argsort(-beta)[:12]
            extra = dict(beta_nonzero=int((beta > 0).sum()), beta_top={str(F["phi_names"][i]): float(beta[i]) for i in top})
        (out / "DONE.json").write_text(json.dumps(dict(label=a.label, data=a.data, arm=a.arm, phi=a.phi, keep=a.keep, train_mask=a.train_mask, mask_placebo=a.mask_placebo, ctx_geo=a.ctx_geo, xu_phi=a.xu_phi, design=a.design, design_weights=a.design_weights, fold=k,
                                                       steps=a.steps, seed=a.seed, fit_loss=e.last_loss,
                                                       seconds=round(time.time() - t0, 1), **extra), indent=1) + "\n")
        run.unlink(missing_ok=True)
        log(f"done in {time.time() - t0:.0f} s, fit loss {e.last_loss:.4e}")


if __name__ == "__main__":
    main()
