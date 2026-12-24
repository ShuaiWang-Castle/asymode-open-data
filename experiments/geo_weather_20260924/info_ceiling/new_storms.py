"""Do the three asymmetries help on storms that no model of this paper has met? (notes/NEW_STORMS_SCOPE_20261224_ZH.md)

  python new_storms.py draw            80 storms of the frame of DATASET_DESIGN.md: never drawn, never used, clear of every storm drawn before
  python new_storms.py build <i> <n>   storm by storm in the random order of the draw: county gates, weather, county sample, panel, neighbours' outages
  python new_storms.py features        model inputs and design weights of the storms that are built
  python new_storms.py check <storm ...>   the same code on development storms against the stored inputs and held-out forecasts
  python new_storms.py read            the registered reading (once) -> results/v1/info_ceiling/new_storms.json
  python new_storms.py mix             after the reading, description only: how mild the new storms are beside the development storms -> storm_mix.json

The models are the frozen five-fold models of the US panel; nothing is trained. Gates, county sampling, panel and inputs are the functions that
built the development panel. Weather comes from the public ERA5 store (ARCO-ERA5); of every hourly field only the compressed blocks with the rows
of the storm are read, and only hours that reach a scored input. Counts of county-hours that the design keeps closed are never read."""
from __future__ import annotations

import json
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
for p in (ROOT / "experiments" / "open_gcrk_20260919", ROOT / "src", ROOT / "scripts", EXP, EXP / "panel_v1", HERE):
    sys.path.insert(0, str(p))
from frame_common import HORIZON_H, INTERIM, OUT, PREFIX_H  # noqa: E402

NEW, CHECK = OUT / "new", OUT / "new_check"
SEED, PER_REGIME, REG = 20261224, 20, ("winter", "synoptic_wind", "convective", "heavy_rain")
ORIGINS, RADII, T = (24, 48, 72, 96), (50, 150, 300), PREFIX_H + HORIZON_H
STORE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
R0, R1, C0, C1, ROW = 160, 265, 940, 1177, 1440 * 4          # the panel's box: 50..24 N, -125..-66 E
FIELDS = {"2m_temperature": ("t2m", 24), "2m_dewpoint_temperature": ("d2m", 24), "volumetric_soil_water_layer_1": ("swvl1", 24), "total_precipitation": ("tp", 24), "snowfall": ("sf", 24),
          "10m_wind_gust_since_previous_post_processing": ("fg10", 24), "10m_u_component_of_wind": ("u10", 84), "10m_v_component_of_wind": ("v10", 84), "convective_available_potential_energy": ("cape", 84),
          "total_cloud_cover": ("tcc", 84), "surface_pressure": ("sp", 84), "precipitation_type": ("ptype", 72)}          # name in the panel, first hour that reaches a scored input (trailing windows: 72 h and 12 h)


def draw() -> None:
    from draw import pps_systematic
    d = pd.read_parquet(OUT / "draws.parquet"); col = [c for c in d.columns if c.startswith("tr")][0]; sc = pd.read_parquet(OUT / "system_counties.parquet"); dom = sc.groupby("system").fips.apply(set).to_dict()
    D = d[d[col] == "D"]; U = d[(d[col] == "U") & ~d.used & ~d.blocked_by_C & d.regime.isin(REG)].copy(); near = pd.Timedelta(days=16); fam = set(D.family); W = [(w, dom[s]) for s, w in zip(D.system, D.window_start)]
    U = U[[f not in fam and not any(abs(w - v) <= near and dom[s] & F for v, F in W) for s, f, w in zip(U.system, U.family, U.window_start)]]; rng = np.random.default_rng(SEED); out = []
    for r in REG:
        F = U[U.regime == r].sort_values(["period", "region", "origin"], kind="stable"); sel, pi = pps_systematic(F.M.to_numpy(), PER_REGIME, rng); g = F[sel].copy(); g["pi"] = pi[sel]; g["frame"] = len(F); out.append(g)
    g = pd.concat(out); g["rank"] = rng.permutation(len(g)); g = g.sort_values("rank")[["rank", "system", "regime", "family", "origin", "window_start", "pi", "M", "season", "compound", "region", "period", "used", "frame"]]
    NEW.mkdir(exist_ok=True); assert not (NEW / "draws.parquet").exists(), "drawn once"; g.to_parquet(NEW / "draws.parquet", index=False)
    rec = dict(seed=SEED, per_regime=PER_REGIME, frame=g.groupby("regime").frame.first().astype(int).to_dict(), families=int(g.family.nunique()), order=g.system.tolist(), regime=g.regime.tolist(), pi=[round(float(x), 5) for x in g.pi])
    (EXP / "data_provenance" / "new_storms_draw.json").write_text(json.dumps(rec, indent=1) + "\n"); print({k: rec[k] for k in ("frame", "families")}, "storms", len(g)); print(g.groupby("regime").agg(M=("M", "median"), first=("origin", "min"), last=("origin", "max")))


# ---------------------------------------------------------------- weather: ranged reads
_S = None; GOT = [0]


def _get(u, a, b):
    global _S
    import requests
    if _S is None:
        _S = requests.Session(); _S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=48, pool_maxsize=48, max_retries=5))
    for k in range(6):
        try:
            r = _S.get(u, headers={"Range": f"bytes={a}-{b}"}, timeout=60); r.raise_for_status(); assert r.status_code == 206; GOT[0] += len(r.content); return r.content
        except (requests.RequestException, AssertionError):
            if k == 5: raise
            time.sleep(2 ** k)


def field(var: str, t: pd.Timestamp, north: bool) -> np.ndarray:
    """One hourly field over the box; rows north of 44.5 N stay empty unless `north`."""
    import numcodecs
    u = f"{STORE}/{var}/{int((t - pd.Timestamp('1900-01-01')) / pd.Timedelta(hours=1))}.0.0"; h = _get(u, 0, 511); ver, vlz, flags, ts, nbytes, bs, cb = struct.unpack("<BBBBiii", h[:16])
    assert (nbytes, ts, bs) == (721 * ROW, 4, 524288) and not flags & 0b10, "another layout of the store"
    nb = -(-nbytes // bs); st = np.frombuffer(h[16:16 + 4 * nb], "<i4").astype(int); order = np.sort(st); end = {int(x): int(order[i + 1]) if i + 1 < nb else cb for i, x in enumerate(order)}; ks = [1, 2] if north else [2]
    lo, hi = min(st[k] for k in ks), max(end[int(st[k])] for k in ks); body = _get(u, lo, hi - 1); a = np.full(nbytes // 4, np.nan, "<f4")
    for k in ks:                                             # a compressed block becomes a buffer of its own
        b = body[st[k] - lo:end[int(st[k])] - lo]; a[k * bs // 4:(k + 1) * bs // 4] = np.frombuffer(numcodecs.blosc.decompress(struct.pack("<BBBBiii", ver, vlz, flags, ts, bs, bs, 20 + len(b)) + struct.pack("<i", 20) + b), "<f4")
    return a.reshape(721, 1440)[R0:R1, C0:C1].copy()


def weather(s: str, t0: pd.Timestamp, north: bool) -> list[Path]:
    """The storm's fields in the files that the panel builders read; hours before a field's first needed hour repeat that hour."""
    import xarray as xr
    import fetch_era5_v1 as FE
    times = pd.date_range(t0, periods=T, freq="h"); jobs = [(v, h) for v, (_, h0) in FIELDS.items() for h in range(h0, T)]; X = {n: np.empty((T, R1 - R0, C1 - C0), np.float32) for n, _ in FIELDS.values()}

    def one(j): X[FIELDS[j[0]][0]][j[1]] = field(j[0], times[j[1]], north)
    with ThreadPoolExecutor(32) as ex: list(ex.map(one, jobs))
    for n, h0 in FIELDS.values():                            # cells and hours that reach no scored input repeat the nearest one that was read
        X[n][:h0] = X[n][h0]
        if not north: X[n][:, :22] = X[n][:, 22:23]
    lat, lon = 50.0 - 0.25 * np.arange(R1 - R0), -125.0 + 0.25 * np.arange(C1 - C0); files = FE.paths(s)
    for f, names in zip(files, (("u10", "v10", "t2m", "d2m", "cape", "swvl1", "tcc", "sp", "tp", "sf"), ("fg10",), ("ptype",))):
        f.parent.mkdir(parents=True, exist_ok=True); xr.Dataset({n: (("valid_time", "latitude", "longitude"), X[n]) for n in names}, coords=dict(valid_time=times.values, latitude=lat, longitude=lon)).to_netcdf(f, engine="h5netcdf")
    return files


# ---------------------------------------------------------------- one storm
def rings(df: pd.DataFrame, fips: list[str], origin: pd.Timestamp, closed: set) -> np.ndarray:
    """Share of the other counties' customers out within 0-50, 50-150 and 150-300 km, hourly from 24 h before the origin (as restore_capacity.export); closed counties are left out."""
    g = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1"); g.columns = [c.strip() for c in g.columns]; g["GEOID"] = g.GEOID.str.zfill(5)
    cu = pd.read_parquet(INTERIM / "eaglei_county_customers_2024.parquet")["customers"]; cu.index = cu.index.astype(str).str.zfill(5); g = g[g.GEOID.isin(cu.index)].reset_index(drop=True); col = {x: j for j, x in enumerate(g.GEOID)}
    la, lo, c = np.radians(g.INTPTLAT.to_numpy()), np.radians(g.INTPTLONG.to_numpy()), cu.reindex(g.GEOID).to_numpy(float) * ~g.GEOID.isin(closed).to_numpy(); t0 = origin - pd.Timedelta(hours=24); H = 168
    d = df[(df.ts >= t0) & (df.ts < t0 + pd.Timedelta(hours=H))].copy(); d["j"] = d.fips.map(col); d = d.dropna(subset=["j", "customers_out"]); d = d[~d.fips.isin(closed)]; d["h"] = ((d.ts - t0) / pd.Timedelta(hours=1)).astype(int)
    q = d.groupby(["j", "h"]).customers_out.sum() / 4.0; M = np.zeros((len(g), H)); M[q.index.get_level_values(0).astype(int), q.index.get_level_values(1)] = q.to_numpy(float); out = np.zeros((len(fips), H, 3), np.float32)
    for i, f in enumerate(fips):
        if f not in col: continue
        k = col[f]; km = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la - la[k]) / 2) ** 2 + np.cos(la[k]) * np.cos(la) * np.sin((lo - lo[k]) / 2) ** 2)); km[k] = np.inf
        for r, (a, b) in enumerate(zip((-1, *RADII[:2]), RADII)):
            m = (km > a) & (km <= b); s = float(c[m].sum()); out[i, :, r] = np.clip(M[m].sum(0) / max(s, 1.0), 0, 1) if s > 0 else 0.0
    return out


class Builder:
    def __init__(self, folder: Path, mask: bool = True):
        import build_frame as FR
        import build_panels as BPV
        import gates as GT
        import sample_counties as SC
        self.dir, self.mask, self.BPV, self.GT, self.SC = folder, mask, BPV, GT, SC; (folder / "panels").mkdir(parents=True, exist_ok=True); (folder / "counties").mkdir(exist_ok=True)
        self.sy = pd.read_parquet(OUT / "systems.parquet").set_index("system"); self.sc = pd.read_parquet(OUT / "system_counties.parquet"); self.st = GT.FixedGates(FR.load_exclusions("data_provenance/operator_exclusions.csv")); self.cm = GT.CMask()
        self.W, self.w, self.nn = SC.pop_weights(), BPV.area_weights(), BPV.neighbours(); self.denom = pd.read_parquet(INTERIM / "eaglei_county_customers_2024.parquet")["customers"]
        GT.LOOKBACK_D = json.loads((EXP / "data_provenance" / "gate_audit_D.json").read_text())["lookback_days"]

    def one(self, s: str) -> dict:
        from asymode.panel import attach_denominator, build_panel
        import build_panel216 as BP
        import build_v3p as V
        f, t = self.dir / "panels" / f"panel216w_{s}.npz", time.time()
        if f.exists() or (self.dir / "counties" / f"{s}.none").exists(): return {}
        t0, origin = pd.Timestamp(self.sy.at[s, "window_start"]), pd.Timestamp(self.sy.at[s, "origin"]); w1 = t0 + pd.Timedelta(hours=T); d = self.SC.gate_domain(s, self.sy, self.sc, self.st, self.cm); dom = d.fips[d.gated].tolist()
        if not dom: (self.dir / "counties" / f"{s}.none").write_text("no county passes the gates\n"); return dict(system=s, counties=0)
        need = set(dom) | {x for y in dom for x in self.nn[y]}; top = min(int(self.w.i[self.w.fips.isin(need)].min()), int(self.W.row[self.W.fips.isin(need)].min()) - R0); GOT[0] = 0; files = weather(s, t0, top < 22); tw = time.time() - t
        c = self.SC.sample_one(s, d, self.W); fips = c.fips[c.sampled].tolist(); df = self.BPV.eaglei_window(t0, w1, self.cm)
        p = attach_denominator(build_panel(df, t0, w1 - pd.Timedelta(minutes=15), fips=fips, service_rule="pre_window", lookback_days=self.GT.LOOKBACK_D), self.denom, "eaglei_2024_modelled"); assert p["fips"] == fips
        y15 = np.where(p["observed"], p["y"], np.nan).reshape(len(fips), T, 4); obs = np.isfinite(y15).any(-1)
        with np.errstate(all="ignore"): y = np.where(obs, np.nanmean(np.where(obs[..., None], y15, 0), -1), np.nan)
        nbr = sorted({g for x in fips for g in self.nn[x]}); P = self.dir / "panels"
        np.savez(P / f"panel216_{s}.npz", event=s, fips=np.array(fips), y=y.astype(np.float32), observed=obs, denominator=p["denominator"], channels=np.array(BP.CHANNELS + ["clock_sin", "clock_cos"]), ts=np.array(pd.date_range(t0, periods=T, freq="h").astype(str)), nbr_fips=np.array(nbr), nbr_of=np.array([self.nn[x] for x in fips]))
        BP.OUT = P; r = V.panel(s, t0, self.w); m = self.cm.m; closed = set(m.fips[(m.s < w1) & (m.e >= origin - pd.Timedelta(hours=24))]) if self.mask else set(); r["rings"] = rings(df, fips, origin, closed)
        c.to_parquet(self.dir / "counties" / f"{s}.parquet", index=False); np.savez_compressed(f, **r); (P / f"panel216_{s}.npz").unlink()
        for x in files: x.unlink()
        return dict(system=s, counties=len(fips), closed_counties=len(closed), megabytes=round(GOT[0] / 1e6), seconds_weather=round(tw), seconds=round(time.time() - t))


def build(i="0", n="1") -> None:
    g = pd.read_parquet(NEW / "draws.parquet").sort_values("rank"); B = Builder(NEW)
    for k, s in zip(g["rank"], g.system):
        if k % int(n) == int(i): r = B.one(s); print(time.strftime("%H:%M:%S"), k, r, flush=True)


def features(folder: Path = NEW, name: str = "v1N") -> dict:
    """features_v1.features on the storms that are built, the neighbours' outages beside them."""
    import features_v1 as FV
    for x in ("geography_v1.parquet", "geography_ext_v1.parquet", "county_statics_v1.parquet"):
        if not (folder / x).exists(): (folder / x).symlink_to(OUT / x)
    done = sorted(x.stem for x in (folder / "counties").glob("*.parquet")); pd.concat([pd.read_parquet(folder / "counties" / f"{s}.parquet") for s in done]).to_parquet(folder / "county_sample_N.parquet", index=False); FV.OUT = folder; arr = FV.features("N")
    R = np.concatenate([np.load(folder / "panels" / f"panel216w_{s}.npz")["rings"] for s in done]); key = [(s, f) for s in done for f in np.load(folder / "panels" / f"panel216w_{s}.npz")["fips"].astype(str)]; assert key == list(zip(arr["system"].astype(str), arr["fips"].astype(str)))
    np.savez_compressed(OUT / f"features_{name}.npz", **arr); np.savez_compressed(OUT / f"burden_{name}.npz", fips=arr["fips"], system=arr["system"], rings=R, ring_km=np.array(RADII), col_origin=np.array(24)); print(name, "county-events", len(key), "storms", len(done)); return arr


# ---------------------------------------------------------------- frozen models on new rows
def rollout(F0: dict, data: str, arm_name: str, d: int, folds=(1, 2, 3, 4, 5)) -> np.ndarray:
    """Paths of the next 48 hours at origin +d from each fold's frozen model [fold, row, hour]."""
    import torch
    import screen
    from asymode import gcrk_train as G
    from evidence import RUNS
    from forecast_table import ARMS
    how, lab, arm, x = ARMS[arm_name]; torch.set_num_threads(2); Fe = screen.shift_origin(F0, d); Fb = screen.attach_burden(Fe, data, d, "real"); b = Fb["burden"]; Fe = Fb if "RK" in arm else Fe; out = []
    if how == "off": Fe = screen.asym_off(Fe, x, b if x == "all" else None)
    elif x: e = np.log1p(100.0 * b)[:, None, :].repeat(Fe["xr"].shape[1], 1).astype(np.float32); Fe = dict(Fe); Fe["xr"] = np.concatenate([Fe["xr"], e], -1); Fe["xr_extra"] = 3
    n = len(Fe["y0"])
    for k in folds:
        ck = torch.load(RUNS / lab / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fe, np.arange(min(64, n)), None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        if e.model.rest is not None: e.model.rest.open = True
        out.append(G.export(e, Fe, np.arange(n))["P"][:, :48].astype(np.float32))
    return np.stack(out)


def check(*storms) -> None:
    """Development storms through the same code: inputs, neighbours' outages, weights and held-out forecasts must be those on file."""
    import screen
    from forecast_table import F as CACHED
    d = pd.read_parquet(OUT / "draws.parquet"); CHECK.mkdir(exist_ok=True); d[d.system.isin(storms)].to_parquet(CHECK / "draws.parquet", index=False); B = Builder(CHECK, mask=False)
    for s in storms: print(B.one(s), flush=True)
    a, z = features(CHECK, "v1check"), screen.load("v1D"); Z = np.load(OUT / "burden_v1D.npz"); at = {k: i for i, k in enumerate(zip(z["system"].astype(str), z["fips"].astype(str)))}; ii = np.array([at[k] for k in zip(a["system"].astype(str), a["fips"].astype(str))]); print("rows", len(ii), "of", int(np.isin(z["system"].astype(str), storms).sum()), "on file")
    for k in ("xu", "xr", "xo"): x, y = a[k][:, 24:], z[k][ii][:, 24:]; print("%-9s largest difference %.2e, largest value %.2e" % (k, np.abs(x - y).max(), np.abs(y).max()))
    for k in ("y0", "y", "m", "geo", "cust", "pi_c", "h_c", "y_full"): print("%-9s largest difference %.2e" % (k, np.nanmax(np.abs(a[k].astype(float) - z[k][ii].astype(float)))))
    print("rings     largest difference %.2e" % np.abs(np.load(OUT / "burden_v1check.npz")["rings"] - Z["rings"][ii]).max()); fold = {s: k for s, k in json.loads((EXP / "splits_v1D.json").read_text())["event_groups"].items()}; F0 = {k: a[k] for k in a}
    for name in ("AsymODE s1", "none s1", "no inputs s1", "no rates s1"):
        ref = np.load(CACHED(name))
        for j, o in enumerate(ORIGINS): P = rollout(F0, "v1check", name, o); mine = np.stack([P[fold[s] - 1, i] for i, s in enumerate(a["system"].astype(str))]); print("%-12s +%d h: largest difference of the paths %.2e" % (name, o, np.nanmax(np.abs(mine - ref[j][ii]))))


def read(data: str = "v1N") -> None:
    """The registered reading. Row: county-event and origin with at least 1% of the customers out; its error is the mean over the five fold models of
    |forecast - record| of the 90% restoration time. Design weights; 2,000 resamples of storm families within regime."""
    import screen
    from evidence import t90_of
    from forecast_table import ARMS
    from post_onset import etr, ratio_ci
    from probe import B, BOOT_SEED, RES
    from three_asym import p_value
    z = np.load(OUT / f"features_{data}.npz"); F0 = {k: z[k] for k in z.files}; reg, fam = F0["regime"].astype(str), F0["family"].astype(str); keys = sorted(set(zip(reg, fam))); gid = {k: j for j, k in enumerate(keys)}; g = np.array([gid[k] for k in zip(reg, fam)])
    rng = np.random.default_rng(BOOT_SEED); counts = np.zeros((B, len(keys)))
    for r in REG:
        js = np.array([gid[k] for k in keys if k[0] == r], int)
        if len(js): counts[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    Y0, To, sel, near = [], [], [], []
    for d in ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); Y0.append(y0); To.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); sel.append((y0 >= .01) & (m[:, :48].sum(1) > 0)); near.append(screen.attach_burden(Fs, data, d, "real")["burden"][:, 1])
    T, ok, near = np.concatenate(To), np.concatenate(sel), np.concatenate(near); W, G, R, S, O = np.tile(F0["w"].astype(float), 4), np.tile(g, 4), np.tile(reg, 4), np.tile(F0["system"].astype(str), 4), np.repeat(ORIGINS, len(g)); A, E = {}, {}
    for name in ARMS:
        t = [np.stack([t90_of(p.astype(float), Y0[j]) for p in rollout(F0, data, name, d)]) for j, d in enumerate(ORIGINS)]; t = np.concatenate(t, 1); A[name], E[name] = np.abs(t - T).mean(0), (t - T).mean(0); ok &= ~np.isnan(A[name]); print(name, "forecast", flush=True)
    ci = lambda a, b, s: ratio_ci(a, b, s, W, keys, g=G, counts=counts); full = lambda n: f"AsymODE s{n[-1]}"; mean = lambda v, s: float(np.average(v[s], weights=W[s])); hi, lo = ok & (near >= .005), ok & (near < .005)

    def wmean(v, s): q = counts @ np.bincount(G[s], (W * v)[s], len(keys)), counts @ np.bincount(G[s], W[s], len(keys)); u = q[1] > 0; x = q[0][u] / q[1][u]; return [mean(v, s), float(np.quantile(x, .025)), float(np.quantile(x, .975))]

    def split(a, b):                                         # gain where over 0.5% of the neighbours' customers are out minus the gain elsewhere
        s = lambda v, m: counts @ np.bincount(G[m], (W * v)[m], len(keys)); p = (1 - (W * a)[hi].sum() / (W * b)[hi].sum()) - (1 - (W * a)[lo].sum() / (W * b)[lo].sum()); bh, bl = s(b, hi), s(b, lo); u = (bh > 0) & (bl > 0); x = (1 - s(a, hi)[u] / bh[u]) - (1 - s(a, lo)[u] / bl[u]); return [float(p), float(np.quantile(x, .025)), float(np.quantile(x, .975))], float(min(1, 2 * (1 + min((x <= 0).sum(), (x >= 0).sum())) / (1 + len(x))))
    rows = lambda s: dict(rows=int(s.sum()), storms=int(len(set(G[s]))), recorded=mean(T, s)); two = lambda n: (A[f"{n} s1"] + A[f"{n} s2"]) / 2; res = dict(**rows(ok), systems=int(len(set(S))), county_events=int(len(g)), by_regime_rows={r: rows(ok & (R == r)) for r in REG if (ok & (R == r)).any()}, error={k: mean(v, ok) for k, v in A.items()}, early={k: wmean(-v, ok) for k, v in E.items()})
    res["primary"] = ci(A["AsymODE s1"], A["none s1"], ok); res["primary_passed"] = bool(res["primary"][1] > 0); d, pd_ = split(A["AsymODE s1"], A["none s1"]); pv = lambda a, b: p_value(a, b, ok, W, G, counts)
    fam4 = {"grows with the load": (d, pd_), "inputs": (ci(A["AsymODE s1"], A["no inputs s1"], ok), pv(A["AsymODE s1"], A["no inputs s1"])), "rates": (ci(two("AsymODE"), two("no rates"), ok), pv(two("AsymODE"), two("no rates"))), "population": (ci(A["AsymODE s1"], A["no populations s1"], ok), pv(A["AsymODE s1"], A["no populations s1"]))}
    order, good, res["secondary"] = sorted(fam4, key=lambda k: fam4[k][1]), True, {}
    for i, k in enumerate(order): good = good and fam4[k][1] < .05 / (4 - i); res["secondary"][k] = dict(value=fam4[k][0], p=fam4[k][1], passed=bool(good and fam4[k][0][0] > 0))
    cells = {"neighbours out 0-0.005": lo, "neighbours out 0.005-0.05": ok & (near >= .005) & (near < .05), "neighbours out 0.05-inf": ok & (near >= .05), "neighbours out 0.005-inf": hi, "all": ok, **{f"origin {o}": ok & (O == o) for o in ORIGINS}, **{f"regime {r}": ok & (R == r) for r in REG}}
    res["cells"] = {n: {c: dict(**rows(s), asymode=mean(A[full(n)], s), control=mean(A[n], s), lower_by=ci(A[full(n)], A[n], s), early=dict(asymode=wmean(-E[full(n)], s), control=wmean(-E[n], s))) for c, s in cells.items() if s.sum() > 9} for n in ARMS if not n.startswith("AsymODE")}
    a, b = (np.bincount(G[ok], (W * A[k])[ok], len(keys)) for k in ("AsymODE s1", "none s1")); infl = np.argsort(-(b - a))[:2]; res["without_two_most_helpful_storms"] = ci(A["AsymODE s1"], A["none s1"], ok & ~np.isin(G, infl))
    f = lambda v: "%.1f%% [%.1f, %.1f]" % tuple(100 * x for x in v); print("storms", res["storms"], "rows", res["rows"], "| PRIMARY: three asymmetries against none, error lower by", f(res["primary"]), "PASSED" if res["primary_passed"] else "NOT passed")
    for k, v in res["secondary"].items(): print("  %-22s %s  p %.4f  %s" % (k, f(v["value"]), v["p"], "passed" if v["passed"] else "not passed"))
    if data == "v1N": (RES / "new_storms.json").write_text(json.dumps(res, indent=1) + "\n")


def mix() -> None:
    """Weight of the scored rows by the share of customers out 50-150 km away at the origin, and the customers under warnings of the storms drawn."""
    import screen
    from post_onset import etr
    from probe import RES
    draws = {"dev": pd.read_parquet(OUT / "draws.parquet"), "new": pd.read_parquet(NEW / "draws.parquet")}; R = {}
    for key, data in (("dev", "v1D"), ("new", "v1N")):
        z = np.load(OUT / f"features_{data}.npz"); F0 = {k: z[k] for k in z.files}; To, ok, near = [], [], []
        for d in ORIGINS: Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); To.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); ok.append((y0 >= .01) & (m[:, :48].sum(1) > 0)); near.append(screen.attach_burden(Fs, data, d, "real")["burden"][:, 1])
        T_, ok, near = np.concatenate(To), np.concatenate(ok), np.concatenate(near); W, S, G = np.tile(F0["w"].astype(float), 4), np.tile(F0["system"].astype(str), 4), np.tile(F0["regime"].astype(str), 4); D = draws[key].set_index("system").loc[sorted(set(F0["system"].astype(str)))]; c = {"low": near < .005, "middle": (near >= .005) & (near < .05), "high": near >= .05}
        R[key] = dict(rows=int(ok.sum()), storms=len(set(S[ok])), recorded=float(np.average(T_[ok], weights=W[ok])), **{k: float(W[ok & v].sum() / W[ok].sum()) for k, v in c.items()}, storms_by_class={k: len(set(S[ok & v])) for k, v in c.items()}, without_tropical={k: float(W[ok & v & (G != "tropical")].sum() / W[ok & (G != "tropical")].sum()) for k, v in c.items()}, customers_under_warnings={r: float(v) for r, v in D.groupby("regime").M.median().items()})
    (RES / "storm_mix.json").write_text(json.dumps(R, indent=1) + "\n"); print(json.dumps(R, indent=0))


if __name__ == "__main__":
    {"draw": draw, "build": build, "features": lambda: features(), "check": check, "read": read, "mix": mix}[sys.argv[1]](*sys.argv[2:])
