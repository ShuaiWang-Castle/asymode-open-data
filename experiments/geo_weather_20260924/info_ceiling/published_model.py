"""The published self-exciting model (baselines/zhu_hawkes.py) as a row of the main forecast table (descriptive; notes/ZHU_BASELINE_SCOPE_20261209_ZH.md, last section).

The first comparison was not even: that model had been trained on the squared error, AsymODE on the absolute error, and it had forecasts at one origin only.
Here it has the data, folds, design weights, loss, number of steps, training origin (hour 48) and seed of AsymODE, and forecasts from the same four origins.

  python published_model.py train 1 2 3 4 5   one model per fold -> runs/.../v1r48_zhum_s1/fold0k/final.pt
  python published_model.py apply             90% restoration times: held-out development storms, both sets of new storms -> outside/ZHb_<set>.npy
  python published_model.py check             the neighbour table made here against the stored one of the development storms"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import new_outside as NO  # first: it puts src/ on the path
import evidence as E
from evidence import ORIGINS, RUNS, t90_of
from probe import ROOT, folds

sys.path.insert(0, str(ROOT / "experiments" / "geo_weather_20260924" / "baselines"))
LABEL, SHIFT, STEPS, SEED = "v1r48_zhum_s1", 48, 900, 1


def space(z):
    """At most eight nearest sampled counties of the same weather system within 150 km, weight exp(-km / 50); the rule of panel_v1/space_v1.py."""
    import pandas as pd
    g = pd.read_csv(ROOT / "data/raw/census/2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1").rename(columns=str.strip); at = {q.zfill(5): (a, b) for q, a, b in zip(g.GEOID, g.INTPTLAT, g.INTPTLONG)}; ll = np.radians(np.array([at[str(f)] for f in z["fips"]])); sysv = z["system"].astype(str); n = len(sysv); nbr, wd = np.full((n, 8), -1, np.int32), np.zeros((n, 8), np.float32)
    for s in np.unique(sysv):
        ii = np.where(sysv == s)[0]; la, lo = ll[ii, 0], ll[ii, 1]; h = np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2; D = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1))); np.fill_diagonal(D, np.inf)
        for a, i in enumerate(ii): o = [b for b in np.argsort(D[a]) if D[a, b] <= 150.0][:8]; nbr[i, :len(o)] = ii[o]; wd[i, :len(o)] = np.exp(-D[a, o] / 50.0)
    return dict(nbr=nbr, wd=wd)


def check():
    z = NO.load("v1D")[0]; a, b = space(z), np.load(ROOT / "data/interim/panel_v1/space_v1D.npz"); print("rows with other neighbours", int((a["nbr"] != b["nbr"]).any(1).sum()), "of", len(b["nbr"]), "| largest difference of a weight %.1e" % np.abs(a["wd"] - b["wd"]).max())


def train(*ks):
    import screen
    import torch
    from zhu_hawkes import CH, ORIGIN, REG, ZhuHawkes, batch
    torch.set_num_threads(2); F = screen.load("v1D"); Fs = screen.shift_origin(F, SHIFT); H, sp = 144 - SHIFT, dict(np.load(ROOT / "data/interim/panel_v1/space_v1D.npz")); cols = [list(F["damage_features"].astype(str)).index(c) for c in CH]; fips = np.asarray(F["fips"]).astype(str)
    for k, dev, held in folds():
        out = RUNS / LABEL / f"fold{k:02d}"
        if str(k) not in ks or (out / "final.pt").exists(): continue
        dev = np.array(dev); Fw = screen.design_weighted(Fs, dev, l1=True); flat = F["xu"][dev][:, :, cols].reshape(-1, len(cols)).astype(np.float64); stats = (np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6); del flat
        counties = sorted(set(fips[dev])); cmap = {c: i for i, c in enumerate(counties)}; unseen = len(counties); torch.manual_seed(SEED); model = ZhuHawkes(len(cols), len(counties), origin=ORIGIN + SHIFT); opt = torch.optim.Adam(model.parameters(), lr=3e-3); b = batch(F, dev, stats, sp, cmap, unseen, ORIGIN + SHIFT)
        y, mt = torch.from_numpy(Fs["y"][dev][:, :H].astype(np.float32)), torch.from_numpy(Fw["m_train"][dev][:, :H].astype(np.float32)); reg = REG * float((y.abs() * mt).sum() / (y ** 2 * mt).sum()); t0 = time.time()      # the penalty keeps its weight relative to the loss of an all-zero forecast
        for step in range(1, STEPS + 1):
            opt.zero_grad(set_to_none=True); loss = ((model(**b) - y).abs() * mt).sum() / mt.sum() + reg * (model.gdev[:unseen].pow(2).mean() + model.bdev[:unseen].pow(2).mean()); loss.backward(); opt.step()
            if step % 100 == 0: print(LABEL, k, step, "loss %.4e, all-zero %.4e, %.0f s" % (float(loss.detach()), float((y.abs() * mt).sum() / mt.sum()), time.time() - t0), flush=True)
        g, be, a0 = model.params(b["cidx"]); out.mkdir(parents=True, exist_ok=True); torch.save(dict(model_state=model.state_dict(), stats=stats, counties=counties), out / "final.pt"); (out / "DONE.json").write_text(json.dumps(dict(fold=k, seed=SEED, steps=STEPS, shift=SHIFT, loss="l1", alpha0=float(a0), beta_median=float(be.median()), seconds=round(time.time() - t0))) + "\n"); print(LABEL, k, "done", flush=True)


def apply():
    import screen
    import torch
    from zhu_hawkes import ORIGIN, ZhuHawkes, batch
    torch.set_num_threads(2); NO.DIR.mkdir(exist_ok=True)
    for name in ("v1D", *NO.there().values()):
        z = NO.load(name)[0]; sp, n, T = space(z), len(z["fips"]), []; held = {k: np.array(h) for k, _, h in folds()}
        for k in range(1, 6):
            c = torch.load(RUNS / LABEL / f"fold{k:02d}" / "final.pt", weights_only=False); cmap = {q: i for i, q in enumerate(c["counties"])}; ix = held[k] if name == "v1D" else np.arange(n); t = []
            for d in ORIGINS:
                m = ZhuHawkes(len(c["stats"][0]), len(cmap), origin=ORIGIN + d); m.load_state_dict(c["model_state"]); y0 = screen.shift_origin(z, d)["y0"].astype(float); v = np.full(n, np.nan)
                with torch.no_grad(): v[ix] = t90_of(m(**batch(z, ix, c["stats"], sp, cmap, len(cmap), ORIGIN + d)).numpy()[:, :48].astype(float), y0[ix])
                t.append(v)
            T.append(np.concatenate(t)); print(name, k, "applied", flush=True)
        np.save(E.CACHE / "ml_ZHb_cv.npy", np.nansum(np.stack(T), 0)) if name == "v1D" else np.save(NO.DIR / f"ZHb_{name}.npy", np.stack(T))


if __name__ == "__main__": {"train": train, "apply": apply, "check": check}[MODE[0]](*MODE[1:]) if (MODE := NO.MODE) else None
