"""G1 neural survival arms DH / DHb (notes/ML_FAMILY_BASELINES_SCOPE_20261215_ZH.md): discrete-time hazard MLP over the
48 hourly intervals, right-censored beyond 48 h, pooled over the four origins, inputs and settings by nested CV over storm
families exactly as the LightGBM / AFT baselines (baselines.py). Separate from ml_family.py because LightGBM must load
before torch in one process.

    python ml_family_dh.py <cv|xb> [smoke]
"""
from __future__ import annotations

import lightgbm  # noqa: F401  (must load before torch)
import json
import sys

import numpy as np
from baselines import SETS, design, features, inner_splits, standardise
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from evidence import CACHE, pooled_obs, setup
from probe import folds

DHS = ("DH", "DHb")
DH_HIDDEN, DH_WD, DH_STEPS, DH_LR, SEED = (16, 64), (1e-4, 1e-2), 300, 1e-2, 0
torch.set_num_threads(1)


def split_of(where):
    if where == "xb":
        from extrapolation import xb_split
        return xb_split()
    raise ValueError(where)


def dh_fit(X, T, w, hidden, wd, steps=DH_STEPS):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 48))
    Xt = torch.as_tensor(X, dtype=torch.float32); Tt = torch.as_tensor(T.astype(np.int64))
    wt = torch.as_tensor(w / w.mean(), dtype=torch.float32)
    ev = Tt <= 48; idx = (Tt.clamp(max=48) - 1)
    opt = torch.optim.Adam(net.parameters(), lr=DH_LR, weight_decay=wd)
    for _ in range(steps):
        lg = net(Xt); cum = torch.cumsum(Fn.logsigmoid(-lg), 1)
        prev = torch.where(idx > 0, cum.gather(1, (idx - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(cum[:, 0]))
        ll = torch.where(ev, Fn.logsigmoid(lg).gather(1, idx[:, None])[:, 0] + prev, cum[:, -1])
        loss = -(wt * ll).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def dh_predict(net, X):
    with torch.no_grad():
        S = torch.exp(torch.cumsum(Fn.logsigmoid(-net(torch.as_tensor(X, dtype=torch.float32))), 1)).numpy()
    T = (np.argmax(S <= 0.5, 1) + 1).astype(float); T[S[:, -1] > 0.5] = 49.0
    return T


def dh(where: str, smoke: str = "") -> None:
    smoke = smoke == "smoke"
    ctx = setup(); n = ctx["n"]; To, SEL = pooled_obs(ctx); W4 = ctx["W4"]; fam_u = ctx["fam"]
    blk = features(ctx); U4 = np.tile(np.arange(n), 4)
    splits = [("xb",) + tuple(split_of("xb"))] if where == "xb" else [(str(k), dev, held) for k, dev, held in folds()]
    out = {m: np.full(4 * n, np.nan) for m in DHS}; chosen = {m: {} for m in DHS}
    for k, dev, held in splits[:1] if smoke else splits:
        tr_u, te = np.isin(U4, dev) & SEL, np.isin(U4, held) & SEL
        g_u = np.full(n, -1); g_u[dev] = inner_splits(dev, fam_u, 0 if k == "xb" else int(k)); g4 = g_u[U4]
        for m, c in (("DH", "none"), ("DHb", "burden")):
            sc = {}
            for si, gs in enumerate(SETS[c]):
                X = design(blk, gs)
                for hd in DH_HIDDEN[:1] if smoke else DH_HIDDEN:
                    for wd in DH_WD[:1] if smoke else DH_WD:
                        e0 = e1 = 0.0
                        for gi in range(4):
                            a, b = tr_u & (g4 != gi), tr_u & (g4 == gi)
                            Xa, Xb = standardise(X[a], X[b])
                            net = dh_fit(Xa, To[a], W4[a], hd, wd, steps=5 if smoke else DH_STEPS)
                            e0 += float(np.sum(W4[b] * np.abs(dh_predict(net, Xb) - To[b]))); e1 += float(W4[b].sum())
                        sc[(si, hd, wd)] = e0 / e1
            si, hd, wd = min(sc, key=sc.get); X = design(blk, SETS[c][si])
            Xa, Xb = standardise(X[tr_u], X[te]); net = dh_fit(Xa, To[tr_u], W4[tr_u], hd, wd, steps=5 if smoke else DH_STEPS)
            out[m][te] = dh_predict(net, Xb)
            chosen[m][k] = {"inputs": "+".join(SETS[c][si]), "hidden": hd, "weight_decay": wd}
            print(f"  DH {where} split {k} {m}: chosen {chosen[m][k]}", flush=True)   # inner error not printed
    if not smoke:
        CACHE.mkdir(exist_ok=True)
        for m, v in out.items():
            np.save(CACHE / f"ml_{m}_{where}.npy", v)
        (CACHE / f"ml_dh_{where}.json").write_text(json.dumps({"chosen": chosen}) + "\n")
    print(f"DH {where} done", flush=True)


if __name__ == "__main__":
    dh(*sys.argv[1:])
