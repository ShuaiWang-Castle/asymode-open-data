"""The outage model of Zhu et al. (INFORMS J. Data Science 5(2), 2026; arXiv 2109.09711) as a baseline on panel D.

Their model, for N_it the customers out in unit i at slot t and lambda_it its expectation:
    lambda_it = gamma_i mu(v_it; phi) + sum_{t'<t} sum_{(i,j) in E} alpha_ij N_jt' beta_j exp(-beta_j (t - t')),
    alpha_ii = 1 (so beta_i reads as the unit's recovery rate), v_itm = sum_tau x_i,tau,m exp(-omega_m (t - tau)),
    mu a DNN (128-128-1) on the accumulated weather, gamma_i >= 0 the unit's vulnerability.
Adaptations needed for held-out events (stated in notes/ZHU_BASELINE_SCOPE_20261209_ZH.md):
  * fraction scale: y = customers out / customers, so gamma and the triggering act on fractions;
  * gamma and beta per county, shared by the county's events and shrunk (L2) towards a global value, which counties
    not seen in training take;
  * cross-excitation alpha_ij = alpha0 exp(-d_ij / 50 km) on the sampled neighbours of the same system within 150 km
    (panel_v1/space_v1.py); their free directed alpha_ij cannot transfer to held-out events;
  * accumulation as an exponential moving average v_t = (1 - rho_m) x_t + rho_m v_{t-1}, rho_m = exp(-omega_m), for
    numerical stability (the DNN's first layer absorbs the scale 1 / (1 - rho_m));
  * open-loop expectation rollout over hours 72..215 from the observed hours 0..71 (their evaluation was in-sample and
    3-hour one-step-ahead); training loss = the host's design-weighted masked MSE of the fraction, 900 full-batch Adam
    steps at 3e-3, seed 0 (the host's REFIT protocol).
usage: python zhu_hawkes.py --label v1_zhu_s0 --folds 1 2 3 4 5 [--seed 0] [--alpha0 learn|zero] [--shift 48]
--shift d: later forecast origin 72 + d (notes/ZHU_BASELINE_SCOPE_20261209_ZH.md section 'post-onset origin'); the prefix
is the observed hours before the new origin, targets and mask come from screen.shift_origin (the host's shifted panel),
outputs cover the 144 - d hours after the new origin and are zero-padded to 144 columns (padded hours are masked).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(ROOT / "src"))
import screen  # noqa: E402

CH = ["cape", "cloud", "gust", "precip", "pressure", "rh", "snowfall", "soil_moisture", "t2m_c", "u10", "v10", "wind_speed",
      "gust_excess_energy", "wet_wind", "snow_ice_load"]
ORIGIN = 72
REG = 1e-3          # L2 weight of the county deviations of gamma and beta


class ZhuHawkes(nn.Module):
    def __init__(self, d_in: int, n_county: int, learn_alpha: bool = True, origin: int = ORIGIN):
        super().__init__()
        self.origin = origin
        self.omega_raw = nn.Parameter(torch.full((d_in,), float(np.log(np.expm1(0.1)))))      # omega = softplus = 0.1
        self.mu = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        with torch.no_grad():
            self.mu[-1].bias.fill_(-6.0)
        self.g0 = nn.Parameter(torch.tensor(float(np.log(np.expm1(1.0)))))                  # gamma = softplus = 1
        self.gdev = nn.Parameter(torch.zeros(n_county + 1))                                    # last slot = unseen county
        self.b0 = nn.Parameter(torch.tensor(float(np.log(0.125 / 0.875))))                    # beta = 2 sigmoid = 0.25 / h
        self.bdev = nn.Parameter(torch.zeros(n_county + 1))
        self.a_raw = nn.Parameter(torch.tensor(float(np.log(np.expm1(0.05)))), requires_grad=learn_alpha)
        self.learn_alpha = learn_alpha

    def params(self, cidx):
        gamma = Fn.softplus(self.g0 + self.gdev[cidx])
        beta = 2.0 * torch.sigmoid(self.b0 + self.bdev[cidx])
        alpha0 = Fn.softplus(self.a_raw) if self.learn_alpha else torch.zeros(())
        return gamma, beta, alpha0

    def forward(self, x, y_pre, cidx, nbr, wd):
        """x [U, 216, d] standardised weather; y_pre [U, 72] observed fractions (NaN filled); nbr [U, K] row indices
        into the same batch (self where missing, with wd = 0); returns the expected fractions over hours 72..215."""
        U, T, d = x.shape
        rho = torch.exp(-Fn.softplus(self.omega_raw))
        v = torch.zeros(U, d, dtype=x.dtype)
        vs = []
        for t in range(T):
            v = (1.0 - rho) * x[:, t] + rho * v
            vs.append(v)
        mu = Fn.softplus(self.mu(torch.stack(vs[self.origin:], 1))).squeeze(-1)                 # [U, 216 - origin]
        gamma, beta, alpha0 = self.params(cidx)
        decay = torch.exp(-beta)
        S = torch.zeros(U, dtype=x.dtype)
        for t in range(self.origin):                                  # self-excitation state from the observed prefix
            S = decay * (S + beta * y_pre[:, t])
        out = []
        for k in range(T - self.origin):
            cross = (wd * S[nbr]).sum(1)
            yhat = torch.clamp(gamma * mu[:, k] + S + alpha0 * cross, 0.0, 1.0)
            out.append(yhat)
            S = decay * (S + beta * yhat)
        return torch.stack(out, 1)


def prefix(F, idx, origin=ORIGIN):
    yp = np.array(F["y_full"][idx, :origin], dtype=np.float64)
    ob = np.asarray(F["obs_full"][idx, :origin]).astype(bool)
    yp[~ob] = np.nan
    for t in range(origin):                                        # forward fill, then zero
        if t:
            miss = np.isnan(yp[:, t]); yp[miss, t] = yp[miss, t - 1]
    return np.nan_to_num(yp, nan=0.0).astype(np.float32)


def batch(F, idx, stats, sp, cmap, unseen, origin=ORIGIN):
    names = list(F["damage_features"].astype(str)); cols = [names.index(c) for c in CH]
    x = (F["xu"][idx][:, :, cols].astype(np.float64) - stats[0]) / stats[1]
    row = np.full(len(F["y"]), -1, np.int64); row[idx] = np.arange(len(idx))
    nb = sp["nbr"][idx].astype(np.int64); r = np.where(nb >= 0, row[np.maximum(nb, 0)], -1); ok = r >= 0
    fips = np.asarray(F["fips"]).astype(str)[idx]
    return dict(x=torch.from_numpy(np.nan_to_num(x).astype(np.float32)), y_pre=torch.from_numpy(prefix(F, idx, origin)),
                cidx=torch.from_numpy(np.array([cmap.get(f, unseen) for f in fips], np.int64)),
                nbr=torch.from_numpy(np.where(ok, r, np.arange(len(idx))[:, None])),
                wd=torch.from_numpy(np.where(ok, sp["wd"][idx], 0.0).astype(np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--alpha0", default="learn", choices=["learn", "zero"]); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--shift", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    F = screen.load("v1D")
    Fs = screen.shift_origin(F, a.shift) if a.shift else F                     # targets and mask at the new origin
    origin, H = ORIGIN + a.shift, 144 - a.shift
    sp = dict(np.load(ROOT / "data" / "interim" / "panel_v1" / "space_v1D.npz"))
    assert np.array_equal(sp["fips"], F["fips"])
    splits = json.loads(screen.SPLIT_FILES["v1D"].read_text())
    names = list(F["damage_features"].astype(str)); cols = [names.index(c) for c in CH]
    for k in a.folds:
        out = screen.RUNS / a.label / f"fold{k:02d}"
        if (out / "DONE.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        dev, held = np.array(splits["event"][str(k)]["dev"]), np.array(splits["event"][str(k)]["outer"])
        Fw = screen.design_weighted(Fs, dev)
        flat = F["xu"][dev][:, :, cols].reshape(-1, len(cols)).astype(np.float64)
        stats = (np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6)
        fips = np.asarray(F["fips"]).astype(str)
        counties = sorted(set(fips[dev])); cmap = {c: i for i, c in enumerate(counties)}; unseen = len(counties)
        torch.manual_seed(a.seed)
        model = ZhuHawkes(len(cols), len(counties), learn_alpha=a.alpha0 == "learn", origin=origin)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
        b = batch(F, dev, stats, sp, cmap, unseen, origin)
        y = torch.from_numpy(Fs["y"][dev][:, :H].astype(np.float32)); mt = torch.from_numpy(Fw["m_train"][dev][:, :H].astype(np.float32))
        t0 = time.time()
        for step in range(1, a.steps + 1):
            opt.zero_grad(set_to_none=True)
            P = model(**b)
            loss = ((P - y) ** 2 * mt).sum() / mt.sum().clamp_min(1.0) + REG * (model.gdev[:unseen].pow(2).mean() + model.bdev[:unseen].pow(2).mean())
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward(); opt.step()
            if step % 100 == 0:
                print(f"[{a.label} f{k}] step {step}/{a.steps} loss {float(loss):.4e} alpha0 {float(model.params(b['cidx'][:1])[2]):.4f} "
                      f"beta median {float(model.params(b['cidx'])[1].median()):.3f}", flush=True)
        model.eval()
        with torch.no_grad():
            bh = batch(F, held, stats, sp, cmap, unseen, origin)
            P = np.zeros((len(held), 144), np.float32); P[:, :H] = model(**bh).numpy()
            gamma, beta, alpha0 = model.params(bh["cidx"])
        nanu = np.full_like(P, np.nan)
        np.savez_compressed(out / "outer.npz", idx=held, P=P, u=nanu, r=nanu, raw_logit=nanu)
        torch.save(dict(model_state=model.state_dict(), stats=stats, counties=counties), out / "final.pt")
        (out / "DONE.json").write_text(json.dumps(dict(label=a.label, model="zhu_hawkes", fold=k, seed=a.seed, steps=a.steps, alpha0_mode=a.alpha0, shift=a.shift,
                                                       fit_loss=float(loss), seconds=round(time.time() - t0, 1), alpha0=float(alpha0),
                                                       omega=Fn.softplus(model.omega_raw).detach().tolist(), channels=CH,
                                                       held_unseen_share=float((bh["cidx"] == unseen).float().mean()),
                                                       held_beta_median=float(beta.median()), held_gamma_median=float(gamma.median())), indent=1) + "\n")
        print(f"[{a.label} f{k}] done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
