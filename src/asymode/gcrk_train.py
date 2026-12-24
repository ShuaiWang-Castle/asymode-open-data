"""Training protocol for W and GCRK: pooled INNER early stopping, REFIT from scratch.

  * Adam, two groups: damage (and kernel) at 3e-3, recovery at 3e-4.
  * INNER: three county-grouped inner folds are trained in lockstep; every 10 steps
    each is evaluated on its held-out inner counties and the pooled trajectory loss
    decides. The search runs at least 400 steps, stops 200 steps after the best
    evaluation, and never beyond 1600 steps. Step 0 is evaluated too.
  * REFIT: a fresh model with the same initialisation seed is trained on all
    development units for exactly the selected number of steps t*, then OUTER is
    exported in evaluation mode.
  * GCRK only: the kernel's calibration buffers are refreshed from the current
    fitting-set hidden sequences every 10 steps and before every evaluation, the
    response contribution opens linearly over 200 steps, and a training-only
    drop-path removes it with probability 0.2 (asymode.gcrk).
  * Training loss = selection loss = masked MSE of the outage fraction over the
    rollout hours 72..215 (observed cells only).
Standardisation statistics are computed on each model's own fitting units.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .asym_host import AsymODE, masked_se, trajectory_l1, trajectory_loss
from .geo_mech import MECH, LocalMechanisms

POLICY = dict(min_steps=400, patience_steps=200, max_steps=1600, eval_every=10)
LR_HOST, LR_RECOVERY = 3e-3, 3e-4
LOSS = "mse"           # training loss: "mse" (default) or "l1" (MED, screen.py --loss l1)
N_WEATHER = 14          # leading columns of x^U and x^R that are raw weather (not clipped)
N_STATIC = 6            # x^R columns after the weather block: county background (not clipped)
CLIP = 5.0
DOSE_WARMUP = 100          # the dose kernel's parameters start updating after this many host steps (no Adam state before)
DOSE_ARMS = {"W+Cin+DK": dict(vuln=False, damage_side=True), "W+Cin+DKV": dict(vuln=True, damage_side=True),
             "W+Cin+DKVr": dict(vuln=True, damage_side=False)}     # dose-fragility kernel (DOSE_FRAGILITY_KERNEL_DESIGN)
REST_ARMS = {"W+Cin+RK": dict(local=True, spatial=True), "W+Cin+RKl": dict(local=True, spatial=False),
             "W+Cin+RKs": dict(local=False, spatial=True),        # restoration kernel (RESTORATION_KERNEL_DESIGN), same warm-up
             "W+Cin+RKu": dict(local=True, spatial=True, side="damage"),   # control: the burden as an added damage hazard
             "W+Cin+RKb": dict(local=True, spatial=True, side="both"),     # S1: both channels open (restoration theta_b, damage theta_u)
             "W+Cin+QL": dict(local=True, spatial=True, side="queue"),     # QL: the load is the storm's accumulated damage, own and around (F["queue"])
             "W+Cin+QO": dict(local=True, spatial=True, side="open"),      # QO: the load is the outage still open, own and around, hour by hour (F["queue"])
             "W+Cin+QOb": dict(local=True, spatial=True, side="open both"),      # control of QO: both networks read the same inputs, the load also adds to the damage
             "W+Cin+RK+GS": dict(local=True, spatial=True),      # GRAN: restoration kernel + granular out-stock (F["onset"])
             "W+Cin+RK+WS": dict(local=True, spatial=True),      # WS: restoration kernel + region-shaped Weibull hazard (F["wz"], F["m0"])
             "W+Cin+RK+RF": dict(local=True, spatial=True),      # RF: restoration kernel + gamma-frailty slowing of the residual stock (F["fz"], F["m0"])
             "W+Cin+RK+DR": dict(local=True, spatial=True),      # DR: the residual's slowing fixed at its origin value (F["fz"], F["m0"], F["fr"])
             "W+Cin+RK+FLD": dict(local=True, spatial=True),     # RRF: restoration kernel + latent restoration field from the neighbours' progress (F["fD"] ...)
             "W+Cin+RK+NS": dict(local=True, spatial=True),      # NSCK: ring weights of the restoration kernel modulated by county context (F["kz"])
             "W+Cin+RK+CK": dict(local=True, spatial=True)}      # CK: age-structured restoration, deep Coxian kernel (F["pre_inc"], optional F["cz"])
CR_MICROBATCH = 512  # I20: accumulate the same full-fit objective before one Adam update.


def _slice_rows(batch: dict, start: int, stop: int) -> dict:
    """County-independent batches only; spatial neighbour indices need another path."""
    if "space" in batch:
        raise ValueError("row slicing cannot preserve a spatial neighbour table")
    return {key: value[start:stop] for key, value in batch.items()}


class Rule:
    def __init__(self, min_steps=400, patience_steps=200, max_steps=1600, eval_every=10):
        self.policy = dict(min_steps=min_steps, patience_steps=patience_steps, max_steps=max_steps,
                           eval_every=eval_every)
        self.best, self.best_step, self.step = float("inf"), 0, -eval_every

    def observe(self, step: int, value: float) -> bool:
        assert step == self.step + self.policy["eval_every"] and np.isfinite(value)
        self.step = step
        if value < self.best:
            self.best, self.best_step = float(value), int(step)
        p = self.policy
        return step >= p["max_steps"] or (step >= p["min_steps"] and step - self.best_step >= p["patience_steps"])


def _moments(a: np.ndarray):
    flat = a.reshape(-1, a.shape[-1]).astype(np.float64)
    return np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6


PERMUTATION_SEED = 20260920
# local geo-weather mechanism arms (geo_weather_20260924): base + LocalMechanisms(**kwargs) into the first damage
# layer. The node inputs (nw, na, nr) come from F; their variants (county mean, placebo) are built by the runner.
HAZARD_ARMS = ("W+Cin+H", "W+Cin+H2", "W+Cin+Hs")   # EIH features F["phi"] [U,144,J]; H2 slots; Hs signed
HAZARD_SLOTS = 4
LR_HAZARD = 0.1 * 3e-3           # slow clock for beta (REVIEW_formal 2.7), fixed from the first run
MECH_ARMS = {"W+Cin+M": dict(), "W+Cin+M0": dict(), "W+Cin+MP": dict(), "W+Cin+Mw": dict(),
             "W+Cin+M-dz": dict(use_dz=False), "W+Cin+M-can": dict(use_canopy=False)}


def regime_onehot(F: dict, k: int) -> np.ndarray:
    """One-hot geographic regime of every unit (PREREG Amendment 8): k-means (seeded, 20 restarts) on the
    standardised descriptors of all panel counties, missing values at the column median. Static covariates
    only; no outage enters."""
    from sklearn.cluster import KMeans
    fips = np.asarray(F["fips"]).astype(str)
    counties, first = np.unique(fips, return_index=True)
    g = np.asarray(F["geo"], dtype=np.float64)[first]
    g = np.where(np.isnan(g), np.nanmedian(g, 0), g)
    z = (g - g.mean(0)) / (g.std(0) + 1e-9)
    lab = KMeans(n_clusters=k, n_init=20, random_state=PERMUTATION_SEED).fit_predict(z)
    of = dict(zip(counties, lab))
    return np.eye(k, dtype=np.float32)[[of[c] for c in fips]]


def geo_variant(F: dict, arm: str) -> dict:
    """Geography controls (PREREG Amendment 6): the features with the geographic input replaced.

    GCRK-S  every unit gets the same vector (zeros; standardisation maps it to the neutral code), so
            one set of kernel parameters serves all counties.
    GCRK-P  counties exchange descriptor vectors by one fixed seeded permutation; a county keeps its
            donor's vector in all its events.
    Any other arm returns F unchanged.
    """
    if arm not in ("GCRK-S", "GCRK-P", "GCRK-K8"):
        return F
    F = dict(F)
    geo = np.array(F["geo"], dtype=np.float32, copy=True)
    if arm == "GCRK-S":
        geo[:] = 0.0
    elif arm == "GCRK-K8":
        geo = regime_onehot(F, 8)
    else:
        fips = np.asarray(F["fips"]).astype(str)
        counties = np.unique(fips)
        first = {c: int(np.where(fips == c)[0][0]) for c in counties}
        donor = dict(zip(counties, np.random.default_rng(PERMUTATION_SEED).permutation(counties)))
        geo = np.stack([F["geo"][first[donor[c]]] for c in fips]).astype(np.float32)
    F["geo"] = geo
    return F


def fit_stats(F: dict, idx: np.ndarray) -> dict:
    """Standardisation statistics from the fitting units only."""
    st = {}
    for k in ("xu", "xr", "xo"):
        st[k] = _moments(F[k][idx])
    st["geo"] = _moments(F["geo"][idx])
    if "ctx_extra" in F:             # extra static county context (e.g. canopy), standardised on the fitting units
        st["ctx_extra"] = _moments(F["ctx_extra"][idx])
    if "vuln" in F:                  # county vulnerability vector, standardised on the fitting units
        st["vuln"] = _moments(F["vuln"][idx])
    if "phi" in F:                   # per-feature scale: the fitting units' 99th percentile of the active hours
        ph = F["phi"][idx].astype(np.float32).reshape(-1, F["phi"].shape[-1])
        q = np.array([np.percentile(c[c > 0], 99) if (c > 0).any() else 1.0 for c in ph.T])
        st["phi_scale"] = (1.0 / np.maximum(q, 1e-6)).astype(np.float32)
    return st


def _std(a, mom, noclip: int):
    z = (a - mom[0]) / mom[1]
    z = np.nan_to_num(z, nan=0.0)
    if noclip < z.shape[-1]:
        z[..., noclip:] = np.clip(z[..., noclip:], -CLIP, CLIP)
    return z.astype(np.float32)


def make_batch(F: dict, idx: np.ndarray, st: dict, nodes: bool = False) -> dict:
    idx = np.asarray(idx)
    b = dict(xu=_std(F["xu"][idx], st["xu"], N_WEATHER),
             xr=_std(F["xr"][idx], st["xr"], N_WEATHER + N_STATIC),
             xo=_std(F["xo"][idx], st["xo"], 0),
             geo=_std(F["geo"][idx], st["geo"], 0))
    b["ctx"] = b["xr"][:, 0, N_WEATHER:N_WEATHER + N_STATIC]        # county context, constant in the window
    if "ctx_extra" in st:
        b["ctx"] = np.concatenate([b["ctx"], _std(F["ctx_extra"][idx], st["ctx_extra"], 0)], -1)
    b = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}
    b["y0"] = torch.from_numpy(np.ascontiguousarray(F["y0"][idx].astype(np.float32)))
    b["y"] = torch.from_numpy(np.ascontiguousarray(F["y"][idx].astype(np.float32)))
    b["m"] = torch.from_numpy(np.ascontiguousarray(F["m"][idx].astype(np.float32)))
    if "m_train" in F:               # training weights (artefact-flagged hours dropped); evaluation keeps b["m"]
        b["m_train"] = torch.from_numpy(np.ascontiguousarray(F["m_train"][idx].astype(np.float32)))
    if "phi_scale" in st:
        b["phi"] = torch.from_numpy(np.ascontiguousarray(F["phi"][idx].astype(np.float32) * st["phi_scale"]))
    if nodes:                                      # physical units, no standardisation (geo_mech reads them as is)
        for k in ("nw", "na", "nr"):
            b[k] = torch.from_numpy(np.ascontiguousarray(F[k][idx].astype(np.float32)))
    if "vuln" in st:
        b["vuln"] = torch.from_numpy(_std(F["vuln"][idx], st["vuln"], 0))
    if "hist" in F:                  # pre-frame outage history of the county, standardised upstream (screen.py --hist)
        b["hist"] = torch.from_numpy(np.ascontiguousarray(F["hist"][idx].astype(np.float32)))
    if "onset" in F:                 # GRAN: arrival / restoration-step features at the origin, fixed transforms upstream
        b["onset"] = torch.from_numpy(np.ascontiguousarray(F["onset"][idx].astype(np.float32)))
    if "wz" in F:                    # WS: shape features (regional burden at the origin, log1p(100 b)) and the 72-h maximum
        b["wz"] = torch.from_numpy(np.ascontiguousarray(F["wz"][idx].astype(np.float32)))
        b["m0"] = torch.from_numpy(np.ascontiguousarray(F["m0"][idx].astype(np.float32)))
    if "fz" in F:                    # RF: frailty features (regional burden at the origin, log1p(100 b)) and the 72-h maximum
        b["fz"] = torch.from_numpy(np.ascontiguousarray(F["fz"][idx].astype(np.float32)))
        b["m0"] = torch.from_numpy(np.ascontiguousarray(F["m0"][idx].astype(np.float32)))
    if "fr" in F:                    # DR: depletion ratio y0 / m0 at the origin (permuted in DR's null)
        b["fr"] = torch.from_numpy(np.ascontiguousarray(F["fr"][idx].astype(np.float32)))
    if "pre_inc" in F:               # CK: pre-origin net arrivals per hour (oldest first), and the kernel context (optional)
        b["pre_inc"] = torch.from_numpy(np.ascontiguousarray(F["pre_inc"][idx].astype(np.float32)))
    if "cz" in F:
        b["cz"] = torch.from_numpy(np.ascontiguousarray(F["cz"][idx].astype(np.float32)))
    if "kz" in F:                    # NSCK: public county context of the receiving county (standardised), for the ring weights
        b["kz"] = torch.from_numpy(np.ascontiguousarray(F["kz"][idx].astype(np.float32)))
    if "fD" in F:                    # RRF: distances among the county and its neighbours, observed field, reliability, mask, county context
        for k in ("fD", "fy", "fw", "fm", "fzu", "fzn"):
            b[k] = torch.from_numpy(np.ascontiguousarray(F[k][idx].astype(np.float32)))
    if "burden" in F:                # regional outage fractions before the origin, physical units (no standardisation)
        b["burden"] = torch.from_numpy(np.ascontiguousarray(F["burden"][idx].astype(np.float32)))
    if "queue" in F:                 # QL: largest outage so far (own, rings) and the edges among the batch's county-events
        q = F["queue"]; row = np.full(len(F["y0"]), -1, np.int64); row[idx] = np.arange(len(idx))
        ds, sr = row[q["dst"]], row[q["src"]]; ok = (ds >= 0) & (sr >= 0)
        ds, sr, rg, ew = ds[ok], sr[ok], q["ring"][ok].astype(np.int64), q["w"][ok].astype(np.float64)
        tot = np.bincount(ds * 3 + rg, ew, minlength=3 * len(idx))       # weights of a ring sum to one over the edges present
        b["queue"] = dict(m0=torch.from_numpy(q["m0"][idx].astype(np.float32)), base=torch.from_numpy(q["base"][idx].astype(np.float32)),
                          dst=torch.from_numpy(ds), src=torch.from_numpy(sr), ring=torch.from_numpy(rg),
                          w=torch.from_numpy((ew / tot[ds * 3 + rg]).astype(np.float32)))
    if "space" in F:                 # neighbour table of the spatio-temporal GCRK, remapped to the batch's rows
        sp = F["space"]
        row = np.full(len(F["y"]), -1, np.int64); row[idx] = np.arange(len(idx))
        nb = sp["nbr"][idx].astype(np.int64)
        r = np.where(nb >= 0, row[np.maximum(nb, 0)], -1)
        ok = r >= 0
        b["space"] = dict(nbr=torch.from_numpy(np.where(ok, r, np.arange(len(idx))[:, None])),
                          wd=torch.from_numpy(np.where(ok, sp["wd"][idx], 0.0).astype(np.float32)),
                          up=torch.from_numpy(np.where(ok[:, None, :], sp["up"][idx].astype(np.float32), 0.0).astype(np.float32)))
    b["idx"] = idx
    return b


class Engine:
    """One model on one fitting set (optionally with a validation set)."""

    def __init__(self, F: dict, fit_idx, val_idx, seed: int, arm: str, private_seed: int = 1729):
        assert arm in ("W", "GCRK", "GCRK-S", "GCRK-P", "GCRK-K8", "GCRK-slow", "GCRK-open", "GCRK+Cin-open",
                       "W+C", "W+G", "W+Cin", "W+Cin+VH", "GCRK+Cin", "GCRK+Cin-georms", "CRK+Cin", "STGCRK+Cin",
                       *MECH_ARMS, *HAZARD_ARMS, *DOSE_ARMS, *REST_ARMS)
        assert (arm in REST_ARMS and REST_ARMS[arm]["spatial"] and arm not in ("W+Cin+QL", "W+Cin+QO", "W+Cin+QOb")) == ("burden" in F), "the regional burden goes with the spatial restoration arms only"
        assert (arm in ("W+Cin+QL", "W+Cin+QO", "W+Cin+QOb")) == ("queue" in F), "the shared-load arms need F['queue'] and only it may have it"
        assert (arm in DOSE_ARMS and DOSE_ARMS[arm]["vuln"]) == ("vuln" in F), "vulnerability goes with the DKV arms only"
        assert (arm in HAZARD_ARMS) == ("phi" in F), "hazard arms need F['phi'] and only they may have it"
        assert (arm == "STGCRK+Cin") == ("space" in F), "the spatio-temporal arm needs F['space'] and only it may have it"
        assert (arm == "W+Cin+VH") == ("hist" in F), "the history vulnerability arm needs F['hist'] and only it may have it"
        assert arm.endswith("+GS") == ("onset" in F), "the granular-stock arm needs F['onset'] and only it may have it"
        assert arm.endswith("+WS") == ("wz" in F), "the Weibull-shape arm needs F['wz'] / F['m0'] and only it may have them"
        assert (arm.endswith("+RF") or arm.endswith("+DR")) == ("fz" in F), "the residual-frailty arms need F['fz'] / F['m0'] and only they may have them"
        assert arm.endswith("+DR") == ("fr" in F), "the depletion-rate arm needs F['fr'] and only it may have it"
        assert arm.endswith("+FLD") == ("fD" in F), "the restoration-field arm needs F['fD'] ... and only it may have them"
        assert arm.endswith("+NS") == ("kz" in F), "the non-stationary congestion kernel arm needs F['kz'] and only it may have it"
        assert arm.endswith("+CK") == ("pre_inc" in F), "the cohort-kernel arm needs F['pre_inc'] and only it may have it"
        assert ("cz" not in F) or arm.endswith("+CK"), "F['cz'] is the cohort kernel's context"
        self.arm, self.seed, self.step = arm, int(seed), 0
        self.microbatch_size = CR_MICROBATCH if arm == "CRK+Cin" else None
        self.training_trace = []
        self.nodes = arm in MECH_ARMS
        self.fit_idx = np.sort(np.asarray(fit_idx))
        self.val_idx = None if val_idx is None else np.sort(np.asarray(val_idx))
        self.stats = fit_stats(F, self.fit_idx)
        self.fit = make_batch(F, self.fit_idx, self.stats, self.nodes)
        self.val = None if self.val_idx is None else make_batch(F, self.val_idx, self.stats, self.nodes)
        torch.manual_seed(self.seed)
        k_extra = int(F.get("xu_extra", 0))          # appended damage inputs get zero weights (paired init)
        k_extra_r = int(F.get("xr_extra", 0))        # appended recovery inputs likewise
        self.model = AsymODE(F["xu"].shape[-1] - k_extra, F["xr"].shape[-1] - k_extra_r, F["xo"].shape[-1], hidden_r=int(F.get("hidden_r", 16)))
        if k_extra:
            self.model.expand_damage_inputs(k_extra)
        if k_extra_r:
            self.model.expand_recovery_inputs(k_extra_r)
        if arm in ("W+Cin", "W+Cin+VH", "GCRK+Cin", "GCRK+Cin-open", "GCRK+Cin-georms", "CRK+Cin", "STGCRK+Cin") or arm in MECH_ARMS or arm in HAZARD_ARMS or arm in DOSE_ARMS or arm in REST_ARMS:
            self.model.attach_context_input(N_STATIC + (F["ctx_extra"].shape[-1] if "ctx_extra" in F else 0))
        if arm == "W+Cin+VH":           # county vulnerability on the damage logit from pre-frame outage history (zero at start)
            self.model.attach_level(F["hist"].shape[-1], "hist")
        if arm in DOSE_ARMS:
            self.model.attach_dose(F["vuln"].shape[-1] if DOSE_ARMS[arm]["vuln"] else 0, DOSE_ARMS[arm]["damage_side"])
        if arm in REST_ARMS:
            self.model.attach_restoration(F["burden"].shape[-1] if "burden" in F else 3 if "queue" in F else 0, **REST_ARMS[arm])
        if arm.endswith("+GS"):
            self.model.attach_granular(F["onset"].shape[-1])
        if arm.endswith("+WS"):
            self.model.attach_weibull(F["wz"].shape[-1])
        if arm.endswith("+RF") or arm.endswith("+DR"):
            self.model.attach_frailty(F["fz"].shape[-1], progressive=arm.endswith("+RF"))
        if arm.endswith("+FLD"):
            self.model.attach_field(F["fzu"].shape[-1])
        if arm.endswith("+NS"):
            self.model.rest.attach_context(F["kz"].shape[-1])
        if arm.endswith("+CK"):
            self.model.attach_cohort(F["cz"].shape[-1] if "cz" in F else 0)
        if arm in HAZARD_ARMS:
            self.model.attach_hazard(F["phi"].shape[-1])
            self.model.haz_signed = arm == "W+Cin+Hs"
        if arm == "W+Cin+H2":
            names = [str(n) for n in F["phi_names"]]
            trig = [i for i, n in enumerate(names) if n.endswith("@0")]
            load = [i for i, n in enumerate(names) if "*one@" in n and not n.endswith("@0")]
            self.model.attach_hazard_slots(trig, load, HAZARD_SLOTS)
        if arm in MECH_ARMS:
            self.model.attach_mechanisms(LocalMechanisms(**MECH_ARMS[arm]), len(MECH))
            self.model.set_mechanism_scale(self.fit)
        if arm in ("GCRK", "GCRK-S", "GCRK-P", "GCRK-K8", "GCRK-slow", "GCRK+Cin", "GCRK-open", "GCRK+Cin-open",
                   "STGCRK+Cin", "GCRK+Cin-georms"):
            self.model.attach_gcrk(torch.tanh(self.fit["geo"] / 3.0).mean(0), private_seed)
            if arm == "GCRK+Cin-georms":
                self.model.kernel.attach_geo_rms(self.fit["geo"])
            if arm.endswith("-open"):     # PI 2026-09-26: no bound on the kernel's opening (beta = alpha)
                self.model.kernel.bounded_opening = False
            if arm == "STGCRK+Cin":       # PI 2026-09-27: neighbouring counties' response states coupled in the kernel
                self.model.kernel.attach_space()
        elif arm == "CRK+Cin":
            from .controlled_relaxation import ControlledRelaxationLayer
            self.model.damage[2] = ControlledRelaxationLayer(
                self.model.damage[2], self.fit["geo"],
                county_ids=np.asarray(F["fips"])[self.fit_idx], private_seed=private_seed,
                checkpoint_steps=0, use_adjoint=True, geo_checkpoint=True,
            )
        elif arm == "W+C":
            self.model.attach_level(N_STATIC, "ctx")
        elif arm == "W+G":
            self.model.attach_level(F["geo"].shape[-1], "geo")
        if F.get("sir"):                 # control: SIR-type damage (screen.py --asym-off)
            assert arm in ("W+Cin", "W+Cin+RK", "W+Cin+QO"), "the SIR control goes with the plain host or the restoration kernel"
            self.model.attach_sir()
        host, rec = self.model.parameter_groups()
        groups = [dict(params=host, lr=LR_HOST), dict(params=rec, lr=LR_RECOVERY)]
        if arm in HAZARD_ARMS:
            hp = self.model.hazard_params(); ids = {id(p) for p in hp}
            groups = [dict(params=[p for p in host if id(p) not in ids], lr=LR_HOST), dict(params=hp, lr=LR_HAZARD),
                      dict(params=rec, lr=LR_RECOVERY)]
        if arm == "GCRK-slow":        # PREREG Amendment 9: the conditioning maps take one tenth of the host's step
            k = self.model.kernel
            maps = [k.U, k.Vl, k.Va, k.Vg]
            ids = {id(p) for p in maps}
            groups = [dict(params=[p for p in host if id(p) not in ids], lr=LR_HOST), dict(params=maps, lr=0.1 * LR_HOST),
                      dict(params=rec, lr=LR_RECOVERY)]
        self.opt = torch.optim.Adam(groups, lr=LR_HOST)
        self.last_loss = float("nan")
        self.refresh()

    def trim(self, hours: int):
        """Drop the rollout hours after the first `hours` from the fitting batch; they carry no weight after a later origin."""
        assert self.val is None and float(self.fit["m"][:, hours:].abs().sum()) == 0.0
        for k in ("xu", "xr", "xo"): self.fit[k] = self.fit[k][:, :72 + hours].clone()
        for k in ("y", "m", "m_train"):
            if k in self.fit: self.fit[k] = self.fit[k][:, :hours].clone()

    @torch.no_grad()
    def refresh(self):
        if self.model.dose is not None:
            self.model.dose.calibrate_(self.model.hidden(self.fit["xu"], self.fit["ctx"]))
        k = self.model.kernel
        if k is None:
            return None
        k.training_step.fill_(self.step)
        if self.microbatch_size is not None:
            def hidden_chunks():
                for start in range(0, len(self.fit_idx), self.microbatch_size):
                    batch = _slice_rows(self.fit, start, start + self.microbatch_size)
                    yield self.model.hidden(batch["xu"], batch["ctx"])
            return k.calibrate_chunks_(hidden_chunks(), self.step)
        return k.calibrate_(self.model.hidden(self.fit["xu"], self.fit["ctx"]), self.step)

    def train_step(self) -> float:
        k = self.model.kernel
        if k is not None:
            if self.step % 10 == 0 and int(k.calibration_step) != self.step:
                self.refresh()
            k.training_step.fill_(self.step)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        if self.model.rest is not None:
            self.model.rest.open = self.step >= DOSE_WARMUP
        if self.microbatch_size is None:
            out = self.model(self.fit)
            lossf = trajectory_l1 if LOSS == "l1" else trajectory_loss
            loss = lossf(out["P"], self.fit["y"], self.fit.get("m_train", self.fit["m"]))
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
        else:
            assert LOSS == "mse", "the microbatch path (CRK) has the MSE loss only"
            # The kernel uses one drop-path coin per optimization step, including
            # all county chunks and any checkpoint recomputation. No sampling.
            denominator = self.fit.get("m_train", self.fit["m"]).sum().clamp_min(1.0)
            loss = denominator.new_zeros(())
            for start in range(0, len(self.fit_idx), self.microbatch_size):
                batch = _slice_rows(self.fit, start, start + self.microbatch_size)
                out = self.model(batch)
                se, _ = masked_se(out["P"], batch["y"], batch.get("m_train", batch["m"]))
                part = se.sum() / denominator
                if not torch.isfinite(part):
                    raise RuntimeError("nonfinite training loss")
                part.backward()
                loss += part.detach()
        for n, p in self.model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise RuntimeError(f"nonfinite gradient {n}")
        if self.model.dose is not None and self.step < DOSE_WARMUP:
            for p in self.model.dose.parameters():
                p.grad = None
        self.opt.step()
        if k is not None:
            k.project_()
        if self.model.dose is not None:
            self.model.dose.project_()
        if self.model.rest is not None:
            self.model.rest.project_()
        if self.model.gran is not None:
            self.model.gran.project_()
        if self.model.rfrail is not None:
            self.model.rfrail.project_()
        if self.model.field is not None:
            self.model.field.project_()
        if self.model.cohort is not None:
            self.model.cohort.project_()
        if self.model.haz_beta is not None and not self.model.haz_signed:
            with torch.no_grad():
                for p in self.model.hazard_params():
                    p.clamp_(min=0.0)
        self.step += 1
        if k is not None:
            k.training_step.fill_(self.step)
        self.last_loss = float(loss.detach())
        if self.arm == "CRK+Cin" and (self.step <= 3 or self.step % 10 == 0):
            self.training_trace.append(dict(
                step=self.step, loss=self.last_loss, alpha=float(k.alpha.detach()),
                scale=float(k.scale), drop_mask=float(k.last_mask),
            ))
        return self.last_loss

    @torch.no_grad()
    def evaluate(self):
        """Per-unit (squared-error sum, observed cells) on the validation units."""
        assert self.val is not None, "a REFIT model has no validation set"
        self.refresh()
        self.model.eval()
        if self.microbatch_size is None:
            out = self.model(self.val)
            s, n = masked_se(out["P"], self.val["y"], self.val["m"])
        else:
            sums, counts = [], []
            for start in range(0, len(self.val_idx), self.microbatch_size):
                batch = _slice_rows(self.val, start, start + self.microbatch_size)
                out = self.model(batch)
                ss, nn = masked_se(out["P"], batch["y"], batch["m"])
                sums.append(ss); counts.append(nn)
            s, n = torch.cat(sums), torch.cat(counts)
        return s.double().numpy(), n.double().numpy()

    def snapshot(self) -> dict:
        k = self.model.kernel
        return dict(model_state=copy.deepcopy(self.model.state_dict()), step=self.step, arm=self.arm, seed=self.seed,
                    fit_idx=self.fit_idx, stats=self.stats,
                    kernel_rng=None if k is None else k._drop.get_state().clone())


def select_steps(F: dict, inner: list[tuple], seed: int, arm: str, log=None) -> dict:
    """Pooled INNER early stopping over three lockstep inner folds."""
    engines = [Engine(F, fit, val, seed, arm) for fit, val in inner]
    rule, trace = Rule(**POLICY), []
    while True:
        t = engines[0].step
        res = [e.evaluate() for e in engines]
        pooled = float(sum(s.sum() for s, _ in res) / sum(n.sum() for _, n in res))
        stop = rule.observe(t, pooled)
        row = dict(step=t, pooled_inner_mse=pooled, best_step=rule.best_step)
        for j, (e, (s, n)) in enumerate(zip(engines, res), 1):
            row[f"inner{j}_mse"] = float(s.sum() / n.sum())
            row[f"inner{j}_fit_loss"] = e.last_loss
            k = e.model.kernel
            if k is not None:
                row[f"inner{j}_beta"] = float(torch.tanh(k.alpha).detach())
                row[f"inner{j}_scale"] = float(k.scale)
                if hasattr(k, "threshold"):
                    row[f"inner{j}_theta"] = float(k.threshold)
        trace.append(row)
        if log is not None and t % 100 == 0:
            log(f"INNER {arm} seed={seed} step={t} pooled={pooled:.6e} best={rule.best_step}")
        if stop:
            break
        for e in engines:
            for _ in range(POLICY["eval_every"]):
                e.train_step()
    return dict(best_step=rule.best_step, best_inner_mse=rule.best, stop_step=rule.step, trace=trace)


def refit(F: dict, dev_idx, steps: int, seed: int, arm: str, log=None, engine: Engine | None = None) -> Engine:
    e = Engine(F, dev_idx, None, seed, arm) if engine is None else engine
    for t in range(1, steps + 1):
        e.train_step()
        if t % 10 == 0:
            e.refresh()
        if log is not None and t % (20 if arm == "CRK+Cin" else 200) == 0:
            suffix = f" loss={e.last_loss:.6g} alpha={float(e.model.kernel.alpha.detach()):.5g}" if arm == "CRK+Cin" else ""
            log(f"REFIT {arm} seed={seed} step={t}/{steps}{suffix}")
    e.refresh()
    e.model.eval()
    return e


@torch.no_grad()
def export(e: Engine, F: dict, idx, batch: dict | None = None) -> dict:
    """Open-loop OUTER rollouts from the observed p_71 (kernel open, and closed for GCRK)."""
    if e.microbatch_size is not None and len(idx) > e.microbatch_size:
        pieces = [export(e, F, idx[start:start + e.microbatch_size])
                  for start in range(0, len(idx), e.microbatch_size)]
        return {key: np.concatenate([piece[key] for piece in pieces], axis=0) for key in pieces[0]}
    b = make_batch(F, idx, e.stats, e.nodes) if batch is None else batch
    e.model.eval()
    out = e.model(b, diagnostics=False)
    res = dict(idx=np.asarray(idx), P=out["P"].numpy(), u=out["u"].numpy(), r=out["r"].numpy(),
               raw_logit=out["raw_logit"].numpy())
    if "phi" in out:                     # GRAN: fine-grained share of the stock at the origin
        res["phi"] = out["phi"].numpy()
    if "kshape" in out:                  # WS: Weibull shape of the restoration hazard
        res["kshape"] = out["kshape"].numpy()
    if "theta_frail" in out:             # RF: frailty variance of the residual stock
        res["theta_frail"] = out["theta_frail"].numpy()
    if "field_mean" in out:              # RRF: posterior mean of the restoration field at the origin
        res["field_mean"] = out["field_mean"].numpy()
    if e.model.kernel is not None:
        off = e.model(b, exit_open=False)
        res.update(P_closed=off["P"].numpy(), raw_logit_closed=off["raw_logit"].numpy())
    return res
