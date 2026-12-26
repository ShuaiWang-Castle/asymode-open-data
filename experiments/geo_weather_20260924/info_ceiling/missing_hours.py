"""Hours without a count in the US test (descriptive; asked by an audit of the code on 2026-12-26, after every reading of these storms).

The recorded 90% restoration time is the first OBSERVED hour with at most a tenth of the customers of the start still out; an hour without a count is never that hour,
so a gap can only make the recorded time later. How many scored cases have a gap before their recorded time, and what is left of the difference between equation (1) and
the model without the three asymmetries
  without     when those cases are left out
  filled      when gaps are filled by a straight line between the counts on both sides (the last count is held to the end)?
"all" must give back the stored table (equation_table.json). Development storms and the storms with a high load only: the mild storms are not computed again under any
other definition (notes/NEW_STORMS_SCOPE_20261224_ZH.md), so for them only the number of cases is given.

usage: python missing_hours.py     -> results/v1/info_ceiling/missing_hours.json"""
from __future__ import annotations

import json

import numpy as np

import new_outside as NO  # first: it puts src/ on the path
import equation_table as Q
import evidence as E
import loaded_storms as LS
import new_storms as N
import screen
from post_onset import etr, ratio_ci
from probe import B, BOOT_SEED, RES


def filled(y, m, y0):
    z, h = np.array(y[:, :48]), np.arange(1, 49)
    for i in np.flatnonzero((m[:, :48] <= 0).any(1)): o = m[i, :48] > 0; z[i] = np.interp(h, np.r_[0, h[o]], np.r_[y0[i], y[i, :48][o]])
    return z


def one(s):
    name = Q.SETS[s]; z, R, c0 = NO.load(name); reg, fam = z["regime"].astype(str), z["family"].astype(str); keys = sorted(set(zip(reg, fam))); gid = {k: j for j, k in enumerate(keys)}; G4 = np.tile([gid[k] for k in zip(reg, fam)], 4); T, F, gap, ok, Y0 = [], [], [], [], []
    for d in E.ORIGINS:
        Fs = screen.shift_origin(z, d); y, m, y0 = (Fs[k].astype(float) for k in ("y", "m", "y0")); t = etr(np.where(m > 0, y, np.inf), y0, .1, 48); miss = m[:, :48] <= 0; Y0.append(y0); T.append(t); F.append(etr(filled(y, m, y0), y0, .1, 48)); gap.append((miss & (np.arange(1, 49)[None] < t[:, None])).any(1)); ok.append((y0 >= .01) & (m[:, :48].sum(1) > 0))
    T, F, gap, ok, W = map(np.concatenate, (T, F, gap, ok, [z["w"].astype(float)] * 4))
    if s == "loaded": ok, W = LS.rows_of(name)[3], np.ones(len(T))
    out = dict(cases=int(ok.sum()), with_a_gap_before_the_recorded_time=int((gap & ok).sum()), hours_later_than_filled=dict(mean=float(np.average((T - F)[ok], weights=W[ok])), cases_that_move=int((ok & (T != F)).sum())))
    if s == "mild": return out
    if s == "dev":
        from forecast_table import F as path
        ctx = E.setup(); P = {"AsymODE": np.load(Q.f_(s, "AsymODE")), "none": np.concatenate([E.t90_of(np.load(path(Q.SHARED["none"])).astype(float)[j], o["y0"]) for j, o in enumerate(ctx["org"])])[None]}; ci = lambda a, b, k: [float(x) for x in E.ci(a, b, k, ctx)]  # noqa: E731
    else:
        P = {k: np.load(Q.f_(s, k)) for k in ("AsymODE", "none")}; rng, C, here = np.random.default_rng(BOOT_SEED), np.zeros((B, len(keys))), sorted(set(G4[ok]))
        for r in N.REG:
            js = np.array([j for j in here if keys[j][0] == r], int)
            if len(js): C[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
        ci = lambda a, b, k: [float(x) for x in ratio_ci(a, b, k, W, keys, g=G4, counts=C)]  # noqa: E731
    e = lambda t: {k: np.abs(p - t).mean(0) for k, p in P.items()}; use = ok & np.all([np.isfinite(v) for v in e(T).values()], 0)  # noqa: E731
    for nm, t, keep in (("all", T, use), ("without", T, use & ~gap), ("filled", F, use)): a = e(t); out[nm] = dict(cases=int(keep.sum()), error={k: float(np.average(v[keep], weights=W[keep])) for k, v in a.items()}, lower_by=ci(a["AsymODE"], a["none"], keep))
    ref = json.loads((RES / "equation_table.json").read_text())[s]; assert ref["rows"] >= out["all"]["cases"]; print(s, "stored gain", ref["models"]["none"]["all"]["lower_by"], "here", out["all"]["lower_by"]); return out


if __name__ == "__main__":
    D = {s: one(s) for s in Q.SETS}; print(json.dumps(D, indent=1)); (RES / "missing_hours.json").write_text(json.dumps(D, indent=1) + "\n")
