"""What each of the three asymmetries buys (notes/THREE_ASYMMETRIES_SCOPE_20261223_ZH.md).

  python three_asym.py read [name ...]   AsymODE (seed 1) against the controls with one or all asymmetries switched off;
                                         only controls whose five folds are finished -> results/v1/info_ceiling/three_asym.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

import evidence as E
from post_onset import ratio_ci
from probe import RES, ROOT, RUNS, folds

CONTROLS = {"all": ("v1r48_symm_s1", "W+Cin"), "population": ("v1r48_sirm_s1", "W+Cin+RK"), "inputs": ("v1r48_inpm_s1", "W+Cin+RKb")}
FULL = ("v1r48_rkm_s1", "W+Cin+RK")


def rollout(F0, label, arm, kind, d, n):
    """Held-out path at origin +d of a model trained at +48 h."""
    import screen
    import torch
    from asymode import gcrk_train as G
    torch.set_num_threads(2); Fe = screen.shift_origin(F0, d); Fb = screen.attach_burden(Fe, "v1D", d, "real")
    Fe = Fb if "RK" in arm else Fe
    if kind != "full": Fe = screen.asym_off(Fe, kind, Fb["burden"] if kind == "all" else None)
    P = np.full((n, 144), np.nan)
    for k, dev, held in folds():
        ck = torch.load(RUNS / label / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fe, dev[:64], None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        if e.model.rest is not None: e.model.rest.open = True
        P[held] = G.export(e, Fe, held)["P"].astype(float)
    return P


def flows(P, y0, m, hours=48):
    """sums of the hourly rises and falls over the next hours, on hours observed twice in a row"""
    Q = np.concatenate([y0[:, None], np.nan_to_num(P[:, :hours])], 1); d = np.diff(Q, axis=1); ok = np.concatenate([m[:, :1] > 0, (m[:, 1:hours] > 0) & (m[:, :hours - 1] > 0)], 1); return (np.maximum(d, 0) * ok).sum(1), (np.maximum(-d, 0) * ok).sum(1)


def read(*names) -> None:
    import screen
    ctx = E.setup(); n, F0, W4, G4, keys, counts = ctx["n"], ctx["F0"], ctx["W4"], ctx["G4"], ctx["keys"], ctx["counts"]
    use = {k: v for k, v in CONTROLS.items() if (not names or k in names) and all((RUNS / v[0] / f"fold{f:02d}" / "DONE.json").exists() for f in range(1, 6))}; arms = {"full": FULL, **use}
    T, FL, obs = {}, {}, []
    for k, (lab, arm) in arms.items():
        t90, up, dn = [], [], []
        for j, o in enumerate(ctx["org"]):
            P = rollout(F0, lab, arm, k, o["d"], n); Fs = screen.shift_origin(F0, o["d"]); m = Fs["m"].astype(float); t90.append(E.t90_of(P, o["y0"])); a, b = flows(P, o["y0"], m); up.append(a); dn.append(b)
            if k == "full": obs.append((*flows(np.where(m > 0, Fs["y"], 0).astype(float), o["y0"], m), o["To"], o["sel"], (m[:, :48].sum(1) > 0)))
        T[k], FL[k] = np.concatenate(t90), (np.concatenate(up), np.concatenate(dn)); print(k, "rolled out", flush=True)
    U, D, To, sel, av = (np.concatenate([o[i] for o in obs]) for i in range(5)); ok = sel & np.all([~np.isnan(v) for v in T.values()], 0); res = dict(rows=int(ok.sum()), seed=1, mae_hours={}, flows={}, versus={})
    for k in arms:
        res["mae_hours"][k] = float(np.average(np.abs(T[k] - To)[ok], weights=W4[ok])); res["flows"][k] = {q: float(np.average(np.abs(FL[k][i] - (U, D)[i])[av], weights=W4[av])) for i, q in enumerate(("rise", "fall"))}
        if k == "full": continue
        res["versus"][k] = {"t90": ratio_ci(np.abs(T["full"] - To), np.abs(T[k] - To), ok, W4, keys, G4, counts), **{q: ratio_ci(np.abs(FL["full"][i] - (U, D)[i]), np.abs(FL[k][i] - (U, D)[i]), av, W4, keys, G4, counts) for i, q in enumerate(("rise", "fall"))}}
        res["versus"][k]["sir_seed"] = [json.loads((RUNS / arms[k][0] / f"fold{f:02d}" / "DONE.json").read_text()).get("sir_seed") for f in range(1, 6)]
        print(f"{k:11s} T90 error {res['mae_hours'][k]:.2f} h against {res['mae_hours']['full']:.2f}: lower by", *["%s %.1f%% [%.1f, %.1f]" % (q, *(100 * x for x in res["versus"][k][q])) for q in ("t90", "rise", "fall")], flush=True)
    f = RES / "three_asym.json"; f.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"read": read}[sys.argv[1]](*sys.argv[2:])
