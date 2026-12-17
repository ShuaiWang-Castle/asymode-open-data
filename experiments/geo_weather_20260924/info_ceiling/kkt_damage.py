"""KKT (post hoc, descriptive; plan in notes/S1_CHANNEL_RECOVERY_SCOPE_20261215_ZH.md before computing): is the zero
damage-side weight of the real-data two-channel fits a boundary solution with a positive multiplier, or a flat loss?
Existing fits only (XB training families, +48 h origin, real burden, design weights), full-batch training loss in float64.
    python kkt_damage.py   -> results/v1/info_ceiling/kkt_damage.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from probe import EXP, RES, ROOT

FITS = (("v1xb_rkbm_s0", "l1"), ("v1xb_rkbm_s1", "l1"), ("v1xb_rkbm_s2", "l1"), ("v1xb_rkbf_s0", "mse"))
EPS = (0.01, 0.05)


def main() -> None:
    import torch
    sys.path.insert(0, str(EXP / "paper_v1")); sys.path.insert(0, str(EXP))
    import screen
    from asymode import gcrk_train as G
    torch.set_num_threads(2)
    F0 = screen.load("v1D"); Fs = screen.shift_origin(F0, 48); Fb = screen.attach_burden(Fs, "v1D", 48, "real")
    sp = json.loads((EXP / "splits_v1D_xb.json").read_text()); dev = np.array(sp["xb"]["1"]["dev"])
    out = {"design": "post hoc KKT (notes/S1_CHANNEL_RECOVERY_SCOPE_20261215_ZH.md); does not change any verdict", "fits": {}}
    for label, loss in FITS:
        G.LOSS = loss
        ck = torch.load(ROOT / "runs" / "geo_weather_20260924" / label / "fold01" / "final.pt", weights_only=False)
        assert ck["arm"] == "W+Cin+RKb", ck["arm"]
        Ff = screen.design_weighted(Fb, dev, l1=loss == "l1")
        e = G.Engine(Ff, dev, None, 0, "W+Cin+RKb")
        st = e.stats

        def same(a, b):
            if isinstance(a, dict):
                return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
            if isinstance(a, (tuple, list)):
                return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
            try:
                return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))
            except (TypeError, ValueError):
                return a == b
        same_stats = same(st, ck["stats"])
        e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        if not same_stats:                               # use the fit's own standardisation
            e.fit = G.make_batch(Ff, e.fit_idx, ck["stats"])
        done = json.loads((ROOT / "runs" / "geo_weather_20260924" / label / "fold01" / "DONE.json").read_text())
        e.model.rest.open = True; e.model.eval(); e.model.double()
        lossf = G.trajectory_l1 if loss == "l1" else G.trajectory_loss
        B = len(e.fit["y"]); CH = 800
        mfull = e.fit.get("m_train", e.fit["m"])
        M = float(mfull.double().sum())                  # both losses divide the masked sum by the total mask weight

        def chunk(i):
            return {k: (v[i:i + CH].double() if v.is_floating_point() else v[i:i + CH]) if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B
                    else (v[i:i + CH] if isinstance(v, np.ndarray) else v) for k, v in e.fit.items()}

        def part(b):                                     # masked numerator of the chunk, divided by the full-batch mask weight
            mt = b.get("m_train", b["m"])
            return lossf(e.model(b)["P"], b["y"], mt) * float(mt.sum()) / M

        rk = e.model.rest
        th_u0, th_b0 = rk.theta_u.detach().clone(), rk.theta_b.detach().clone()

        def L(du=None):
            with torch.no_grad():
                rk.theta_u.copy_(th_u0 + (0 if du is None else du))
                v = sum(float(part(chunk(i))) for i in range(0, B, CH))
                rk.theta_u.copy_(th_u0)
            return v

        rk.theta_u.grad = None; rk.theta_b.grad = None
        with torch.enable_grad():
            for i in range(0, B, CH):
                part(chunk(i)).backward()
        g_u, g_b = rk.theta_u.grad.detach().numpy().tolist(), rk.theta_b.grad.detach().numpy().tolist()
        L0 = L(); rings = {}
        for k in range(len(th_u0)):
            ek = torch.zeros_like(th_u0); ek[k] = 1.0; r = {"g": g_u[k]}
            for eps in EPS:
                Lp, Lm = L(eps * ek), L(-eps * ek)
                h = (Lp - 2 * L0 + Lm) / eps ** 2
                r[f"eps{eps:g}"] = {"L_plus_minus_L0": Lp - L0, "L_minus_minus_L0": Lm - L0, "h": h,
                                   "theta_star": (-g_u[k] / h) if h > 0 else None}
            rings[f"ring{k}"] = r
        out["fits"][label] = {"loss": loss, "L0": L0, "fit_loss_logged": done.get("fit_loss"), "theta_u_fitted": th_u0.numpy().tolist(), "theta_b_fitted": th_b0.numpy().tolist(),
                              "grad_theta_u": g_u, "grad_theta_b": g_b, "stats_reproduced": bool(same_stats), "rings": rings}
        print(f"{label} ({loss}): L0 {L0:.6g} (logged fit loss {done.get('fit_loss')}), theta_u {th_u0.numpy().round(4).tolist()}, theta_b {th_b0.numpy().round(4).tolist()}, "
              f"stats reproduced {same_stats}", flush=True)
        print(f"   grad theta_u {np.round(g_u, 8).tolist()} | grad theta_b {np.round(g_b, 8).tolist()}", flush=True)
        for k, r in rings.items():
            print(f"   {k}: " + " | ".join(f"eps {eps:g}: dL+ {r[f'eps{eps:g}']['L_plus_minus_L0']:+.3e} dL- {r[f'eps{eps:g}']['L_minus_minus_L0']:+.3e} "
                                          f"theta* {r[f'eps{eps:g}']['theta_star']}" for eps in EPS), flush=True)
    fl = out["fits"]
    pos = all(fl[f]["grad_theta_u"][k] > 0 and fl[f]["rings"][f"ring{k}"]["eps0.01"]["L_minus_minus_L0"] < 0 for f in fl for k in range(3))
    scale = max(abs(x) for f in fl for x in fl[f]["grad_theta_b"]) or 1.0
    flat = all(abs(x) < 0.01 * scale for f in fl for x in fl[f]["grad_theta_u"])
    neg = [(f, k) for f in fl for k in range(3) if fl[f]["grad_theta_u"][k] < 0]
    out["reading"] = ("boundary solution with a positive multiplier: the data push the damage-side weight below zero" if pos else
                      "flat: the loss carries no information about damage-side coupling" if flat else
                      f"mixed; negative gradients at {neg}" if neg else "mixed")
    (RES / "kkt_damage.json").write_text(json.dumps(out, indent=1) + "\n")
    print("reading:", out["reading"], flush=True)


if __name__ == "__main__":
    main()
