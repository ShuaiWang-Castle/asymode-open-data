"""Re-run the trained host (v1_host_s0, arm W+Cin) on its held-out units to recover the parts of the damage rate that
outer.npz does not keep: occurrence gate, smoothed damage logit, background rate. Verified against the saved u and P.
Used by the storm-field variant V5 (notes/STORM_FIELD_SCOPE_20261209_ZH.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[2] / "src"))
import screen  # noqa: E402
from asymode import gcrk_train as G  # noqa: E402
from asymode.asym_host import AsymODE  # noqa: E402
from probe import OUT, RUNS  # noqa: E402


def main(label: str = "v1_host_s0") -> None:
    torch.set_num_threads(2)
    F = screen.load("v1D"); n = len(F["y0"])
    keys = ("gate", "logit", "background", "u", "P")
    res = {k: np.full((n, 144), np.nan, np.float32) for k in keys}
    for k in range(1, 6):
        d = RUNS / label / f"fold{k:02d}"; ck = torch.load(d / "final.pt", weights_only=False); z = np.load(d / "outer.npz")
        assert ck["arm"] == "W+Cin", ck["arm"]
        model = AsymODE(F["xu"].shape[-1], F["xr"].shape[-1], F["xo"].shape[-1]); model.attach_context_input(G.N_STATIC)
        model.load_state_dict(ck["model_state"]); model.eval()
        idx = z["idx"]; b = G.make_batch(F, idx, ck["stats"], False)
        with torch.no_grad():
            out = model(b)
        for kk in keys:
            res[kk][idx] = out[kk].numpy()
        print(f"fold {k}: max |u - saved u| {np.abs(res['u'][idx] - z['u']).max():.2e}, max |P - saved P| {np.abs(res['P'][idx] - z['P']).max():.2e}", flush=True)
    np.savez_compressed(OUT / f"host_parts_{label}.npz", **res)
    g = res["gate"]; print("gate quantiles", np.nanquantile(g, [.01, .25, .5, .75, .9, .99]).round(4))
    print("background quantiles", np.nanquantile(res["background"], [.01, .5, .99]).round(6))


if __name__ == "__main__":
    main()
