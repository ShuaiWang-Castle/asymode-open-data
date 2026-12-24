"""Number of trained parameters of the US models, counted in the stored fits (first fold, seed 1) -> results/v1/info_ceiling/param_counts.json."""
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]; RUNS = ROOT / "runs/geo_weather_20260924"; OUT = ROOT / "experiments/geo_weather_20260924/results/v1/info_ceiling/param_counts.json"
ARMS = {"AsymODE": "v1r48_rkm_s1", "none": "v1r48_symm_s1", "no populations": "v1r48_sirm_s1", "no inputs": "v1r48_inpm_s1", "no rates": "v1r48_binfm_s1", "no load": "v1r48_hostm_s1", "AsymODE, load hour by hour": "v1r48_open_s1"}


def state(p):
    z = torch.load(p, map_location="cpu", weights_only=False)
    for k in ("model_state", "state_dict"):
        if isinstance(z, dict) and k in z: z = z[k]
    return {k: v for k, v in z.items() if torch.is_tensor(v)}


if __name__ == "__main__":
    out = {}
    for name, d in ARMS.items():
        f = sorted((RUNS / d).glob("fold*/final.pt"))
        if not f: print(name, "no stored fit under", d); continue
        s = state(f[0]); out[name] = sum(v.numel() for v in s.values() if v.is_floating_point()); print(name, out[name])
    OUT.write_text(json.dumps(out, indent=1) + "\n")
