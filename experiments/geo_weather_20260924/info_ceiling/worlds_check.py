"""Collects the results of a second program of the simulated repair worlds. A language model wrote that program from the text of the paper alone (the
passages on the model and on the worlds, their results blanked out) and from the public UK records, without seeing the scripts of this folder. Its 20
worlds are its own draws. The program is in checks/second_program/ of the paper's supplement; this script only reads what it stored.

usage: python worlds_check.py <folder of its output>     -> results/v1/info_ceiling/blind_worlds.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/v1/info_ceiling/blind_worlds.json"


def ci(v):
    return [float(np.mean(v)), *np.quantile(np.random.default_rng(1).choice(v, (4000, len(v))).mean(1), [.025, .975]).tolist()]


def main(folder):
    folder = Path(folder); W = [json.loads(f.read_text()) for f in sorted((folder / "worlds").glob("main_*.json"))]; T = 100 * np.array([w["true"] for w in W]); P = {nm: 100 * np.array([w[k] for w in W]) for k, nm in (("asym", "AsymODE"), ("wait", "waiting law"), ("speed", "speed-up rule"))}
    assert [w["seed"] for w in W] == list(range(1, 21)) and T.shape == (20, 3); one = {nm: np.abs(p - T).mean(1) for nm, p in P.items()}
    R = dict(worlds=len(W), recorded_faults=len(np.load(folder / "bank.npy")), true_saving=T.mean(0).tolist(), error={k: ci(v) for k, v in one.items()}, signed={k: ci((p - T).mean(1)) for k, p in P.items()}, **{"AsymODE minus waiting law": ci(one["AsymODE"] - one["waiting law"]), "mean of the other worlds": ci(np.array([np.abs(np.delete(T, i, 0).mean(0) - T[i]).mean() for i in range(len(T))]))})
    A = [json.loads(f.read_text()) for f in sorted((folder / "alt").glob("m_multiplies_own_crews_only_*.json"))]; t, p = (100 * np.array([a[k] for a in A]) for k in ("true", "wait")); assert len(A) == 20
    R["the multiplier for the own crews only"] = {"true saving at twice the crews": float(t[:, 2].mean()), "waiting law error": float(np.abs(p - t).mean()), "waiting law signed": float((p - t).mean())}
    R["per_world"] = [{k: w[k] for k in ("seed", "crew", "night", "help", "tie", "order", "true", "asym", "wait", "speed")} for w in W]
    OUT.write_text(json.dumps(R, indent=1) + "\n"); print(json.dumps({k: v for k, v in R.items() if k != "per_world"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
