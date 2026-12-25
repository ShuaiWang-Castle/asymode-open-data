"""Does a repair network that reads the weather blame the weather for the queue? (descriptive; notes/ASYM_WORLDS_SCOPE_20261225_ZH.md, "补充")

In the repair worlds the weather does not touch the speed of a repair. The version "inputs" of asym_worlds.py reads the noisy log damage rate in its repair
network. From its stored constants: the hands-on repair rate (mean over the hours of the day) in the 1% of hours with the highest damage rate, as a multiple
of the rate in calm hours (10% quantile). 1 = the weather is not blamed.

usage: python asym_blame.py <first world> <last world> [name of the result file]"""
from __future__ import annotations

import json
import sys

import numpy as np

import new_storms  # noqa: F401  (puts the project's folders on the path)
from asym_worlds import H0, OUT
from probe import RES


def main(first, last, name=None):
    first, last = int(first), int(last); h = 2 * np.pi * (np.arange(H0, H0 + 24) % 24) / 24; clock = np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)], -1); R = {}
    for a in range(first, last + 1, 5):
        K = np.load(OUT / f"asym_fit_inputs_{a}.npz")
        for i, s in enumerate(range(a, a + 5)):
            Z = np.load(OUT / f"line_{s}.npz"); q = np.quantile(Z["X"][:, :, H0:], [.1, .99]); z = clock @ K["W1"][i, 1:] + K["b1"][i]
            r = [float((1 / (1 + np.exp(-((np.tanh(z + (x + 8) / 3 * K["V"][i]) * K["W2"][i]).sum(-1) + K["b2"][i])))).mean()) for x in q]; R[str(s)] = r[1] / r[0]
    v = np.array(list(R.values())); print("hands-on repair rate in the stormiest 1% of hours, times the rate in calm hours:", {k: round(x, 2) for k, x in R.items()}); print("mean {:.2f}, range {:.2f} to {:.2f}, below one in {} of {} worlds".format(v.mean(), v.min(), v.max(), int((v < 1).sum()), len(v)))
    if name: (RES / f"{name}.json").write_text(json.dumps(dict(worlds=[first, last], ratio=R, mean=float(v.mean()), below_one=int((v < 1).sum())), indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
