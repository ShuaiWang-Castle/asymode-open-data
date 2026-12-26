"""Post hoc description of the registered promise test (promise_worlds.py, worlds 81-100; notes/PROMISE_WORLDS_SCOPE_20261226_ZH.md). No verdict changes.

  as registered     the reading of promise_worlds.py again
  factor on 1%      the factor, too, is fitted only on counties with at least 1% of their customers out (the script takes 0.5% there)
  beyond            share of the promises, in %, that lie beyond the 108 hours and are therefore taken as kept

Hours are whole numbers, so a promise can equal the true hour up to rounding; both readings here count such a promise as kept.

usage: python promise_checks.py   -> results/v1/info_ceiling/promise_checks.json"""
import json

import numpy as np

from probe import RES
from promise_dev import MIN, bound, hours
from promise_worlds import ALL, FIT, WAYS
from line_worlds import PAST
from whatif import H0, OUT, T

WORLDS, DRAWS = range(81, 101), 4000


def world(seed, floor):
    Z, H = np.load(OUT / f"promise_{seed}.npz"), np.load(OUT / f"promise_fit_{seed}.npz"); Y = Z["Y"][..., H0:H0 + T + 1]; hrs = hours(Y[FIT:PAST]); ok = Y[FIT:PAST, :, 0] >= floor; storm = np.broadcast_to(np.arange(PAST - FIT)[:, None], ok.shape)[ok]
    factor = np.exp(bound(np.log(hrs[ok] / H["cal"][ok]), None, storm, np.ones(1), .8)[0]) * (1 + 1e-6); true = np.stack([hours(Y[PAST:])] + [hours(Z["Z"][:, i]) for i in range(3)]); use = Y[PAST:, :, 0] >= MIN; n = use.sum(1); kept, beyond = {}, {}
    for way in WAYS:
        u = [(H[way][i] if way in ("model", "smaller") else H["model"][0]) * factor / (m if way == "divided" else 1) for i, m in enumerate(ALL)]; good = [((true[i] <= np.maximum(v, 1)) | (v >= T + 1)) & use for i, v in enumerate(u)]
        kept[way] = [100 * np.mean((g.sum(1) / np.maximum(n, 1))[n > 0]) for g in good]; beyond[way] = [100 * np.mean(v[use] >= T + 1) for v in u]
    return kept, beyond


def main():
    idx = np.random.default_rng(0).integers(0, len(WORLDS), (DRAWS, len(WORLDS))); out = {}
    for name, floor in (("as registered", MIN / 2), ("factor on 1%", MIN)):
        W = [world(s, floor) for s in WORLDS]; out[name] = {}
        for way in WAYS:
            K = np.array([w[0][way] for w in W]); d = K[:, 1:].mean(1) - K[:, 0]; lo, hi = np.quantile(d[idx].mean(1), [.05, .95]); out[name][way] = dict(kept=K.mean(0).round(3).tolist(), change90=[float(d.mean()), float(lo), float(hi)], beyond=np.mean([w[1][way] for w in W], 0).round(3).tolist())
        print(name, {k: (np.round(v["kept"], 1).tolist(), np.round(v["change90"], 2).tolist(), np.round(v["beyond"], 1).tolist()) for k, v in out[name].items()})
    (RES / "promise_checks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
