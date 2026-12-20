"""Post hoc PH39, part C (notes/SCC_20261220_ZH.md, registered before running; descriptive, changes no verdict).
C3 itself (Gaussian-copula reordering) with the correlogram refitted on the training storms that have no aggregate of >= T counties
of any kind, for T in 10 / 20 / 30 (T = 50 is PH38C). Reuses rt_ph38_c3.py unchanged except for the set of removed storms; the
same county draws and reordering streams, seeds 0-2. No readings here; rt_ph39.py reads the totals.
  python rt_ph39_c3.py hindcast|daily J4|J11 [smoke]   -> nfc_parts/PH39C_{origin}_{split}_T{T}.npz
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1] + _ARGS[:2] + (["smoke"] if "smoke" in _ARGS[2:] else [])
import rt_ph38_c3 as C8  # noqa: E402  (parses origin, split and smoke from argv)

sys.argv = sys.argv[:1]
E = C8.E
Q2 = C8.Q2
THR = (10,) if C8.SMOKE else (10, 20, 30)


def main():
    t00 = time.time(); fn = "PHX" if C8.ORIGIN == "hindcast" else "RTX"
    Zs = np.load(E.PARTS / f"{fn}_{C8.SP}.npz"); Ptr = E.P(Zs, "train", (0,))
    kinds = sorted(k for k in Ptr.k if len(Ptr.k[k]["y"])); S, C, K, ST, W, N = Q2.pool(Ptr, "CONF1", 0, kinds)
    C8.check_against_ph35 = lambda cg0: None                    # the PH35 check holds for T = 50 only
    for T in THR:
        big = np.unique(ST[N >= T]); C8.large_storms = lambda fn_, big=big: (big, Zs)
        store = {}; t0 = time.time()
        cg0 = C8.run_hindcast(store) if C8.ORIGIN == "hindcast" else C8.run_daily(store)
        fin = all(np.isfinite(x).all() for k, x in store.items() if "|q_" in k or "|DE|" in k)
        if C8.SMOKE:
            print(C8.ORIGIN, C8.SP, f"T={T} smoke ok ({time.time() - t0:.0f}s): arrays {len(store)}, finite {fin}, removed storms {len(big)}", flush=True)
            continue
        assert fin
        np.savez_compressed(E.PARTS / f"PH39C_{C8.ORIGIN}_{C8.SP}_T{T}.npz", **store)
        (E.PARTS / f"PH39C_{C8.ORIGIN}_{C8.SP}_T{T}_meta.json").write_text(json.dumps(dict(T=T, correlogram=cg0, removed_storms=int(len(big)),
                                                                                       seeds=list(C8.SEEDS))))
        print(C8.ORIGIN, C8.SP, f"T={T} done {time.time() - t0:.0f}s", flush=True)
    print(C8.ORIGIN, C8.SP, f"all done {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
