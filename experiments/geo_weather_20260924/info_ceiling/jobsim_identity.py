"""Theorem check on single-fault repair (exploratory, truth only, no model): the value of crews read from storms of different size.

Theory: W(a, m) = m W(a / m, 1). So the share of customer-hours that crews x m save can be read from the same storm with damage / m, and 1% more crews
saves (damage elasticity - 1)%. The simulator breaks the assumptions in known ways: whole crews and whole faults, nights, crews tied to one county,
outside help that grows with the damage, customers who can lose power only once.

usage: python jobsim_identity.py <storms> <outside help> <local part>
"""
from __future__ import annotations

import json
import sys

import numpy as np

import jobsim as J
from probe import RES


def main(n, aid, local):
    F = dict(np.load(J.BANK)); rng = np.random.default_rng(20261222); N, pool = J.region(rng); C = J.crews(N, pool); rows = []
    for k in range(n):
        S = J.storm(N, pool, F, np.random.default_rng([5, k])); kw = dict(aid=aid, local=local, since=0); b = J.repair(S, N, pool, C, **kw); r = [b["hours"], b["hit"].sum()]
        for m in (1.25, 1.5, 2.0):                                                      # crews x m for the whole storm, against the same storm with a share 1 - 1/m of the faults removed
            r += [J.repair(S, N, pool, C, m=m, **kw)["hours"], m * J.repair(S, N, pool, C, harden=np.full(len(N), 1 - 1 / m), **kw)["hours"]]
        rows.append(r)
    Z = np.array(rows); size = Z[:, 1] / N.sum(); big = np.argsort(size)[-n // 5:]; out = {}
    for tag, q in (("all storms", np.arange(n)), ("largest fifth", big)):
        w = Z[q].sum(0); rs = np.random.default_rng(1); v = {}
        for i, m in enumerate((1.25, 1.5, 2.0)):
            f = lambda i_, i=i: (lambda s: (1 - s[2 + 2 * i] / s[0], 1 - s[3 + 2 * i] / s[0]))(Z[q[i_]].sum(0)); a = f(np.arange(len(q))); bs = np.array([f(rs.integers(0, len(q), len(q))) for _ in range(1000)]); d = np.quantile(bs[:, 1] - bs[:, 0], [.025, .975]); v[f"crews x {m}"] = dict(true=float(a[0]), read_from_storm_size=float(a[1]), difference=[float(a[1] - a[0]), *d.tolist()])
        out[tag] = v; print(f"outside help {aid}, local {local}, {tag}: " + " | ".join(f"{k}: true {x['true']:.1%}, read from storm size {x['read_from_storm_size']:.1%} (difference {100 * x['difference'][0]:+.1f} [{100 * x['difference'][1]:+.1f}, {100 * x['difference'][2]:+.1f}] points)" for k, x in v.items()), flush=True)
    f = RES / f"jobsim_identity_aid{aid}_local{local}.json"; f.write_text(json.dumps(dict(storms=n, outside_help=aid, local=local, results=out), indent=1) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
