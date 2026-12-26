"""Equipment codes that differ by a leading zero (01 and 1, 02 and 2, 03 and 3, 09 and 9), one more place: tf2_ukpn.repair_rows, the shared preparation of the UK
repair fits, strips the zeros in its control for the kind of equipment (one constant for each of the 15 most frequent codes). The faults that enter a fit had been
chosen by the codes as they stand. Does the control matter? Development years only; the registered results stay as they are.

test       the first registered UK test (21 December): slope of repair on the backlog within 50 km, and its two permutation tests, both ways
constant   the constant k of ukpn_story.py (Figure 1), three versions, with the codes kept apart

usage: python uk_codes.py test | constant      -> results/v1/info_ceiling/uk_codes_<part>.json"""
import inspect
import json
import sys

import numpy as np
import pandas as pd

import tf2_ukpn as Q

STRIPPED, APART = 'mei = j.mei.astype(str).str.lstrip("0"); code', 'mei = j.mei.astype(str); code'; SOURCE = inspect.getsource(Q.repair_rows); assert SOURCE.count(STRIPPED) == 1


def control(apart):
    exec(compile(SOURCE.replace(STRIPPED, APART) if apart else SOURCE, "repair_rows", "exec"), Q.__dict__)


def test():
    out = {}
    for name, apart in (("as registered, zeros stripped", False), ("codes as they stand", True)):
        control(apart); j, G, L, ep, med, D, F = Q.prepare(Q.DEV); rows = Q.repair_rows(G, F, L, ep, j); r = dict(slope=Q.rec(Q.ppml(*rows))["key"])
        for q, grp in (("permuted over all sites", np.zeros(G["J"], int)), ("permuted within licence areas", G["area"])): r[q] = Q.ranks(Q.permuted(G, D, rows, F[Q.KEY], Q.NPERM, np.random.default_rng(Q.SEED), grp), -1)
        out[name] = r; print(name, "slope", np.round(r["slope"], 4), "p", {q: round(v["p"], 3) for q, v in r.items() if isinstance(v, dict) and "p" in v} or {q: round(v["p_coefficient"], 3) for q, v in r.items() if isinstance(v, dict)}, flush=True)
    return out


def constant():
    control(True)                                                                   # before dm_split takes its reference
    import ukpn_story as U
    from dm_crews import setup as jobs
    from dm_replay_weather import weather
    from dm_switch import setup
    X = setup(); Wn = weather(X, 3); S = jobs(lambda ep, L: (ep >= 0)[None] | (np.arange(len(ep)) % 6 == 0)[None]); t0 = X["j"].s.min().floor("h"); u, z = (int((pd.Timestamp(d) - t0) / pd.Timedelta(hours=1)) for d in ("2022-02-16", "2022-03-03")); away = (S["h"] < u) | (S["h"] >= z)
    old = json.loads((Q.RES / "ukpn_story.json").read_text())["versions"]; out = {}
    for name, kind, aw in (("all faults, other weeks", "all", away), ("faults the weather did not cause, other weeks", "other", away), ("all faults, with the storm", "all", None)):
        K = U.constant(S, Wn, kind, aw); o = old[name]["constant"]; out[name] = {"codes as they stand": dict(k=K["k"], interval=K["interval"]), "as stored, zeros stripped": dict(k=o["k"], interval=o["interval"])}; print(f"{name}: k {K['k']:.4f} [{K['interval'][0]:.4f}, {K['interval'][1]:.4f}], stored {o['k']:.4f} [{o['interval'][0]:.4f}, {o['interval'][1]:.4f}]", flush=True)
    return out


if __name__ == "__main__": part = sys.argv[1]; (Q.RES / f"uk_codes_{part}.json").write_text(json.dumps({"test": test, "constant": constant}[part](), indent=1) + "\n")
