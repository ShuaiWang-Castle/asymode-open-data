"""A correction after the reading of the UK year (25 December 2026). In tf3_blind.rows a fault whose end was recorded exactly on the hour was finished in the hour that follows, in
which the count of open faults no longer holds it: the load at these ends was one too low, and the slope of repair on the load came out too steep. The registered readings of
tf3_blind.py (Q1, Q2; S1 does not use this function) in both versions, for the development years, the year read on 23 December and all four.

usage: python uk_edge.py     -> results/v1/info_ceiling/uk_edge.json"""
from __future__ import annotations

import json
from functools import partial

import numpy as np

import tf3_blind as Q
from probe import RES
from tf2_ukpn import DEV, LOCK, load

if __name__ == "__main__":
    fixed, O = Q.rows, {}; old = json.loads((RES / "tf3_blind.json").read_text())
    for tag, years in (("development years", tuple(DEV)), ("the year read on 23 December", tuple(LOCK)), ("four years", (*DEV, *LOCK))):
        j, _ = load(years); hit = j.mei.astype(str).isin(json.loads(Q.SPEC.read_text())["storm_hit"]).to_numpy(); O[tag] = dict(faults=int(len(j)), storm_hit=int(hit.sum()), ends_on_the_hour=float(((j.e.dt.minute == 0) & (j.e.dt.second == 0)).to_numpy()[hit].mean()))
        for name, fn in (("registered", partial(fixed, registered=True)), ("corrected", fixed)): Q.rows = fn; r = Q.analyse(years, f"{tag}, {name}"); O[tag][name] = dict(Q1=r["Q1"], Q2=r["Q2"])  # noqa: E702
    a = O["the year read on 23 December"]["registered"]; assert np.allclose(a["Q1"]["coef"], old["Q1"]["coef"]) and np.allclose(a["Q2"]["speed"], old["Q2"]["speed"]); (RES / "uk_edge.json").write_text(json.dumps(O, indent=1) + "\n")
