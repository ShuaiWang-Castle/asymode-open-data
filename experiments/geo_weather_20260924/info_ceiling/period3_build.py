"""J11 stage 0 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md, J11): the sample-I build chain on EAGLE-I 2014-2017 (third period).
Same code and rules as sample I, written to a separate evidence cache (AO_EVIDENCE_CACHE; the sample-I cache is never written):
  R2R episodes (regional_restoration_r2.main, rows)   -> regional_restoration_rows.parquet
  R2K context at the peak and +12 h (regional_context.build_rows) -> regional_context_rows.parquet
  R2G arrival shape (regional_granularity.onset_features)        -> regional_onset_rows.parquet
  R2M curves (regional_geometry.build)                            -> regional_geometry_rows.parquet
  hourly series around the peak (restoration_series.main)        -> restoration_series.npz
Counts and consistency checks only; no outcome is read.
  python period3_build.py check                          (AO_EVIDENCE_CACHE unset) rebuild 2019 arrival shape and curves with
                                                         the current code and compare with the sample-I cache; writes nothing
  AO_EVIDENCE_CACHE=<dir> python period3_build.py build  the chain for 2014-2017 into <dir>
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
YEARS = [2014, 2015, 2016, 2017]
S6 = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac"]


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=0, atol=1e-9))


def check():
    assert not os.environ.get("AO_EVIDENCE_CACHE"), "check runs against the sample-I cache"
    import regional_context as rcx
    import regional_geometry as rgeo
    import regional_granularity as rg
    from restoration_curves import GEOM, ONSET
    ctx = pd.read_parquet(rcx.CACHE); on = pd.read_parquet(ONSET); ge = pd.read_parquet(GEOM)
    D = rg.onset_features(ctx, [2019])
    m = ctx.year.to_numpy() == 2019
    ok_on = all(same(D.loc[m, c], on.loc[m, c]) for c in S6)
    G = rgeo.build([2019], smoke=True)
    cols = [c for c in ge.columns if c in G.columns and pd.api.types.is_numeric_dtype(ge[c])]
    gi = ge.index[ge.year == 2019]
    ok_ge = all(same(G.loc[gi, c], ge.loc[gi, c]) for c in cols)
    print(f"check 2019: arrival shape identical {ok_on} ({int(m.sum())} rows) | curve table identical {ok_ge} ({len(cols)} columns)", flush=True)
    assert ok_on and ok_ge


def build():
    cache = os.environ.get("AO_EVIDENCE_CACHE"); assert cache, "set AO_EVIDENCE_CACHE"
    os.makedirs(cache, exist_ok=True)
    import regional_restoration_r2 as r2
    assert str(r2.ROWS.parent) == cache
    r2.main(YEARS, save_rows=True)
    import regional_context as rcx
    rcx.build_rows(YEARS)
    import regional_granularity as rg
    from restoration_curves import ONSET
    ctx = pd.read_parquet(rcx.CACHE)
    rg.onset_features(ctx, YEARS)[rg.S].to_parquet(ONSET)
    import regional_geometry as rgeo
    rgeo.build(YEARS)
    import restoration_series as rs
    rs.main()
    from restoration_curves import GEOM
    ge = pd.read_parquet(GEOM)
    print(f"period III: episodes {len(ge)} | storms {ge.storm.nunique()} | counties {ge.county.nunique()} | by year "
          f"{ge.year.value_counts().sort_index().to_dict()}", flush=True)


if __name__ == "__main__":
    {"check": check, "build": build}[_ARGS[0]]()
