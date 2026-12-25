"""Which data check removed each of the picked cases of the storms under a high load? Descriptive; reads the stored checks only, no outage count.

  python dropped_cases.py   -> results/v1/info_ceiling/dropped_cases.json

The checks are those of the designed panel (DATASET_DESIGN.md, section 6): share of the state's customers covered by the collection, outages that an
operator caused on purpose (official reports, two days around them) or changed county borders, a record in the 30 days before the window, 90% of the
72 hours before the window's origin observed, and the origin itself. Counted by the first check that fails."""
import json

import numpy as np
import pandas as pd

from new_storms import EXP, OUT

if __name__ == "__main__":
    D = OUT / "loaded"; L = pd.read_parquet(D / "forecasts.parquet"); C = pd.concat([pd.read_parquet(f) for f in sorted((D / "counties").glob("*.parquet"))]); K = ["G1", "G2", "G2_in_data", "excluded", "G3", "G4", "G5", "gated"]
    M = L.merge(C[["system", "fips"] + K], on=["system", "fips"], how="left"); assert M.gated.notna().all(); b = M[~M.gated.astype(bool)]; no = lambda k: ~b[k].astype(bool)  # noqa: E731
    why = np.select([no("G2") | no("G2_in_data"), b.excluded.astype(bool), no("G3"), no("G4") | no("G5"), no("G1")], ["state covered below 80%", "cut on purpose, or changed county borders", "no record in the 30 days before", "hours before the window not observed", "under 500 customers"], "?")
    res = dict(cases=len(M), kept=int(M.gated.astype(bool).sum()), dropped=len(b), storms_picked=int(L.system.nunique()), storms_kept=int(M[M.gated.astype(bool)].system.nunique()), by_first_check=pd.Series(why).value_counts().to_dict())
    (EXP / "results/v1/info_ceiling/dropped_cases.json").write_text(json.dumps(res, indent=1) + "\n"); print(res)
