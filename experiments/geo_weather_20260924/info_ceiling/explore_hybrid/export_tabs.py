"""Origin times of the joint rows in hours since 2014-01-01 (the county's peak hour, + 12 h at the +12 h origin), for the calendar-clock
screens and tests. Default cache: sample I (2018-2025) -> <runs>/nfc_parts/tabs_s1_o{0,12}.npy; with AO_EVIDENCE_CACHE=<p3>: period III
(2014-2017) -> <p3>/tabs_p3_o{0,12}.npy. Rows are aligned with joint_field.rows / j11_rows_o*.npz (checked on storm ids and targets)."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
from cohort_kernel import data
from joint_period3 import P3
from restoration_curves import CACHE_DIR


def hours(D, origin):
    t0 = pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")
    return t0.dt.total_seconds().to_numpy() / 3600.0 + D.tpk.to_numpy(float) + float(origin)


if __name__ == "__main__":
    p3 = bool(os.environ.get("AO_EVIDENCE_CACHE"))
    if p3:
        assert CACHE_DIR == P3, "period III runs in its own cache"
    else:
        import joint_nfc as jn
        from joint_field import rows
    for o in (0, 12):
        D, g, Y = data(o, False)[:3]
        if p3:
            z = np.load(P3 / f"j11_rows_o{o}.npz"); ref_g, ref_Y = z["g"], z["Y"]; out = P3 / f"tabs_p3_o{o}.npy"
        else:
            R = rows(o, False); ref_g, ref_Y = R["g"], R["Y"]; out = jn.PARTS / f"tabs_s1_o{o}.npy"
        assert len(g) == len(ref_g) and (g == ref_g).all() and np.allclose(np.nan_to_num(Y, nan=-1), np.nan_to_num(ref_Y, nan=-1))
        t = hours(D, o); assert np.isfinite(t).all(); np.save(out, t)
        print(f"origin {o}: {'period III' if p3 else 'sample I'} rows {len(t)} | years {int(D.year.min())}-{int(D.year.max())} -> {out.name}", flush=True)
