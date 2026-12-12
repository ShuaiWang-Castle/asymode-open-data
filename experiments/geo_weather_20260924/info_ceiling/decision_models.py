"""DEC-M (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, DEC-M section): can the restoration-curve models of R2X serve
the DEC decision as well as a dedicated classifier? Each R2X model's out-of-fold curve gives a predicted first-day
remaining share (linear interpolation of the 12-lag curve to hours 1..24, with u(0) = 1, then the mean); episodes are
ranked by it and the top 10% flagged, as in DEC. Reference: the DEC classifier (LightGBM, P+G+K+S), refitted with the
same settings and folds (deterministic). Same rows as DEC (A24 observed).
  python decision_models.py   -> results/v1/info_ceiling/decision_models.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from early_flag import SETS, TOP, auc, flag_metrics, oof_prob  # noqa: E402
from regional_context import CACHE as CTX  # noqa: E402
from regional_restoration_r2 import SEED  # noqa: E402
from probe import RES  # noqa: E402

GEOM = CTX.parent / "regional_geometry_rows.parquet"
ONSET = CTX.parent / "regional_onset_rows.parquet"
LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72]
U = [f"u{L}" for L in LAGS]
KINDS = ("ODE1", "ODE2c", "ODE2", "ODE2+", "MLP", "GBM")
B = 2000


def pred_a24(curve):
    """Mean of the curve over hours 1..24 by linear interpolation on (0, 1), (L, u_L)."""
    xs = np.r_[0.0, LAGS[:9]]; hrs = np.arange(1, 25, dtype=float)
    c = np.c_[np.ones(len(curve)), np.clip(curve[:, :9], 0, 1.5)]
    return np.array([np.interp(hrs, xs, row).mean() for row in c])


def main() -> None:
    D = pd.read_parquet(GEOM).drop(columns="J1").join(pd.read_parquet(ONSET))
    keep_r2x = D[U].notna().any(axis=1).to_numpy()                       # R2X row set (load() in restoration_curves.py)
    z = np.load(CTX.parent / "r2x_torch.npz"); preds = {k: z[k.replace("+", "plus")] for k in KINDS if k != "GBM"}
    preds["GBM"] = np.load(CTX.parent / "r2x_gbm.npy")
    assert all(v.shape[0] == keep_r2x.sum() for v in preds.values())
    full = {k: np.full((len(D), len(LAGS)), np.nan) for k in preds}
    for k, v in preds.items():
        full[k][keep_r2x] = v
    ok = D.a24.notna().to_numpy()                                         # DEC row set
    Dd = D[ok].reset_index(drop=True)
    y = (Dd.a24.to_numpy() >= .5).astype(int); ch = Dd.a24.to_numpy() * Dd.C0.fillna(0).to_numpy() * 24; g = Dd.storm.to_numpy()
    sc = {"classifier": oof_prob(Dd[SETS["P+G+K+S"]].to_numpy(float), y, g)}
    for k, v in full.items():
        a = pred_a24(np.nan_to_num(v[ok], nan=1.0)); sc[k] = a
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DEC-M)", "rows": int(len(Dd)), "long_share": float(y.mean()),
           "auc": {k: auc(y, v) for k, v in sc.items()}, "recall_top10": {}, "custhours_top10": {}}
    for k, v in sc.items():
        out["recall_top10"][k], out["custhours_top10"][k] = flag_metrics(y, ch, v)
    out["a24_mae"] = {k: float(np.abs(sc[k] - Dd.a24.to_numpy()).mean()) for k in full}
    _, gi = np.unique(g, return_inverse=True); blocks = pd.Series(np.arange(len(g))).groupby(gi).apply(lambda s: s.to_numpy()).tolist()
    rng = np.random.default_rng(SEED + 140); diffs = {k: [] for k in full}
    for _ in range(B):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        base = flag_metrics(y, ch, sc["classifier"], idx)[0]
        for k in full:
            diffs[k].append(flag_metrics(y, ch, sc[k], idx)[0] - base)
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]  # noqa: E731
    out["recall_vs_classifier"] = {k: [out["recall_top10"][k] - out["recall_top10"]["classifier"], *q(diffs[k])] for k in full}
    lab = lambda v: "curve model better" if v[1] > 0 else ("classifier better" if v[2] < 0 else "tie")  # noqa: E731
    out["reading"] = {k: lab(v) for k, v in out["recall_vs_classifier"].items()}
    print(json.dumps(out, indent=1))
    (RES / "decision_models.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
