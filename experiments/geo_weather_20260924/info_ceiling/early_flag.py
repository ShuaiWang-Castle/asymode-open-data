"""DEC (notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md, DEC section): flagging long outages at the peak from public data.
Sample I county-episodes. A long outage = first-day remaining share A24 >= 0.5 (half of the peak outage still out on
average over hours 1-24). At the peak, LightGBM (fixed settings as R2*, storm-grouped 5-fold) ranks episodes by the
predicted probability of a long outage from an information set; the flagged set is the top 10% of all episodes.
  information sets: P (own size, customers, clock, month, year); P+G (burden rings); P+S (arrival shape, R2G);
                    P+G+K (+ context, R2K); P+G+K+S
  metrics: AUC; recall of long outages in the flagged set; share of first-day customer-hours (A24 x C0 x 24) in it
  python early_flag.py   -> results/v1/info_ceiling/early_flag.json
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from regional_context import CACHE as CTX  # noqa: E402
from regional_restoration_r2 import SEED  # noqa: E402
from probe import RES  # noqa: E402

GEOM = CTX.parent / "regional_geometry_rows.parquet"
ONSET = CTX.parent / "regional_onset_rows.parquet"
P = ["logpeak", "logcust", "hour", "msin", "mcos", "year"]
G = ["g0_d0", "g1_d0", "g2_d0"]
K = ["k_n_d0", "k_w_d0", "k_rem_d0", "k_speed_d0", "k_el_d0", "k_near_rem_d0", "k_near_el_d0", "k_near_d_d0"]
S = ["J1", "J3", "Ninc5", "rise_h", "rise_cens", "start_frac", "J1_cty"]
SETS = {"P": P, "P+G": P + G, "P+S": P + S, "P+G+K": P + G + K, "P+G+K+S": P + G + K + S}
TOP = 0.10
B = 2000


def oof_prob(X, y, g):
    from sklearn.model_selection import GroupKFold
    p = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, seed=SEED,
             deterministic=True, num_threads=2, verbose=-1)
    out = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        out[te] = lgb.train(p, lgb.Dataset(X[tr], y[tr]), 400).predict(X[te])
    return out


def auc(y, s):
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def flag_metrics(y, ch, s, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    yy, cc, ss = y[idx], ch[idx], s[idx]
    k = int(round(TOP * len(idx))); top = np.argsort(-ss, kind="stable")[:k]
    return float(yy[top].sum() / max(yy.sum(), 1)), float(cc[top].sum() / cc.sum())


def main() -> None:
    D = pd.read_parquet(GEOM).drop(columns="J1").join(pd.read_parquet(ONSET))   # J1 from the R2G onset cache (same definition)
    D = D[D.a24.notna()].reset_index(drop=True)
    y = (D.a24.to_numpy() >= .5).astype(int); ch = D.a24.to_numpy() * D.C0.fillna(0).to_numpy() * 24; g = D.storm.to_numpy()
    sc = {k: oof_prob(D[v].to_numpy(float), y, g) for k, v in SETS.items()}
    out = {"design": "notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md (DEC)", "rows": int(len(D)), "long_share": float(y.mean()),
           "auc": {k: auc(y, v) for k, v in sc.items()}, "recall_top10": {}, "custhours_top10": {}}
    for k, v in sc.items():
        out["recall_top10"][k], out["custhours_top10"][k] = flag_metrics(y, ch, v)
    _, gi = np.unique(g, return_inverse=True); blocks = pd.Series(np.arange(len(g))).groupby(gi).apply(lambda s: s.to_numpy()).tolist()
    rng = np.random.default_rng(SEED + 120); diffs = {"S_over_GK": [], "S_vs_G": []}
    for _ in range(B):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        a = flag_metrics(y, ch, sc["P+G+K+S"], idx)[0]; b = flag_metrics(y, ch, sc["P+G+K"], idx)[0]
        c = flag_metrics(y, ch, sc["P+S"], idx)[0]; d = flag_metrics(y, ch, sc["P+G"], idx)[0]
        diffs["S_over_GK"].append(a - b); diffs["S_vs_G"].append(c - d)
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]  # noqa: E731
    out["D1_recall_gain_arrival_over_burden_context"] = [out["recall_top10"]["P+G+K+S"] - out["recall_top10"]["P+G+K"], *q(diffs["S_over_GK"])]
    out["D2_recall_arrival_vs_burden"] = [out["recall_top10"]["P+S"] - out["recall_top10"]["P+G"], *q(diffs["S_vs_G"])]
    out["D1"] = bool(out["D1_recall_gain_arrival_over_burden_context"][1] > 0)
    print(json.dumps(out, indent=1))
    (RES / "early_flag.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
