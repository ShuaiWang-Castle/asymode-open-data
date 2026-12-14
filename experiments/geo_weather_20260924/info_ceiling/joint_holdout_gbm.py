"""J4 stage 1 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): LightGBM-L1 marginal predictions with a temporal split, for the lags the
joint tests use (6, 12, 24, 48 h). Training years 2018-2022: 5-fold storm-grouped out-of-fold predictions (residual pools and
dependence fits). Test years 2023-2025: predictions of the model fitted on all training years. Same features, objective and settings
as R2X (origin 0) and HZK66 (origin 12). Never imports torch (two OpenMP runtimes crash on this machine).
  python joint_holdout_gbm.py smoke   150 storms on each side of the split, 20 rounds
  python joint_holdout_gbm.py         -> evidence_cache/joint_holdout_gbm_o{0,12}.npz  (pred [rows, 12 lags], NaN off the joint lags;
                                         fold: 0-4 training out-of-fold, 5 test)
"""
from __future__ import annotations

import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from cohort_kernel import O12, data  # noqa: E402
from restoration_curves import CACHE_DIR, SEED, folds  # noqa: E402

JLAGS, TEST_FROM = (6, 12, 24, 48), 2023
OUTH = lambda o, smoke=False: CACHE_DIR / f"joint_holdout_gbm_o{o}{'_smoke' if smoke else ''}.npz"  # noqa: E731


def fit_predict(X, Y, M, tr, te, cols, rounds):
    import lightgbm as lgb
    p = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=1.0,
             seed=SEED, deterministic=True, num_threads=2, verbose=-1)
    out = np.full((len(te), Y.shape[1]), np.nan)
    for j in cols:
        ok = tr[M[tr, j] > 0]
        out[:, j] = np.clip(lgb.train(p, lgb.Dataset(X[ok], Y[ok, j]), rounds).predict(X[te]), 0, 1.5)
    return out


def main(smoke=False):
    rounds = 20 if smoke else 400
    for origin in (0, O12):
        D, g, Y, M, X, lags, *_ = data(origin, False)
        X = np.nan_to_num(X.astype(float), nan=-9.0); cols = [list(lags).index(L) for L in JLAGS]
        yr = D.year.to_numpy(); test = yr >= TEST_FROM
        if smoke:                                                     # 150 storms on each side of the split
            sel = np.isin(g, np.r_[np.unique(g[~test])[:150], np.unique(g[test])[:150]])
            D, g, Y, M, X, yr, test = D[sel].reset_index(drop=True), g[sel], Y[sel], M[sel], X[sel], yr[sel], test[sel]
        trn = np.flatnonzero(~test); tst = np.flatnonzero(test)
        assert set(np.unique(g[trn])).isdisjoint(np.unique(g[tst])), "a storm spans the split"
        pred = np.full(Y.shape, np.nan); fold = np.full(len(g), -1)
        for f, (a, b) in enumerate(folds(g[trn])):
            pred[trn[b]] = fit_predict(X, Y, M, trn[a], trn[b], cols, rounds); fold[trn[b]] = f
            print(f"origin {origin}: training fold {f + 1} done", flush=True)
        pred[tst] = fit_predict(X, Y, M, trn, tst, cols, rounds); fold[tst] = 5
        assert (fold >= 0).all() and np.isfinite(pred[:, cols]).all()
        np.savez(OUTH(origin, smoke), pred=pred, fold=fold, lags=np.array(lags), sel=(np.flatnonzero(sel) if smoke else np.arange(len(g))))
        print(f"origin {origin}: rows {len(g)} | training {len(trn)} | test {len(tst)} -> {OUTH(origin, smoke).name}", flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
