"""D1' stage 1 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): per-lag conditional quantile marginals for the joint lags (6, 12, 24,
48 h). LightGBM with the quantile objective at TAUS, the same features, folds (5-fold storm-grouped over all years, as J3 / D1) and
settings as the L1 models of R2X (origin 0) and HZK66 (origin 12). Out-of-fold quantiles for every row; per-fold checkpoints.
Never imports torch (two OpenMP runtimes crash on this machine).
  python joint_qr_gbm.py smoke   300 storms, 20 rounds
  python joint_qr_gbm.py         -> evidence_cache/joint_qr_gbm_o{0,12}.npz  (q [rows, 4 lags, len(TAUS)], unsorted raw predictions)
"""
from __future__ import annotations

import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from cohort_kernel import O12, data  # noqa: E402
from restoration_curves import CACHE_DIR, SEED, folds  # noqa: E402

JLAGS = (6, 12, 24, 48)
TAUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
OUTQ = lambda o, smoke=False: CACHE_DIR / f"joint_qr_gbm_o{o}{'_smoke' if smoke else ''}.npz"  # noqa: E731
FOLDQ = lambda o, f, smoke=False: CACHE_DIR / "joint_qr_folds" / f"o{o}_f{f}{'_smoke' if smoke else ''}.npz"  # noqa: E731


def fit_fold(X, Y, M, tr, te, cols, rounds):
    import lightgbm as lgb
    out = np.full((len(te), len(cols), len(TAUS)), np.nan)
    for k, j in enumerate(cols):
        ok = tr[M[tr, j] > 0]; ds = lgb.Dataset(X[ok], Y[ok, j], free_raw_data=False)
        for a, tau in enumerate(TAUS):
            p = dict(objective="quantile", alpha=tau, learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9,
                     bagging_fraction=1.0, seed=SEED, deterministic=True, num_threads=2, verbose=-1)
            out[:, k, a] = lgb.train(p, ds, rounds).predict(X[te])
    return out


def main(smoke=False):
    rounds = 20 if smoke else 400
    FOLDQ(0, 0).parent.mkdir(exist_ok=True)
    for origin in (O12, 0):
        D, g, Y, M, X, lags, *_ = data(origin, smoke)
        X = np.nan_to_num(X.astype(float), nan=-9.0); cols = [list(lags).index(L) for L in JLAGS]
        q = np.full((len(g), len(cols), len(TAUS)), np.nan); fold = np.full(len(g), -1)
        for f, (tr, te) in enumerate(folds(g)):
            ff = FOLDQ(origin, f, smoke)
            if ff.exists():
                q[te] = np.load(ff)["q"]
            else:
                q[te] = fit_fold(X, Y, M, tr, te, cols, rounds); np.savez(ff, q=q[te])
            fold[te] = f
            print(f"origin {origin}: fold {f + 1} done", flush=True)
        assert np.isfinite(q).all() and (fold >= 0).all()
        np.savez(OUTQ(origin, smoke), q=q, fold=fold, taus=np.array(TAUS), jlags=np.array(JLAGS))
        print(f"origin {origin}: rows {len(g)} -> {OUTQ(origin, smoke).name}", flush=True)


if __name__ == "__main__":
    main(smoke="smoke" in _ARGS)
