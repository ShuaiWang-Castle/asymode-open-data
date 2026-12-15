Exploratory checks on the training period only (J4 split, storms 2018-22, peak origin); no test-period data. Run from
info_ceiling/ as `python explore_tail/<name>.py`. Readings are recorded in notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md
("TX0" and "TX1" entries, 2026-12-15).
  tail_check.py   pairwise joint co-exceedance of the normal scores vs a Gaussian copula with the same pooled correlation
  tail_model.py   the same vs the fitted NSC / NFC / STR (pair-specific correlations)
  tail_storm.py   storm-level standardized mean of the normal scores under NSC (tails, skewness, by burden)
  tail_skew.py    NSC with the congestion-convexity delay in place of the Gaussian slope (simulated co-exceedance)
  tail_scale.py   NSC with a storm-level log-normal scale on the shared components (simulated co-exceedance)
  tail_where.py   where the excess co-exceedances sit (same-location pairs, storm concentration)
  tx1_crosslag.py same-county correlation between lags: observed normal scores vs the fitted NSC / NFC / STR, by forecast tercile
