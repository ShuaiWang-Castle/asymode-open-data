Exploratory screens on the training period only (J4 split, storms 2018-22, peak origin; fit on training folds 0-3, validate on
fold 4); no test-period data. Run from info_ceiling/ as `python explore_hybrid/<name>.py`. Readings are recorded in
notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md.
  hyb_screen.py   mechanism-anchored residual copula (NSC-R): frozen NSC conditionals + attention mixture correction
  marg_check.py   conditional-marginal structure of the training normal scores (location-scale given the state) and its share of
                  the same-cell pair correlation
