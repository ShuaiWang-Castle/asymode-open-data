"""Post hoc diagnostic 1p (notes/TWO_FLOW_VALIDATION_SCOPE_20261221_ZH.md): the split of the OBSERVED net path by the
trained damage rate, against no overlap and against an overlap proportional to the outage level. Changes no verdict."""
import json

import numpy as np
import pandas as pd

import tf1_flows15 as t
from post_onset import boot_setup, ratio_ci

s = t.load_static(); w, reg, fam = s["w"].astype(float), s["regime"].astype(str), s["family"].astype(str); n = len(w)
T = t.build(); y0 = np.where(T["ok0"], T["y0"], np.nan)
P0, _ = t.model(t.MSE3[0], n)
sub = np.isfinite(T["A"]).all(1) & (T["obs"].sum(1) >= 40) & (np.nan_to_num(y0) >= .01) & np.isfinite(P0).all(1)
A, R = T["A"], T["R"]; ov = np.minimum(A, R); dp = A - R                      # visible net change = visible damage - visible restoration
lev = np.concatenate([np.nan_to_num(y0)[:, None], T["h"][:, :-1]], 1)
SA, SR = A.sum(1), R.sum(1); keys, g, counts = boot_setup(reg, fam)
base = np.abs(np.maximum(dp, 0).sum(1) - SA)                                   # the same number for both flows: only the overlap is missing
c = np.full(n, np.nan)
for k in range(1, 6):
    idx = np.load(t.RUNS / t.MSE3[0] / f"fold{k:02d}" / "outer.npz")["idx"]; tr = sub.copy(); tr[idx] = False
    c[idx] = (w[tr] * ov[tr].sum(1)).sum() / (w[tr] * lev[tr].sum(1)).sum()
prop = np.abs(c * lev.sum(1) - ov.sum(1))
res = {"n": int(sub.sum()), "overlap_per_unit_stock_hour": float(np.nanmedian(c))}
gain = lambda a, b: ratio_ci(np.nan_to_num(a), np.nan_to_num(b), sub, w, keys, g, counts)  # noqa: E731
errs = {}
for lab in t.MSE3 + ["v1r48_rkuf_s2", "v1r48_hostf_s0", "v1r48_hostf_s1", "v1r48_hostf_s2"]:
    _, u = t.model(lab, n); D = u * (1 - lev); D = np.where(D - dp < 0, dp, D); o = D - np.maximum(dp, 0)
    errs[lab] = np.abs(o.sum(1) - ov.sum(1))
    res[lab] = dict(overlap=float(np.average(o.sum(1)[sub], weights=w[sub])), spearman=float(pd.Series(o.sum(1)[sub]).corr(pd.Series(ov.sum(1)[sub]), method="spearman")))
e = np.mean([errs[l] for l in t.MSE3], 0)
res["model_vs_no_overlap"], res["model_vs_proportional"], res["proportional_vs_no_overlap"] = gain(e, base), gain(e, prop), gain(prop, base)
res["visible_overlap"] = float(np.average(ov.sum(1)[sub], weights=w[sub]))
res["spearman_level"] = float(pd.Series(lev.sum(1)[sub]).corr(pd.Series(ov.sum(1)[sub]), method="spearman"))
(t.RES / "tf1p_observed_path.json").write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))
