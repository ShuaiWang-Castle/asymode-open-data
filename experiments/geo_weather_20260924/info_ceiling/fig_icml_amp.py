"""Figure data (descriptive, no decision): NSC's learned congestion slope relative to the shared clock, r_i = log(e_i / s_i), against the
regional burden b_i on the test counties of J4 and J11 at the peak origin, with Corollary 16.1's curve r = c + 0.5 log(b / (b + b_h)).
b_h is the endogenous template's fit on the training storms (STRB in J13); c is the one constant fitted here (mean of r - 0.5 log g).
Models: exactly J15's retrained NSC (joint_amp.models), so the class means reproduce J15. Bins: counties with b < 1e-4 (floored there, as J15's
log(b + 1e-4)) form bin 0; nine quantile bins of the rest; c, the slope and R2 use the unfloored counties; storm-cluster bootstrap of each bin mean. Output: results/v1/info_ceiling/fig_icml_amp.json."""
import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_amp as ja  # noqa: E402
import joint_holdout as jh  # noqa: E402
from joint_gap import SEED  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUT, NBIN, NB = RES / "fig_icml_amp.json", 10, 500


def one(split, smoke):
    import torch
    R, b, X, M = ja.models(split, smoke); te = np.flatnonzero(R["fold"] == jh.TEST)
    with torch.no_grad():
        s, e, u, c, v, psi = (t.double().numpy() for t in M["NSC"].amps(X[torch.as_tensor(te)]))
    r, bb, g, cls = np.log(e / s), b[te], R["g"][te], np.clip(R["bcls"][te], 0, 2)
    fin = bool(np.isfinite(r).all())
    if smoke and not fin:  # the 5-step smoke model can have e = 0; the full run requires finite r (checked below)
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    assert smoke or fin, "non-finite r"
    bh = json.loads((RES / "joint_nsc.json").read_text())[f"{split}_origin_0"]["STRB_fit"]["bh"]
    fl = bb < 1e-4; floor = float(fl.mean()); bb = np.maximum(bb, 1e-4)  # same floor as J15's log(b + 1e-4)
    xth = 0.5 * np.log(bb / (bb + bh)); c0 = float(np.mean((r - xth)[~fl]))  # c fitted where b is not floored
    edges = np.quantile(bb[~fl], np.linspace(0, 1, NBIN)); k = np.where(fl, 0, 1 + np.clip(np.digitize(bb, edges[1:-1]), 0, NBIN - 2))
    st = np.unique(g); grp = {q: np.flatnonzero(g == q) for q in st}; rng = np.random.default_rng([SEED, 2000, ("J4", "J11").index(split)])
    boot = []
    for _ in range(20 if smoke else NB):
        ix = np.concatenate([grp[q] for q in rng.choice(st, len(st), replace=True)])
        boot.append([r[ix][k[ix] == j].mean() if (k[ix] == j).any() else np.nan for j in range(NBIN)])
    boot = np.array(boot)
    bins = [dict(b_median=float(np.median(bb[k == j])), r_mean=float(r[k == j].mean()), lo=float(np.nanquantile(boot[:, j], .025)),
                 hi=float(np.nanquantile(boot[:, j], .975)), n=int((k == j).sum()), theory=float(c0 + np.mean(xth[k == j])), floor_bin=bool(j == 0))
            for j in range(NBIN)]
    D = np.column_stack([np.ones(int((~fl).sum())), xth[~fl]]); coef = np.linalg.lstsq(D, r[~fl], rcond=None)[0]
    res = (r - (c0 + xth))[~fl]; r2_county = 1 - res.var() / r[~fl].var()
    bm = np.array([q["r_mean"] for q in bins[1:]]); tm = np.array([q["theory"] for q in bins[1:]]); r2_bins = 1 - ((bm - tm) ** 2).mean() / bm.var()
    grid = np.exp(np.linspace(np.log(np.quantile(bb, .005)), np.log(np.quantile(bb, .995)), 120))
    j15 = None if smoke else json.loads((RES / "joint_amp.json").read_text())[split]["class_means"]
    rep = None if smoke else max(abs(float(r[cls == q].mean()) - j15[str(q)]["r"]) for q in range(3) if (cls == q).any())
    out = dict(split=split, test_rows=int(len(te)), bh=bh, c=c0, bins=bins, ols_slope_on_theory=float(coef[1]), r2_county=float(r2_county),
               r2_bins=float(r2_bins), curve=dict(b=grid.tolist(), r=(c0 + 0.5 * np.log(grid / (grid + bh))).tolist()), reproduces_J15_r_maxabs=rep, share_b_floored=floor)
    print(f"  {'smoke ' if smoke else ''}{split}: rows {len(te)} | finite {fin} | bins {NBIN} | floor share {floor:.3f}"
          + ("" if smoke else f" | reproduces J15 {rep:.1e} | slope on theory {coef[1]:.2f} | R2 county {r2_county:.2f} bins {r2_bins:.2f}"), flush=True)
    return out


def main(smoke=False):
    out = {"design": "figure data (descriptive); notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J15)", "bootstrap": NB}
    for sp in ("J4", "J11"):
        out[sp] = one(sp, smoke)
    if not smoke:
        OUT.write_text(json.dumps(out, indent=1)); print("->", OUT, flush=True)


if __name__ == "__main__":
    main(smoke=bool(_ARGS and _ARGS[0] == "smoke"))
