"""J25 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): is the attention copula's failure at the +12 h origin a data-size failure?
At +12 h the training sets are about a fifth of the peak's (J4: 7,020 rows from 722 storms against 38,168 from 7,089; J11: 12,650 /
1,195 against 65,767 / 11,980), and J19 found ATC below NSC there (J4 workload -1.7 to -2.0%; short leads in both splits) while it
leads NSC by 0.4-0.6% at the peak with all the data. Here ATC is trained at the PEAK origin on J14's subsamples of the training
storms (1/8 and 1/2; replicates 0 and 1; whole storms, folds kept; the 1/8 subsamples have 5-8k rows, the size of the +12 h sets),
with J19's protocol on the subsample (D in {32, 64} on its folds 0-3, early stopping on its fold 4, patience 4, at most 40 epochs;
refit on the whole subsample for the chosen epochs). NSC, NFC and STR are J14's fits on the same subsample (J14's configurations,
selected steps and STR fit, refitted exactly as in J14), so their scenarios and gains reproduce J14. Marginals and IND's residual
pools are those of J4 / J11 (full data), as in J14. Scenario seed 0 (J14's); ATC drawn per 2-degree cell as in J19.
  python joint_atc_lc.py smoke             tiny subsample, few epochs: shapes and checks only, no readings
  python joint_atc_lc.py run J4 8 0        split, 1/fraction, replicate -> nfc_parts/J25_J4_f8_r0.json
  python joint_atc_lc.py collect           -> results/v1/info_ceiling/joint_atc_lc.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_atc as ja  # noqa: E402
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_lc as jl  # noqa: E402
import joint_nfc as jn  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_gap import SEED  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTC = RES / "joint_atc_lc.json"
ARMS = ("IND", "STR", "NFC", "NSC", "ATC")
COMP = (("NSC", "ATC"), ("ATC", "IND"), ("NSC", "IND"), ("ATC", "NFC"), ("NSC", "NFC"), ("NSC", "STR"), ("ATC", "STR"), ("NFC", "IND"), ("STR", "IND"))
SPLITS, INV_FRACS, REPS = ("J4", "J11"), (8, 2), (0, 1)


def run(split, inv, rep, smoke):
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, jl.ORIGIN, smoke); fl = R["fold"]
    elig, st, pools, zs, zl = jh.strata_h(R)
    sub, nst = jl.subsample(R, inv, rep); sub &= elig
    pi, pj, dd = jl.capped_pairs(R, sub); zsub = zl.copy(); zsub[~sub] = np.nan
    fits, _ = jn.stored(split, jl.ORIGIN)
    Xn = jn.features(R, sub); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zsub), dtype=torch.float32)
    rw = np.flatnonzero(sub & np.isfinite(zsub).all(1)); full = (rw, pi, pj, dd.astype(np.float32))
    if smoke:
        from joint_struct import fit_template
        p_str = fit_template("STR", zsub, pi, pj, dd, 30); steps = {a: 10 for a in ("NFC", "NSC")}; j14 = None
    else:
        j14 = json.loads((jn.PARTS / f"J14_{split}_f{inv}_r{rep}.json").read_text()); p_str = j14["STR_fit"]
        steps = {a: j14["selection"][a]["best_step"] for a in ("NFC", "NSC")}
    cfgs = jl.configs(split, smoke); models = {}
    for arm in ("NFC", "NSC"):
        cfg, i_ = cfgs[arm]; mdl = jl.build(arm, X.shape[1], cfg, p_str, i_)
        jn.train(mdl, X, zt, *full, cfg, steps[arm], val=None, seed=100 + i_); mdl.eval(); models[arm] = mdl
    it_tr = ja.storm_items(R, Xn, zsub, rw[fl[rw] != jn.VAL_FOLD]); it_va = ja.storm_items(R, Xn, zsub, rw[fl[rw] == jn.VAL_FOLD])
    it_all = ja.storm_items(R, Xn, zsub, rw); sel = []
    for c, cfg in enumerate(ja.GRID[:1] if smoke else ja.GRID):
        h = ja.train_atc(ja.make_atc(Xn.shape[1], cfg), it_tr, 2 if smoke else ja.EPOCHS, val_items=it_va, seed=c); sel.append(dict(cfg=cfg, **h))
        print(f"  {split} 1/{inv} rep {rep} ATC {cfg}: stopped at epoch {h['best_epoch']}" + ("" if smoke else f" val {h['best_val']:.5f}"), flush=True)
    bi = min(range(len(sel)), key=lambda i: sel[i]["best_val"]); cfg = sel[bi]["cfg"]
    atc = ja.make_atc(Xn.shape[1], cfg); ja.train_atc(atc, it_all, 1 if smoke else max(1, sel[bi]["best_epoch"]), val_items=None, seed=100 + bi)
    atc.eval(); models["ATC"] = atc
    out = dict(split=split, inv_frac=inv, rep=rep, storms=int(nst), rows=int(len(rw)), selection=dict(chosen=cfg, configs=sel),
               atc_parameters=int(sum(p.numel() for p in atc.parameters())))
    params = {"COP": fits["COP"], "SEP": fits["SEP"], "STR": p_str}; jf.ARMS, jf.COMP = ARMS, COMP
    E, te, pos = jh.generate(R, st, pools, params, jl.SD); base = SEED + jl.SD
    for a in models:
        E[a] = np.empty_like(E["IND"])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
        for a, mdl in models.items():
            lat = ja.atc_latents(mdl, Xn, R, m, [base, key, 11]) if a == "ATC" else jn.latents(mdl, X, R, m, [base, key, 7])
            E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
    if smoke:
        ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in ("STR", *models))
        w = jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  smoke {split} 1/{inv} rep {rep}: storms {nst} | finite {all(np.isfinite(E[a]).all() for a in ARMS)} | arms keep IND's draws {ok}"
              f" | ATC params {out['atc_parameters']} | keys {sorted(w)}", flush=True)
        return out
    out["lags"] = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + L, extra=False) for L in (24, 48)}
    out["workload"] = jf.one_work(R, E, pos, te, SEED + 7)
    out["reproduces_J14"] = max(abs(x - y) for c in ("NSC_vs_STR", "NSC_vs_NFC", "NSC_vs_IND") for x, y in zip(out["workload"]["gains"][c], j14["workload"]["gains"][c]))
    print(f"  {split} 1/{inv} rep {rep}: storms {nst} rows {len(rw)} | reproduces J14 {out['reproduces_J14']:.1e} | work " + json.dumps(
        {c: [round(100 * x, 2) for x in out["workload"]["gains"][c]] for c in ("NSC_vs_ATC", "ATC_vs_IND", "NSC_vs_IND", "ATC_vs_NFC")})
        + " | L48 " + json.dumps({c: [round(100 * x, 2) for x in out["lags"]["L48"]["gains"][c]] for c in ("NSC_vs_ATC", "ATC_vs_IND")}), flush=True)
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J25_{split}_f{inv}_r{rep}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    # amendment 1 (before any half-data reading): the 1/2 runs were dropped after J25-a failed in both splits, so J25-c is "not run"
    parts = {(sp, inv, r): json.loads((jn.PARTS / f"J25_{sp}_f{inv}_r{r}.json").read_text()) for sp in SPLITS for inv in INV_FRACS for r in REPS
             if (jn.PARTS / f"J25_{sp}_f{inv}_r{r}.json").exists()}
    W = lambda sp, inv, r, c: parts[(sp, inv, r)]["workload"]["gains"][c]  # noqa: E731
    half = all((sp, 2, r) in parts for sp in SPLITS for r in REPS)
    dec = {"reproduces_J14": all(P["reproduces_J14"] < 1e-6 for P in parts.values()),
           "J25a_NSC_better_than_ATC_at_1_8": {sp: all(W(sp, 8, r, "NSC_vs_ATC")[1] > 0 for r in REPS) for sp in SPLITS},
           "J25b_ATC_better_than_IND_at_1_8": {sp: all(W(sp, 8, r, "ATC_vs_IND")[1] > 0 for r in REPS) for sp in SPLITS},
           "J25c_NSC_vs_ATC_at_1_2": {sp: ("better" if all(W(sp, 2, r, "NSC_vs_ATC")[1] > 0 for r in REPS) else
                                           "worse" if all(W(sp, 2, r, "NSC_vs_ATC")[2] < 0 for r in REPS) else "tie") for sp in SPLITS} if half else "not run"}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J25)", "arms": ARMS, **{f"{sp}_f{inv}_r{r}": P for (sp, inv, r), P in parts.items()}, "decision": dec}
    OUTC.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTC, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        run("J4", 32, 0, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), int(_ARGS[3]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
