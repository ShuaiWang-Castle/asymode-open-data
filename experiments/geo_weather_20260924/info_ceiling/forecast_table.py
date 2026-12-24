"""AsymODE and its controls on held-out US storms, scored in three ways (report only; the registered readings are in three_asym.py and evidence.py).

  python forecast_table.py paths <name ...>     held-out paths of the next 48 hours at the four origins, cached
  python forecast_table.py read                 errors of the 90% and 50% restoration times (hours) and of the whole curve, for the paths that
                                                are cached -> results/v1/info_ceiling/forecast_table.json

Curve error: sum over 48 hours of |forecast - record| over the recorded customer-hours out, in %. Rows, design weights and the bootstrap over
storm families are those of the registered readings; every control is compared with AsymODE trained on the same seed."""
import json, sys
import numpy as np

import evidence as E
from post_onset import etr
from probe import RES

ARMS = {**{f"AsymODE s{s}": ("evidence", f"v1r48_rkm_s{s}", "W+Cin+RK", None) for s in (0, 1, 2)}, **{f"no neighbours s{s}": ("evidence", f"v1r48_hostm_s{s}", "W+Cin", None) for s in (0, 1, 2)}, **{f"no rates s{s}": ("evidence", f"v1r48_binfm_s{s}", "W+Cin", "real") for s in (1, 2)},
        "none s1": ("off", "v1r48_symm_s1", "W+Cin", "all"), "no populations s1": ("off", "v1r48_sirm_s1", "W+Cin+RK", "population"), "no inputs s1": ("off", "v1r48_inpm_s1", "W+Cin+RKb", "inputs")}
F = lambda k: E.CACHE / f"path_{k.replace(' ', '_')}.npy"


def paths(*names):
    import screen
    import three_asym as A
    F0 = screen.load("v1D"); n = len(F0["w"]) if "w" in F0 else len(E.load_static()["w"])
    for k in names:
        how, lab, arm, x = ARMS[k]
        if F(k).exists(): continue
        P = [E.rollout(F0, lab, arm, d, n, binput=x) if how == "evidence" else A.rollout(F0, lab, arm, x, d, n) for d in E.ORIGINS]; np.save(F(k), np.stack(P)[:, :, :48].astype(np.float32)); print(k, "cached", flush=True)


def read():
    import screen
    ctx = E.setup(); n, W = ctx["n"], ctx["W4"]; have = [k for k in ARMS if F(k).exists()]; P = {k: np.load(F(k)).astype(float).reshape(4 * n, 48) for k in have}; Y, M = [], []
    for o in ctx["org"]: Fs = screen.shift_origin(ctx["F0"], o["d"]); Y.append(Fs["y"][:, :48].astype(float)); M.append(Fs["m"][:, :48].astype(float))
    Y, M, y0, sel = np.concatenate(Y), np.concatenate(M), np.concatenate([o["y0"] for o in ctx["org"]]), np.concatenate([o["sel"] for o in ctx["org"]]); ok = sel & np.all([~np.isnan(p).any(1) for p in P.values()], 0); O = np.where(M > 0, Y, np.inf); base = (M * np.where(M > 0, Y, 0)).sum(1)
    e = {k: {**{q: np.abs(np.clip(etr(np.nan_to_num(p), y0, f, 48), 1, 49) - np.clip(etr(O, y0, f, 48), 1, 49)) for q, f in (("t90", .1), ("t50", .5))}, "curve": (M * np.abs(np.nan_to_num(p) - np.where(M > 0, Y, 0))).sum(1)} for k, p in P.items()}; R = dict(rows=int(ok.sum()), error={}, lower_by={})
    for k in have:
        R["error"][k] = {q: float(np.average(e[k][q][ok], weights=W[ok])) for q in ("t90", "t50")} | {"curve": float(100 * (W * e[k]["curve"])[ok].sum() / (W * base)[ok].sum())}; f = f"AsymODE s{k[-1]}"
        if f != k and f in have: R["lower_by"][k] = {q: E.ci(e[f][q], e[k][q], ok, ctx) for q in ("t90", "t50", "curve")}
        print("%-20s" % k, "  ".join("%s %.2f" % (q, v) for q, v in R["error"][k].items()), "| AsymODE lower by", "  ".join("%s %.1f%% [%.1f, %.1f]" % (q, *(100 * x for x in v)) for q, v in R["lower_by"].get(k, {}).items()))
    (RES / "forecast_table.json").write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": {"paths": paths, "read": read}[sys.argv[1]](*sys.argv[2:])
