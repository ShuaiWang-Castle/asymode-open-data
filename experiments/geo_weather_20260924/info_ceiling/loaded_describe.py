"""Where the gain on the storms under a high load comes from (descriptive, asked by the third review; notes/LOADED_STORMS_SCOPE_20261224_ZH.md, last section).

  python loaded_describe.py      -> results/v1/info_ceiling/loaded_describe.json

The registered rows, models and draws of loaded_storms.py. Nothing is trained and no verdict is given.
  window      the same error with a window of 96 hours, for the forecasts issued 24 and 48 hours into the storm (the panel ends 144 hours after its start)
  restored    cases whose record reaches 90% within the window, and cases that do not
A model that says "later than the window" for a case that is, has no error, however late it is; so the two groups are shown apart."""
from __future__ import annotations

import json

import numpy as np

import loaded_storms as L
import new_storms as N
from new_storms import ORIGINS, REG

LIST = ("QO s1", "AsymODE s1", "none s1", "no rates s1", "no inputs s1")


def folds(F0, name, d, hours):
    """held paths [fold, row, hour] of the first `hours` hours; N.rollout and one_equation.t90_folds with a longer cut"""
    import screen
    import torch
    from asymode import gcrk_train as G
    from evidence import RUNS
    from forecast_table import ARMS
    torch.set_num_threads(2); n = len(F0["y0"])
    if name == "QO s1":
        import one_equation as Q
        Fe = screen.attach_open(screen.shift_origin(F0, d), "v1H", d); return np.stack([G.export(Q.engine(Fe, k), Fe, np.arange(n))["P"][:, :hours] for k in range(1, 6)])
    how, lab, arm, x = ARMS[name]; Fe = screen.shift_origin(F0, d); Fb = screen.attach_burden(Fe, "v1H", d, "real"); b = Fb["burden"]; Fe = Fb if "RK" in arm else Fe; out = []
    if how == "off": Fe = screen.asym_off(Fe, x, b if x == "all" else None)
    elif x: e = np.log1p(100.0 * b)[:, None, :].repeat(Fe["xr"].shape[1], 1).astype(np.float32); Fe = dict(Fe); Fe["xr"] = np.concatenate([Fe["xr"], e], -1); Fe["xr_extra"] = 3
    for k in range(1, 6):
        ck = torch.load(RUNS / lab / f"fold{k:02d}" / "final.pt", weights_only=False); e = G.Engine(Fe, np.arange(min(64, n)), None, 0, arm); e.model.load_state_dict(ck["model_state"]); e.stats = ck["stats"]
        if e.model.rest is not None: e.model.rest.open = True
        out.append(G.export(e, Fe, np.arange(n))["P"][:, :hours])
    return np.stack(out)


def main() -> None:
    import screen
    from post_onset import etr
    from probe import B, BOOT_SEED
    F0, Y0, T48, ok, near = L.rows_of("v1H"); reg, fam = F0["regime"].astype(str), F0["family"].astype(str); R, G0, O = np.tile(reg, 4), np.tile(fam, 4), np.repeat(ORIGINS, len(reg)); rng = np.random.default_rng(BOOT_SEED)
    keys = sorted(set(zip(R[ok], G0[ok]))); gid = {k: j for j, k in enumerate(keys)}; G = np.array([gid.get(k, -1) for k in zip(R, G0)]); C = np.zeros((B, len(keys)))
    for r in REG:
        js = np.array([gid[k] for k in keys if k[0] == r], int)
        if len(js): C[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    T96 = []
    for d in ORIGINS: Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); T96.append(etr(np.where(m > 0, y, np.inf), y0, .1, 96))
    T96 = np.concatenate(T96); long = np.isin(O, (24, 48)); P48, P96 = {}, {}
    for name in LIST:
        a, b = [], []
        for j, d in enumerate(ORIGINS): p = folds(F0, name, d, 96).astype(float); a.append(np.stack([np.clip(etr(q, Y0[j], .1, 48), 1, 49) for q in p])); b.append(np.stack([np.clip(etr(q, Y0[j], .1, 96), 1, 97) for q in p]))
        P48[name], P96[name] = np.concatenate(a, 1), np.concatenate(b, 1); print(name, "rolled out", flush=True)
    tot = lambda v, s: np.bincount(G[s], v[s], len(keys))  # noqa: E731

    def lower(a, b, s): p, q = tot(a, s), tot(b, s); x, y = C @ p, C @ q; d = 1 - x / np.where(y > 0, y, np.nan); return [float(1 - p.sum() / q.sum()), *map(float, np.nanquantile(d, [.025, .975]))]
    reg_ = json.loads((N.EXP / "results/v1/info_ceiling/one_equation.json").read_text())["loaded"]; res = {}
    for tag, P, T, W, sel in (("48 hours", P48, T48, 48, ok), ("96 hours, issued at 24 and 48", P96, T96, 96, ok & long), ("48 hours, issued at 24 and 48", P48, T48, 48, ok & long)):
        A = {k: np.abs(v - T).mean(0) for k, v in P.items()}; S = {k: (T - v).mean(0) for k, v in P.items()}; late = {k: (v > W).mean(0) for k, v in P.items()}; out = {}
        for g, s in (("all", sel), ("restored within the window", sel & (T <= W)), ("not restored within the window", sel & (T > W))):
            out[g] = dict(rows=int(s.sum()), storms=int(len(set(G[s]))), recorded=float(T[s].mean()), error={k: float(v[s].mean()) for k, v in A.items()}, early={k: float(v[s].mean()) for k, v in S.items()}, says_beyond={k: float(v[s].mean()) for k, v in late.items()}, lower_by={k: lower(A["QO s1"], A[k], s) for k in LIST if k != "QO s1"}, always_beyond=float(np.abs(W + 1 - T[s]).mean()))
        res[tag] = out
    assert abs(res["48 hours"]["all"]["error"]["QO s1"] - reg_["error"]["QO s1"][0]) < 1e-6 and abs(res["48 hours"]["all"]["lower_by"]["none s1"][0] - reg_["primary"][0]) < 1e-9, "the registered numbers must come back"
    (N.EXP / "results/v1/info_ceiling/loaded_describe.json").write_text(json.dumps(res, indent=1) + "\n")
    for t, o in res.items():
        for g, v in o.items(): print(t, "|", g, v["rows"], "rows", v["storms"], "storms | recorded %.1f | always beyond %.2f" % (v["recorded"], v["always_beyond"]), "|", {k: round(x, 2) for k, x in v["error"].items()}, "| lower", {k: "%.1f [%.1f, %.1f]" % tuple(100 * u for u in x) for k, x in v["lower_by"].items()}, "| early", {k: round(x, 1) for k, x in v["early"].items()}, "| says beyond", {k: round(x, 2) for k, x in v["says_beyond"].items()})


if __name__ == "__main__": main()
