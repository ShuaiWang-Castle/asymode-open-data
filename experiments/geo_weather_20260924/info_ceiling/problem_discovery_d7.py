"""D7 (notes/PROBLEM_DISCOVERY_SCOPE_20261209_ZH.md): regional skill of the host + storm field (X) and the independent version (I)
against storm-type climatology, from the per-group D6 tables. Positive = higher total pinball loss than the reference."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES

TAUS = (.5, .8, .9, .95)


def pin(q, obs, tau):
    return tau * np.maximum(obs - q, 0) + (1 - tau) * np.maximum(q - obs, 0)


def climatology(D: pd.DataFrame, pooled: bool) -> pd.DataFrame:
    D = D.copy(); D["share"] = D.obsN / D.n
    for k in sorted(D.fold.unique()):
        tr = D[D.fold != k]
        for i in D.index[D.fold == k]:
            ref = tr if pooled else tr[tr.regime == D.at[i, "regime"]]
            for tau in TAUS:
                D.at[i, f"C_N_pin{int(tau * 100)}"] = pin(np.quantile(D.at[i, "n"] * ref.share.values, tau), D.at[i, "obsN"], tau)
                D.at[i, f"C_K_pin{int(tau * 100)}"] = pin(np.quantile(ref.obsK.values, tau), D.at[i, "obsK"], tau)
    return D


def main() -> None:
    out = {}
    for lvl, f in (("system", "problem_discovery_d6_systems.csv"), ("system_x_state", "problem_discovery_d6_substate.csv")):
        D = pd.read_csv(RES / f)
        Creg, Call = climatology(D, False), climatology(D, True)
        D = D.join(Creg[[c for c in Creg if c.startswith("C_")]].rename(columns=lambda c: "Creg" + c[1:]))
        D = D.join(Call[[c for c in Call if c.startswith("C_")]].rename(columns=lambda c: "Call" + c[1:]))
        rng = np.random.default_rng(20261210); by_reg = {}
        for q, r in D.groupby("system").regime.first().items():
            by_reg.setdefault(r, []).append(q)
        draws = [np.concatenate([rng.choice(v, len(v)) for v in by_reg.values()]) for _ in range(2000)]
        res = {"groups": int(len(D))}
        for a, b in (("X", "Creg"), ("I", "Creg"), ("X", "Call"), ("Creg", "Call")):
            for qn in ("N", "K"):
                for tau in TAUS:
                    ca, cb = f"{a}_{qn}_pin{int(tau * 100)}", f"{b}_{qn}_pin{int(tau * 100)}"
                    gs = D.groupby("system")[[ca, cb]].sum()
                    pt = float(gs[ca].sum() / gs[cb].sum() - 1)
                    bs = [float(gs[ca].reindex(d).sum() / gs[cb].reindex(d).sum() - 1) for d in draws]
                    res[f"{a} vs {b} {qn} tau{int(tau * 100)}"] = [pt, float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
        # by regime, X vs Creg at tau 0.5 and 0.9
        for r in sorted(D.regime.unique()):
            for qn in ("N", "K"):
                for tau in (.5, .9):
                    ca, cb = f"X_{qn}_pin{int(tau * 100)}", f"Creg_{qn}_pin{int(tau * 100)}"
                    sub = D[D.regime == r]; res[f"by regime {r} X vs Creg {qn} tau{int(tau * 100)}"] = float(sub[ca].sum() / sub[cb].sum() - 1)
        out[lvl] = res
    (RES / "problem_discovery_d7.json").write_text(json.dumps(out, indent=1) + "\n")
    for lvl, res in out.items():
        print("==", lvl, res["groups"], "groups")
        for k, v in res.items():
            if isinstance(v, list):
                print(f"  {k}: {100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]")
            elif k != "groups":
                print(f"  {k}: {100 * v:+.1f}%")


if __name__ == "__main__":
    main()
