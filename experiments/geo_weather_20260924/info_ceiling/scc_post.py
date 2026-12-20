"""Post hoc PH1-PH3 for J29 (notes/SCC_20261220_ZH.md; registered before running; do not change any verdict).
  python scc_post.py ph3        storm-weighting robustness of the staging readings (from the registered JSON)
  python scc_post.py ph12       conformal factors and coverage by design-effect decile (from scc_test.py dump)
  -> results/v1/info_ceiling/scc_post.json (merged)
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
from scipy.stats import norm

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
from restoration_curves import RES  # noqa: E402

PARTS = RES.parents[4] / "runs/geo_weather_20260924/info_ceiling_20260930/nfc_parts"
OUT = RES / "scc_post.json"
SEED, B = 20261213, 2000
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_out():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def wgain(x, y, w, rng):
    """1 - sum w x / sum w y with a storm bootstrap (x, y absolute regrets; w storm weights)."""
    n = len(x); pt = 1 - (w * x).sum() / (w * y).sum(); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n); bs.append(1 - (w[i] * x[i]).sum() / (w[i] * y[i]).sum())
    return [float(pt), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def ph3():
    J = json.loads((RES / "scc_test.json").read_text()); res = {}
    for sp in ("J4", "J11"):
        for sd in ("0", "1"):
            d = J[sp]["seeds"][sd]["AN"]["decision"]["p10_t5"]; orc = np.array(d["oracle"]); ab = {a: np.array(v) for a, v in d["absolute_regret"].items()}
            r = {}
            for g in GAMMAS:
                w = orc ** (g - 1.0)                                   # regret_s / oracle_s weighted by oracle_s^g: g = 1 pooled, g = 0 mean relative
                for c in ("IND", "CONF", "ATCC", "NFC", "C3P"):
                    r.setdefault(f"C3_vs_{c}", {})[str(g)] = wgain(ab["C3"], ab[c], w, np.random.default_rng(SEED + 71))
            res[f"{sp}_s{sd}"] = r
            print(sp, sd, {k: {g: round(100 * v[0], 1) for g, v in x.items()} for k, x in r.items()}, flush=True)
    out = load_out(); out["ph3_storm_weighting"] = res; OUT.write_text(json.dumps(out))


def ph12():
    out = load_out(); z = norm.ppf(0.95); res = {}
    for sp in ("J4", "J11"):
        D = pickle.loads((PARTS / f"J29_{sp}_dump.pkl").read_bytes())
        for key, v in D.items():
            if not key.endswith("_AN") and not key.endswith("_POOL"):
                continue
            fac = {al: {a: f for a, f in fa.items()} for al, fa in v["fac_by_alpha"].items()}
            r = dict(factors=fac)
            for k in ("cell2", "storm"):
                g = v["groups"][k]; de = np.asarray(g["DE"]); qs = np.quantile(de, np.linspace(0, 1, 11)); dd = np.clip(np.searchsorted(qs, de, side="right") - 1, 0, 9)
                ia = 1                                                  # alpha 0.10 is index 1 of ALPHAS
                rows = []
                for j in range(10):
                    m = dd == j
                    rows.append(dict(n=int(m.sum()), de_median=float(np.median(de[m])), ind_pred=float(np.mean(2 * norm.cdf(z / np.sqrt(de[m])) - 1)),
                                     **{a: float(np.asarray(g["cov"][a])[ia][m].mean()) for a in g["cov"]}))
                r[f"{k}_by_de_decile"] = rows
            res[f"{sp}_{key}"] = r
            c2 = r["cell2_by_de_decile"]; print(sp, key, "IND emp/pred by DE decile:", [(round(x["de_median"], 2), round(x["IND"], 3), round(x["ind_pred"], 3)) for x in c2], flush=True)
            print("   C3", [round(x["C3"], 3) for x in c2], "CONF", [round(x["CONF"], 3) for x in c2], flush=True)
    out["ph12"] = res; OUT.write_text(json.dumps(out))


if __name__ == "__main__":
    {"ph3": ph3, "ph12": ph12}[_ARGS[0]]()
