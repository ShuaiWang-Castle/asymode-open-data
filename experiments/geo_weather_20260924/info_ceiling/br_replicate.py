"""The weekend readings of br_parts.py, br_rival.py, br_dose.py and br_breed.py on several years at once (notes/OTHER_YEARS_SCOPE_20261224_ZH.md).

    python -I br_replicate.py <out name> <year tag> [<year tag> ...]

Every pool-year is a pool of its own, with its own roster, constants and months. Companies are matched over the years by name (upper case,
no accents, no legal form), so that the errors clustered by company treat all years of a company as one observation. Nothing else changes:
the four scripts run as they are on the stacked pool-days."""
import json, re, sys, unicodedata
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import br_crews as K
import br_breed, br_dose, br_parts, br_rival

ONE = K.days; RES = Path(__file__).resolve().parents[1] / "results/v1/info_ceiling"


def plain(name):
    t = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().upper(); return re.sub(r"[^A-Z0-9]+", " ", re.sub(r"\bS\s*[./]?\s*A\b\.?|DISTRIBUIDORA DE ENERGIA|DISTRIBUICAO|DISTRIBUIDORA", " ", t)).strip()


def stack(tags):
    F, names, P = [], [], 0
    for y, tag in enumerate(tags):
        f = ONE(tag); I = json.load(open(K.DATA / tag / "pools.json")); n = np.array([plain(i["utility"]) for i in I]); names.append(n[f["pool"]]); f["cell"] = f["cell"] + 12 * P; f["pool"] = f["pool"] + P; P += len(I); F.append(f)
    out = {k: np.concatenate([f[k] for f in F]) for k in F[0] if hasattr(F[0][k], "shape") and F[0][k].shape}; out["utility"] = np.unique(np.concatenate(names), return_inverse=True)[1]; out["n_pools"] = P; return out


def main(name, *tags):
    f = stack(tags); K.days = lambda tag: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in f.items()}; print("years", tags, "| pool-years", f["n_pools"], "| companies", len(np.unique(f["utility"])))
    br_parts.main(tags[0], RES / f"br_parts_{name}.json"); br_rival.main(tags[0], RES / f"br_rival_{name}.json"); br_dose.main(tags[0], RES / f"br_dose_{name}.json"); br_breed.main(tags[0], RES / f"br_breed_{name}.json")


if __name__ == "__main__": main(*sys.argv[1:])
