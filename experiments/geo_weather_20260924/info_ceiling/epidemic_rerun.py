"""Damage on the served population against two epidemic forms on US counts: summary of the September run and of its rerun (RESULTS_LEDGER.md, EXP05).

  python epidemic_rerun.py    -> results/v1/info_ceiling/epidemic_rerun.json

Reads results/exp05_real_dynamics.json (8 storm windows, the registered run: three of its four criteria failed) and results/exp05_g2_sixarm.json
(11 windows, the rerun) with its held-out forecasts. Error: root mean square per held-out fold and seed, differences paired within the 15 units.
Share of the damage flow u (p + e)(1 - p) that the spontaneous rate e supplies: e / (p + e), at the recorded p of the scored hours."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]; RES = ROOT / "results"; OUT = ROOT / "experiments/geo_weather_20260924/results/v1/info_ceiling/epidemic_rerun.json"; H = (1, 6, 24, 48)


def paired(name: str) -> dict:
    rows = json.loads((RES / name).read_text())["rows"]; g = lambda arm, h: np.array([r[f"rmse_h{h}"] for r in sorted((r for r in rows if r["arm"] == arm), key=lambda r: (r["fold"], r["seed"]))]); out = {}  # noqa: E731
    for arm in ("transmission", "transmission_seed", "damped_persistence", "zero"):
        d = {h: (g("susceptible", h), g(arm, h) if len(g(arm, h)) == 15 else np.repeat(g(arm, h), 15 // len(g(arm, h)))) for h in H}
        out[arm] = {str(h): dict(lower_by=float(1 - a.mean() / b.mean()), units_better=int((a < b).sum()), units=len(a), within_one_sd=bool(abs(a.mean() - b.mean()) < b.std(ddof=1))) for h, (a, b) in d.items()}
    e = [r["fitted_seed_eps"] for r in rows if r["arm"] == "transmission_seed"]; out["rate"] = dict(mean=float(np.mean(e)), low=float(min(e)), high=float(max(e))); return out


def main() -> None:
    a, b = paired("exp05_real_dynamics.json"), paired("exp05_g2_sixarm.json"); z = np.load(RES / "oof_transmission_seed.npz"); y = z["y"][z["mask"]]; e = b["rate"]["mean"]; s = e / (y + e)
    b["rate"] |= dict(times_the_mean_state=float(e / y.mean()), scored_hours=int(len(y)), supplies_over_half=float((s > .5).mean()), supplies_over_nine_tenths=float((s > .9).mean()), windows=len(set(z["panel"].tolist())))
    OUT.write_text(json.dumps({"registered run, 8 windows": a, "rerun, 11 windows": b}, indent=1) + "\n")
    for t, d in (("registered", a), ("rerun", b)):
        print(t, {k: v for k, v in d["rate"].items()})
        for arm in ("transmission", "transmission_seed", "damped_persistence", "zero"): print("  %-20s" % arm, {h: ("%.1f%%" % (100 * v["lower_by"]), "%d/%d" % (v["units_better"], v["units"]), v["within_one_sd"]) for h, v in d[arm].items()})


if __name__ == "__main__":
    main()
