"""Hourly weather at the pools of info_ceiling/br_panel.py, from the historical service of Open-Meteo.com (CC BY 4.0; ECMWF IFS and ERA5).

    python -I br_weather.py <year tag> [points]     writes data/interim/aneel/<tag>/weather.npz (pool x variable x hour, local time)
Pools with at least 20 repairs a day; points are the pool positions rounded to one degree. With a number of points: those with the most
repairs, so that the day stays within the free limit of the service; the other pools have no weather."""
import json, ssl, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import certifi, numpy as np

ROOT = Path(__file__).resolve().parents[3]; DATA, RAW = ROOT / "data/interim/aneel", ROOT / "data/raw/br_weather"
VARS = "temperature_2m relative_humidity_2m precipitation wind_speed_10m wind_gusts_10m surface_pressure".split(); CTX = ssl.create_default_context(cafile=certifi.where())


name = lambda y, la, lo: RAW / f"{y}_{la:+.1f}_{lo:+.1f}.npz"


def get(job):
    """one request for up to ten points"""
    y, P = job[0][0], [p for p in job if not name(*p).exists()]
    if not P: return
    u = f"https://archive-api.open-meteo.com/v1/archive?latitude={','.join(str(p[1]) for p in P)}&longitude={','.join(str(p[2]) for p in P)}&start_date={y}-01-01&end_date={y}-12-31&hourly={','.join(VARS)}&timezone=auto"
    for i in range(8):
        try:
            D = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (research script)"}), timeout=240, context=CTX).read()); D = D if isinstance(D, list) else [D]; assert len(D) == len(P)
            for p, d in zip(P, D): np.savez_compressed(name(*p), x=np.array([d["hourly"][v] for v in VARS], np.float32))
            print(len(P), "points", time.strftime("%H:%M:%S"), flush=True); return
        except Exception as e: print("try", i, type(e).__name__, str(e)[:120], getattr(e, "read", lambda: b"")()[:120], flush=True); time.sleep(20 * (i + 1))
    raise SystemExit("weather service does not answer")


if __name__ == "__main__":
    tag = sys.argv[1]; I = json.load(open(DATA / tag / "pools.json")); P = [(int(tag[3:7]), float(round(i["lat"])), float(round(i["lon"]))) if i["repairs"] >= 20 * 365 else None for i in I]; n = {}; [n.__setitem__(p, n.get(p, 0) + i["repairs"]) for p, i in zip(P, I) if p]; Q = sorted(sorted(n, key=lambda p: (-n[p], p))[:int(sys.argv[2]) if len(sys.argv) > 2 else None]); P = [p if p in set(Q) else None for p in P]; RAW.mkdir(parents=True, exist_ok=True); print(len(I), "pools,", len(Q), "points", flush=True)
    with ThreadPoolExecutor(2) as ex: list(ex.map(get, [Q[i:i + 10] for i in range(0, len(Q), 10)]))
    W = {q: np.load(name(*q))["x"] for q in Q}
    e = np.full_like(next(iter(W.values())), np.nan); x = np.stack([W[p] if p else e for p in P]); np.savez(DATA / tag / "weather.npz", x=x, names=np.array(VARS)); print(x.shape, "missing", float(np.isnan(x).mean()))
