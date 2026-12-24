"""The two flows of UK faults against the backlog, in classes (for a figure; the registered slopes are in tf3_blind.py). All four years, 2021-22 to
2024-25, run after the locked year had been read. Same rows, controls and definitions as Q1 and S1 of tf3_blind.py, with classes for the slope.

    python ukpn_curves.py      writes results/v1/info_ceiling/ukpn_curves.json"""
import json

import numpy as np
import pandas as pd

import tf3_blind as Q
from probe import RES
from tf2_ukpn import AGE_BINS, AGEING, DEV, LOCK, WEATHER, load, ppml

REPAIR, NEW = (1.5, 3, 6, 12, 30), (.75, 1.25, 1.75, 2.5, 4)


def main():
    S = json.loads(Q.SPEC.read_text()); j, _ = load(tuple(DEV) + tuple(LOCK)); cause = j.cause.to_numpy(str); mei = j.mei.astype(str); hit = mei.isin(S["storm_hit"]).to_numpy(); o = np.isin(cause, list(AGEING)); B = Q.backlog(j, hit, S["areas"]); T, usual = B["T"], np.array(S["usual"])[:, None]; X = B["open"] / usual; ep = Q.periods(X >= 2)
    ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour); clock = np.asarray((ts.month - 1) // 3 * 48 + hod + 24 * (ts.dayofweek >= 5)); size = np.digitize(j.n.to_numpy(float), [2, 21, 201]); site = pd.factorize(j.xy)[0]; R = dict(years="2021-22 to 2024-25", faults=int(len(j)))
    ci = lambda f, i: [float(np.exp(v)) for v in (f["b"][i], f["b"][i] - 1.96 * f["se"][i], f["b"][i] + 1.96 * f["se"][i])]
    # repairs: hourly chance of being finished, non-weather faults on storm-hit equipment, every hour; classes of the area's other open faults
    i, t, k, y = Q.rows(B, np.flatnonzero(hit & o)); g = np.digitize(k + 1, AGE_BINS); code = {v: q for q, v in enumerate(S["storm_hit"])}; cd = mei.map(code).fillna(-1).to_numpy().astype(int)[i]; C = [g == v for v in range(2, len(AGE_BINS) + 1)] + [cd == v for v in range(1, len(code))] + [size[i] == v for v in (1, 2, 3)]; C = [c.astype(float) for c in C if 20 < c.sum() < len(c) - 20]
    x = np.maximum(B["open"][B["a"][i], t] - 1, 0) / usual[B["a"][i], 0]; b = np.digitize(x, REPAIR); wk = t // 168; f = ppml(y, np.column_stack([(b == v).astype(float) for v in range(1, len(REPAIR) + 1)] + C), site[i], clock[t], wk); at = [float(np.exp(np.log(np.maximum(x[b == v], .5)).mean())) for v in range(len(REPAIR) + 1)]
    R["repair"] = [dict(load=at[0], rate=[1.0, 1.0, 1.0], repairs=float(y[b == 0].sum()))] + [dict(load=at[v], rate=ci(f, v - 1), repairs=float(y[b == v].sum())) for v in range(1, len(REPAIR) + 1)]
    # new faults the weather did not cause, area and hour, hours without a weather fault within three hours; classes of open faults over 3 h old
    w = np.isin(cause, list(WEATHER)); ent = np.floor(B["s"]).astype(int); st = ent + 1; en = np.maximum(np.minimum(np.ceil(B["e"]).astype(int), st + Q.LAST), st + 3); d = np.zeros((3, T + 200)); m = np.ceil(B["e"]).astype(int) > st; np.add.at(d, (B["a"][m], st[m] + 3), 1); np.add.at(d, (B["a"][m], en[m]), -1); old = np.cumsum(d, 1)[:, :T]
    N, W = np.zeros((3, T)), np.zeros((3, T)); m = o & (ent < T); np.add.at(N, (B["a"][m], ent[m]), 1); m = w & (ent < T); np.add.at(W, (B["a"][m], ent[m]), 1); cs = np.cumsum(np.pad(W, ((0, 0), (1, 0))), 1); u = np.arange(T); near = cs[:, np.clip(u + 4, 0, T)] - cs[:, np.clip(u - 3, 0, T)]
    rel = old / np.maximum(np.median(old, 1), 1)[:, None]; mon = np.asarray((ts.year - 2021) * 12 + ts.month); A, H = np.nonzero(near == 0); z = rel[A, H]; b = np.digitize(z, NEW); ref = 1; ks = [v for v in range(len(NEW) + 1) if v != ref]; f = ppml(N[A, H], np.column_stack([(b == v).astype(float) for v in ks]), np.unique(A * 100 + mon[H], return_inverse=True)[1], H, H // 168)
    R["new"] = sorted([dict(load=float(np.exp(np.log(np.maximum(z[b == v], .25)).mean())), rate=[1.0] * 3 if v == ref else ci(f, ks.index(v)), new=float(N[A, H][b == v].sum()), hours=int((b == v).sum())) for v in range(len(NEW) + 1)], key=lambda q: q["load"])
    (RES / "ukpn_curves.json").write_text(json.dumps(R, indent=1) + "\n"); [print(k, [(round(q["load"], 2), [round(v, 2) for v in q["rate"]], q.get("repairs", q.get("new"))) for q in R[k]]) for k in ("repair", "new")]


if __name__ == "__main__":
    main()
