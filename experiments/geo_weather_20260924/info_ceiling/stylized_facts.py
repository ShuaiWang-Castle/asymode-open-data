"""Stylized facts on panel D for the IJDS manuscript (notes/STYLIZED_FACTS_SCOPE_20261209_ZH.md).
  python stylized_facts.py s1s2   lags between the weather peak and the outage peak; rise and restoration times
  python stylized_facts.py s3     is new damage local? onset of counties not yet out vs own weather and neighbours' outages
Public panel D only; no neural training."""
from __future__ import annotations

import json
import sys

import numpy as np

from geo_evidence import cluster_draws, fold_of_unit
from probe import BOOT_SEED, EVENT_PARAMS, EVENT_ROUNDS, FEAT, OUT, REGIMES, RES, load_static

BINS = [(.05, .10), (.10, .25), (.25, 1.01)]


def wq(v, ww, q=.5):
    v, ww = np.asarray(v, float), np.asarray(ww, float)
    ok = np.isfinite(v)
    v, ww = v[ok], ww[ok]
    if len(v) == 0:
        return float("nan")
    o = np.argsort(v); c = np.cumsum(ww[o]) / ww.sum()
    return float(v[o][min(np.searchsorted(c, q), len(v) - 1)])


def s1s2() -> None:
    z = np.load(FEAT, allow_pickle=False); s = load_static()
    yf, of = z["y_full"].astype(float), z["obs_full"].astype(bool)
    names = list(z["damage_features"].astype(str)); gust = z["xu"][:, :, names.index("gust")].astype(float)
    reg, sysv, w, cust = s["regime"].astype(str), s["system"].astype(str), s["w"].astype(float), z["cust"].astype(float)
    y = np.where(of, yf, np.nan); n = len(y)
    pk = np.nanmax(np.where(of, yf, -1), 1); tpk = np.nanargmax(np.where(of, yf, -1), 1)
    out = {"county": {}, "system": {}, "asymmetry": {}}
    # S1 county level
    sel = (pk >= .05) & (tpk >= 12)
    lag = np.full(n, np.nan)
    for i in np.where(sel)[0]:
        a = max(0, tpk[i] - 96); lag[i] = tpk[i] - (a + int(np.argmax(gust[i, a:tpk[i] + 1])))
    for r in REGIMES:
        f = sel & (reg == r)
        out["county"][r] = dict(n=int(f.sum()), lag_median=wq(lag[f], w[f]), lag_q25=wq(lag[f], w[f], .25), lag_q75=wq(lag[f], w[f], .75))
    # S1 system level: design-weighted customers out vs system-mean gust
    sys_rows = []
    for q in np.unique(sysv):
        ii = np.where(sysv == q)[0]
        tot = np.nansum(np.where(of[ii], yf[ii], 0) * (w[ii] * cust[ii])[:, None], 0)
        g = gust[ii].mean(0)
        if tot.max() <= 0:
            continue
        sys_rows.append((reg[ii][0], int(np.argmax(tot)) - int(np.argmax(g)), q))
    for r in REGIMES:
        l = np.array([x[1] for x in sys_rows if x[0] == r], float)
        out["system"][r] = dict(n=int(len(l)), lag_median=float(np.median(l)) if len(l) else None, lag_q25=float(np.quantile(l, .25)) if len(l) else None, lag_q75=float(np.quantile(l, .75)) if len(l) else None)
    # S2 rise vs restoration
    rise, rest, cens = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    sel2 = (pk >= .05) & (tpk >= 6) & (tpk <= 215 - 6)
    for i in np.where(sel2)[0]:
        thr = .1 * pk[i]; yi = np.where(of[i], yf[i], np.nan)
        before = np.where(~(yi[:tpk[i]] >= thr))[0]           # hours below 10% of the peak before the peak (NaN counts as below)
        rise[i] = tpk[i] - (before[-1] + 1 if len(before) else 0)
        after = np.where(yi[tpk[i] + 1:] <= thr)[0]
        if len(after):
            rest[i] = after[0] + 1
        else:
            cens[i] = True; rest[i] = 215 - tpk[i]
    for r in REGIMES:
        row = {}
        for lo, hi in BINS:
            f = sel2 & (reg == r) & (pk >= lo) & (pk < hi)
            if f.sum() < 8:
                row[f"{lo}-{hi}"] = dict(n=int(f.sum())); continue
            row[f"{lo}-{hi}"] = dict(n=int(f.sum()), rise_median=wq(rise[f], w[f]), restore_median=wq(rest[f], w[f]),
                                     restore_censored_share=float(np.average(cens[f], weights=w[f])))
        f = sel2 & (reg == r)
        row["all"] = dict(n=int(f.sum()), rise_median=wq(rise[f], w[f]), restore_median=wq(rest[f], w[f]), restore_censored_share=float(np.average(cens[f], weights=w[f])) if f.any() else None)
        out["asymmetry"][r] = row
    f = sel2
    out["asymmetry"]["pooled"] = dict(n=int(f.sum()), rise_median=wq(rise[f], w[f]), restore_median=wq(rest[f], w[f]), restore_censored_share=float(np.average(cens[f], weights=w[f])))
    (RES / "stylized_s1s2.json").write_text(json.dumps(out, indent=1) + "\n")
    print("S1 county lag (h, weighted median [q25, q75]):", {r: f"{v['lag_median']:.0f} [{v['lag_q25']:.0f}, {v['lag_q75']:.0f}] n={v['n']}" for r, v in out["county"].items()})
    print("S1 system lag (h):", {r: (f"{v['lag_median']:.0f} [{v['lag_q25']:.0f}, {v['lag_q75']:.0f}] n={v['n']}" if v["n"] else "-") for r, v in out["system"].items()})
    for r, row in out["asymmetry"].items():
        if r == "pooled":
            print(f"S2 pooled: n {row['n']} rise {row['rise_median']:.0f} h, restore {row['restore_median']:.0f} h, censored {100 * row['restore_censored_share']:.0f}%")
            continue
        print(f"S2 {r:14s}", " | ".join(f"{k}: n {v['n']}" + (f" rise {v['rise_median']:.0f} h restore {v['restore_median']:.0f} h cens {100 * v['restore_censored_share']:.0f}%" if "rise_median" in v else "") for k, v in row.items()))


def s3() -> None:
    import lightgbm as lgb
    z = np.load(FEAT, allow_pickle=False); s = load_static()
    y, m = s["y"].astype(float), s["m"].astype(float)
    names = list(z["damage_features"].astype(str)); xu = z["xu"][:, 72:, :].astype(np.float32)
    reg, fam, sysv, w = s["regime"].astype(str), s["family"].astype(str), s["system"].astype(str), s["w"].astype(float)
    r = np.load(OUT / "regional_burden_multi.npz")
    b50 = r["out_ex_50"][:, 24:] / np.maximum(r["base_ex_50"], 1.0)[:, None]
    b150 = (r["out_ex_150"][:, 24:] - r["out_ex_50"][:, 24:]) / np.maximum(r["base_ex_150"] - r["base_ex_50"], 1.0)[:, None]
    n = len(y); fold = fold_of_unit(n); H = 12
    rows = []
    for t in range(0, 144 - H, 3):
        ok = (m[:, t] > 0) & (y[:, t] < .005) & (m[:, t + 1:t + H + 1].sum(1) >= H // 2)
        ii = np.where(ok)[0]
        if not len(ii):
            continue
        onset = (np.where(m[ii, t + 1:t + H + 1] > 0, y[ii, t + 1:t + H + 1], 0).max(1) >= .05).astype(np.float32)
        def col(nm, fn, a, b):
            return fn(xu[ii, a:b, names.index(nm)], 1)
        own = np.column_stack([xu[ii, t, names.index("gust")], col("gust", np.max, t, t + H + 1), col("gust_excess_energy", np.sum, t, t + H + 1),
                               col("wet_wind", np.sum, t, t + H + 1), col("precip", np.sum, t, t + H + 1), col("snowfall", np.sum, t, t + H + 1),
                               col("t2m_c", np.min, t, t + H + 1), xu[ii, t, names.index("gust_excess_energy_sum72")], xu[ii, t, names.index("wet_wind_sum72")],
                               np.full(len(ii), t, np.float32)])
        rows.append((ii, onset, own, b50[ii, t], b150[ii, t]))
    ii = np.concatenate([q[0] for q in rows]); yv = np.concatenate([q[1] for q in rows]); A = np.concatenate([q[2] for q in rows])
    nb = np.column_stack([np.concatenate([q[3] for q in rows]), np.concatenate([q[4] for q in rows])]).astype(np.float32)
    rng = np.random.default_rng(BOOT_SEED + 7); nbp = nb.copy()
    key = np.array([f"{sysv[i]}" for i in ii])
    for q in np.unique(key):
        j = np.where(key == q)[0]; nbp[j] = nb[j][rng.permutation(len(j))]
    ws = w[ii]; f = fold[ii]
    params = dict(EVENT_PARAMS, objective="binary", min_data_in_leaf=200)
    preds = {}
    for name, X in (("A_own_weather", A), ("B_plus_neighbours", np.column_stack([A, nb])), ("Bp_permuted_within_storm", np.column_stack([A, nbp]))):
        P = np.empty(len(ii))
        for k in range(1, 6):
            P[f == k] = lgb.train(params, lgb.Dataset(X[f != k], yv[f != k], weight=ws[f != k]), EVENT_ROUNDS).predict(X[f == k])
        preds[name] = np.clip(P, 1e-6, 1 - 1e-6)
    keys = sorted(set(zip(reg[ii], fam[ii]))); gid = {kk: q for q, kk in enumerate(keys)}
    g = np.array([gid[kk] for kk in zip(reg[ii], fam[ii])]); members = [np.where(g == q)[0] for q in range(len(keys))]
    draws = [np.concatenate([members[q] for q in d]) for d in cluster_draws(keys, np.random.default_rng(BOOT_SEED))]
    ll = lambda P, j: float(-np.average(yv[j] * np.log(P[j]) + (1 - yv[j]) * np.log(1 - P[j]), weights=ws[j]))  # noqa: E731
    br = lambda P, j: float(np.average((P[j] - yv[j]) ** 2, weights=ws[j]))  # noqa: E731
    from sklearn.metrics import roc_auc_score
    al = np.arange(len(ii))
    out = dict(rows=int(len(ii)), onset_rate=float(np.average(yv, weights=ws)), onsets=int(yv.sum()), metrics={}, differences={})
    for k, P in preds.items():
        out["metrics"][k] = dict(logloss=ll(P, al), brier=br(P, al), auc=float(roc_auc_score(yv, P, sample_weight=ws)))
    for a, b in (("B_plus_neighbours", "A_own_weather"), ("B_plus_neighbours", "Bp_permuted_within_storm"), ("Bp_permuted_within_storm", "A_own_weather")):
        bs = [1 - ll(preds[a], j) / ll(preds[b], j) for j in draws]
        bb = [1 - br(preds[a], j) / br(preds[b], j) for j in draws]
        out["differences"][f"{a} vs {b}"] = dict(logloss=dict(point=1 - ll(preds[a], al) / ll(preds[b], al), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]),
                                                 brier=dict(point=1 - br(preds[a], al) / br(preds[b], al), ci95=[float(np.quantile(bb, .025)), float(np.quantile(bb, .975))]))
    # descriptive table: onset rate by own future max gust and neighbours' outage (0-50 km)
    gb = [0, 10, 15, 20, 1e9]; nbins = [-1, .005, .02, .05, 1.1]
    tab = []
    for i in range(len(gb) - 1):
        row = []
        for j in range(len(nbins) - 1):
            sel = (A[:, 1] >= gb[i]) & (A[:, 1] < gb[i + 1]) & (nb[:, 0] > nbins[j]) & (nb[:, 0] <= nbins[j + 1])
            row.append(dict(n=int(sel.sum()), onset_rate=float(np.average(yv[sel], weights=ws[sel])) if sel.sum() >= 50 else None))
        tab.append(row)
    out["onset_table"] = dict(gust_bins_ms=gb[:-1], neighbour_bins=nbins[1:], rows=tab)
    (RES / "stylized_s3.json").write_text(json.dumps(out, indent=1) + "\n")
    print("S3 rows", out["rows"], "onsets", out["onsets"], "weighted onset rate", round(out["onset_rate"], 4))
    print("   metrics", {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in out["metrics"].items()})
    for k, v in out["differences"].items():
        print(f"   {k}: logloss {100 * v['logloss']['point']:+.2f}% [{100 * v['logloss']['ci95'][0]:+.2f}, {100 * v['logloss']['ci95'][1]:+.2f}] | brier {100 * v['brier']['point']:+.2f}% [{100 * v['brier']['ci95'][0]:+.2f}, {100 * v['brier']['ci95'][1]:+.2f}]")
    print("   onset rate by own max gust next 12 h (rows, m/s) x neighbours' outage 0-50 km at t (cols):")
    for i, row in enumerate(tab):
        print(f"     gust >= {gb[i]:>4}: " + " | ".join(f"n {c['n']:6d} rate {c['onset_rate']:.4f}" if c["onset_rate"] is not None else f"n {c['n']:6d}   -   " for c in row))


if __name__ == "__main__":
    {"s1s2": s1s2, "s3": s3}[sys.argv[1]]()
