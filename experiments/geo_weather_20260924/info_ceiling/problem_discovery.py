"""Where does AsymODE fail, and which data feature explains it? (notes/PROBLEM_DISCOVERY_SCOPE_20261209_ZH.md)
Descriptive diagnostics on panel D: D1 error decomposition of the host, D2 bimodality given the predicted risk,
D3 spatial correlation of the unexplained hits. Public panel D only; no neural training."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import FEAT, OUT, REGIMES, RES, ROOT, load_static
from score_dose import collect


def wavg(v, w):
    return float(np.sum(v * w) / np.sum(w))


def main() -> None:
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, sysv, peak = s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(y)
    P = collect("v1_host_s0", n)[0]
    se = m * (P - y) ** 2
    sse = (w[:, None] * se).sum(1); tot = sse.sum()
    pk_hat = P.max(1)
    yo = np.where(m > 0, y, -1.0); tpk = yo.argmax(1)
    S = peak >= .10
    cat = np.where(S & (pk_hat < .25 * peak), "severe_missed", np.where(S, "severe_partly", np.where(peak >= .02, "moderate", "quiet")))
    out = {"D1": {}, "D2": {}, "D3": {}}
    # D1: shares of weighted SSE
    out["D1"]["share_by_type"] = {c: dict(units=int((cat == c).sum()), sse_share=float(sse[cat == c].sum() / tot)) for c in ("severe_missed", "severe_partly", "moderate", "quiet")}
    # within severe: before onset, rise, after peak
    seg = {"before_onset": 0.0, "rise": 0.0, "after_peak": 0.0}
    for i in np.where(S)[0]:
        thr = .1 * peak[i]; yi = np.where(m[i] > 0, y[i], np.nan)
        below = np.where(~(yi[:tpk[i]] >= thr))[0]; on = below[-1] + 1 if len(below) else 0
        seg["before_onset"] += w[i] * se[i, :on].sum(); seg["rise"] += w[i] * se[i, on:tpk[i] + 1].sum(); seg["after_peak"] += w[i] * se[i, tpk[i] + 1:].sum()
    ssev = sum(seg.values())
    out["D1"]["severe_by_phase"] = {k: float(v / ssev) for k, v in seg.items()}
    # timing and amplitude oracles
    shift_best = np.empty(n); amp_best = np.empty(n)
    for i in range(n):
        best = sse[i]
        for d in range(-6, 7):
            Ps = np.roll(P[i], d)
            if d > 0:
                Ps[:d] = P[i, 0]
            elif d < 0:
                Ps[d:] = P[i, -1]
            best = min(best, w[i] * (m[i] * (Ps - y[i]) ** 2).sum())
        shift_best[i] = best
        den = (m[i] * P[i] ** 2).sum()
        a = max(0.0, (m[i] * P[i] * y[i]).sum() / den) if den > 0 else 0.0
        amp_best[i] = w[i] * (m[i] * (a * P[i] - y[i]) ** 2).sum()
    for name, b in (("timing_shift_6h", shift_best), ("amplitude_scale", amp_best)):
        out["D1"][f"{name}_oracle_sse_reduction"] = {c: float(1 - b[cat == c].sum() / max(sse[cat == c].sum(), 1e-30)) for c in ("severe_missed", "severe_partly", "moderate", "quiet")}
        out["D1"][f"{name}_oracle_sse_reduction"]["all"] = float(1 - b.sum() / tot)
    # D2: bimodality given predicted risk
    ev = np.load(OUT / "event_oof.npz")
    for mod in ("M1", "M5"):
        p = ev[f"{mod}_prob"].astype(float)
        bins = [0, .02, .05, .10, .20, .40, 1.01]; rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            f = (p >= lo) & (p < hi)
            if f.sum() < 20:
                rows.append(dict(bin=[lo, hi], n=int(f.sum()))); continue
            rows.append(dict(bin=[lo, hi], n=int(f.sum()), mean_p=wavg(p[f], w[f]), observed_S=wavg(S[f], w[f]),
                             share_below_1pct=wavg(peak[f] < .01, w[f]), share_1_10=wavg((peak[f] >= .01) & (peak[f] < .10), w[f]), share_ge_10=wavg(S[f], w[f])))
        out["D2"][mod] = rows
        r = S.astype(float) - p
        sysm = pd.Series(r * w).groupby(sysv).sum() / pd.Series(w).groupby(sysv).sum()
        between = np.array([sysm[q] for q in sysv]); within = r - between
        out["D2"][f"{mod}_residual_variance_share_between_systems"] = float(np.average(between ** 2, weights=w) / np.average(r ** 2, weights=w))
    from scipy.stats import spearmanr
    out["D2"]["severe_host_peak_spearman"] = float(spearmanr(pk_hat[S], peak[S]).statistic)
    out["D2"]["severe_host_peak_ratio_median"] = float(np.median(pk_hat[S] / peak[S]))
    out["D2"]["severe_share_host_peak_below_1pct"] = float(np.mean(pk_hat[S] < .01))
    # D3: spatial correlation of residuals within systems
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    fips = z["fips"].astype(str)
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])
    p5 = ev["M5_prob"].astype(float); rS = S.astype(float) - p5
    lp_obs = np.log(np.clip(peak, 0, None) + 1e-3); rL = lp_obs - ev["M5_peak"].astype(float)
    edges = [0, 50, 100, 200, 400, 1e9]
    rng = np.random.default_rng(20261209)
    acc = {k: {"real": np.zeros((len(edges) - 1, 3)), "null": np.zeros((len(edges) - 1, 3))} for k in ("severe", "logpeak")}

    def addpairs(store, r, ii, dmat, iu):
        rr = r[ii][:, None] * r[ii][None, :]
        for b in range(len(edges) - 1):
            sel = (dmat[iu] >= edges[b]) & (dmat[iu] < edges[b + 1])
            store[b, 0] += rr[iu][sel].sum(); store[b, 1] += sel.sum()
    for q in np.unique(sysv):
        ii = np.where(sysv == q)[0]
        if len(ii) < 5:
            continue
        d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[ii][:, None] - la[ii][None, :]) / 2) ** 2 + np.cos(la[ii][:, None]) * np.cos(la[ii][None, :]) * np.sin((lo[ii][:, None] - lo[ii][None, :]) / 2) ** 2))
        iu = np.triu_indices(len(ii), 1)
        for key, r in (("severe", rS), ("logpeak", rL)):
            rc = r - r[ii].mean() if False else r
            addpairs(acc[key]["real"], rc, ii, d, iu)
            for _ in range(10):
                rp = rc.copy(); rp[ii] = rc[ii][rng.permutation(len(ii))]
                addpairs(acc[key]["null"], rp, ii, d, iu)
    for key, r in (("severe", rS), ("logpeak", rL)):
        var = float(np.mean(r ** 2))
        out["D3"][key] = {f"{int(edges[b])}-{int(edges[b + 1]) if edges[b + 1] < 1e8 else 'inf'}km": dict(pairs=int(acc[key]["real"][b, 1]),
                          corr=float(acc[key]["real"][b, 0] / max(acc[key]["real"][b, 1], 1) / var),
                          null_corr=float(acc[key]["null"][b, 0] / max(acc[key]["null"][b, 1], 1) / var)) for b in range(len(edges) - 1)}
    (RES / "problem_discovery.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:6000])



def d3c_d4() -> None:
    """D3c: within-system-centred residual correlograms. D4: does a neighbourhood already hit announce a severe outage in
    a county not yet out, within 48 h of an origin at forecast hour 24, 48 or 72?"""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from geo_evidence import cluster_draws, fold_of_unit
    from probe import BOOT_SEED, EVENT_PARAMS, EVENT_ROUNDS
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    reg, fam, sysv, peak = s["regime"].astype(str), s["family"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(y); S = peak >= .10
    ev = np.load(OUT / "event_oof.npz")
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    fips = z["fips"].astype(str)
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])
    rS = S.astype(float) - ev["M5_prob"].astype(float)
    rL = np.log(np.clip(peak, 0, None) + 1e-3) - ev["M5_peak"].astype(float)
    edges = [0, 50, 100, 200, 400, 1e9]; rng = np.random.default_rng(20261209)
    out = {"D3c": {}, "D4": {}}
    for key, r in (("severe", rS), ("logpeak", rL)):
        rc = r.copy()
        for q in np.unique(sysv):
            ii = np.where(sysv == q)[0]; rc[ii] = r[ii] - np.average(r[ii], weights=w[ii])
        var = float(np.mean(rc ** 2)); real = np.zeros((len(edges) - 1, 2)); null = np.zeros((len(edges) - 1, 2))
        for q in np.unique(sysv):
            ii = np.where(sysv == q)[0]
            if len(ii) < 5:
                continue
            d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[ii][:, None] - la[ii][None, :]) / 2) ** 2 + np.cos(la[ii][:, None]) * np.cos(la[ii][None, :]) * np.sin((lo[ii][:, None] - lo[ii][None, :]) / 2) ** 2))
            iu = np.triu_indices(len(ii), 1); dd = d[iu]
            for store, rr_src in ((real, [rc[ii]]), (null, [rc[ii][rng.permutation(len(ii))] for _ in range(10)])):
                for rv in rr_src:
                    prod = (rv[:, None] * rv[None, :])[iu]
                    for b in range(len(edges) - 1):
                        sel = (dd >= edges[b]) & (dd < edges[b + 1]); store[b, 0] += prod[sel].sum(); store[b, 1] += sel.sum()
        out["D3c"][key] = {f"{int(edges[b])}-{int(edges[b + 1]) if edges[b + 1] < 1e8 else 'inf'}km": dict(corr=float(real[b, 0] / max(real[b, 1], 1) / var), null_corr=float(null[b, 0] / max(null[b, 1], 1) / var), pairs=int(real[b, 1])) for b in range(len(edges) - 1)}
    # D4
    names = list(z["damage_features"].astype(str)); xu = z["xu"][:, 72:, :].astype(np.float32)
    r = np.load(OUT / "regional_burden_multi.npz")
    b50 = r["out_ex_50"][:, 24:] / np.maximum(r["base_ex_50"], 1.0)[:, None]
    b150 = (r["out_ex_150"][:, 24:] - r["out_ex_50"][:, 24:]) / np.maximum(r["base_ex_150"] - r["base_ex_50"], 1.0)[:, None]
    fold = fold_of_unit(n); H = 48; rows = []
    for t0 in (24, 48, 72):
        ok = (m[:, t0 - 1] > 0) & (y[:, t0 - 1] < .01) & (m[:, t0:t0 + H].sum(1) >= H // 2)
        ii = np.where(ok)[0]
        sev = (np.where(m[ii, t0:t0 + H] > 0, y[ii, t0:t0 + H], 0).max(1) >= .10).astype(np.float32)
        def col(nm, fn):
            return fn(xu[ii, t0:t0 + H, names.index(nm)], 1)
        A = np.column_stack([col("gust", np.max), col("gust_excess_energy", np.sum), col("wet_wind", np.sum), col("precip", np.sum), col("snowfall", np.sum),
                             col("t2m_c", np.min), xu[ii, t0, names.index("gust_excess_energy_sum72")], xu[ii, t0, names.index("wet_wind_sum72")], np.full(len(ii), t0, np.float32)])
        nb = np.column_stack([b50[ii, t0 - 1], b150[ii, t0 - 1]]).astype(np.float32)
        nbp = nb.copy()
        for q in np.unique(sysv[ii]):
            j = np.where(sysv[ii] == q)[0]; nbp[j] = nb[j][rng.permutation(len(j))]
        rows.append((ii, sev, A, nb, nbp))
    ii = np.concatenate([q[0] for q in rows]); yv = np.concatenate([q[1] for q in rows]); A = np.concatenate([q[2] for q in rows])
    nb = np.concatenate([q[3] for q in rows]); nbp = np.concatenate([q[4] for q in rows]); ws = w[ii]; f = fold[ii]
    params = dict(EVENT_PARAMS, objective="binary", min_data_in_leaf=100); preds = {}
    for name, X in (("A", A), ("B", np.column_stack([A, nb])), ("Bp", np.column_stack([A, nbp]))):
        P = np.empty(len(ii))
        for k in range(1, 6):
            P[f == k] = lgb.train(params, lgb.Dataset(X[f != k], yv[f != k], weight=ws[f != k]), EVENT_ROUNDS).predict(X[f == k])
        preds[name] = np.clip(P, 1e-6, 1 - 1e-6)
    keys = sorted(set(zip(reg[ii], fam[ii]))); gid = {kk: q for q, kk in enumerate(keys)}
    g = np.array([gid[kk] for kk in zip(reg[ii], fam[ii])]); members = [np.where(g == q)[0] for q in range(len(keys))]
    draws = [np.concatenate([members[q] for q in d]) for d in cluster_draws(keys, np.random.default_rng(BOOT_SEED))]
    ll = lambda P, j: float(-np.average(yv[j] * np.log(P[j]) + (1 - yv[j]) * np.log(1 - P[j]), weights=ws[j]))  # noqa: E731
    br = lambda P, j: float(np.average((P[j] - yv[j]) ** 2, weights=ws[j]))  # noqa: E731
    al = np.arange(len(ii))
    out["D4"] = dict(rows=int(len(ii)), severe_onsets=int(yv.sum()), rate=float(np.average(yv, weights=ws)),
                     metrics={k: dict(logloss=ll(P, al), brier=br(P, al), auc=float(roc_auc_score(yv, P, sample_weight=ws))) for k, P in preds.items()}, differences={})
    for a, b in (("B", "A"), ("B", "Bp"), ("Bp", "A")):
        bs = [1 - ll(preds[a], j) / ll(preds[b], j) for j in draws]; bb = [1 - br(preds[a], j) / br(preds[b], j) for j in draws]
        out["D4"]["differences"][f"{a} vs {b}"] = dict(logloss=dict(point=1 - ll(preds[a], al) / ll(preds[b], al), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]),
                                                      brier=dict(point=1 - br(preds[a], al) / br(preds[b], al), ci95=[float(np.quantile(bb, .025)), float(np.quantile(bb, .975))]))
    (RES / "problem_discovery_d3c_d4.json").write_text(json.dumps(out, indent=1) + "\n")
    for key, v in out["D3c"].items():
        print("D3c", key, {b: f"{x['corr']:+.3f} (null {x['null_corr']:+.3f})" for b, x in v.items()})
    print("D4 rows", out["D4"]["rows"], "severe onsets", out["D4"]["severe_onsets"], "rate", round(out["D4"]["rate"], 4))
    print("   metrics", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out["D4"]["metrics"].items()})
    for k, v in out["D4"]["differences"].items():
        print(f"   {k}: logloss {100 * v['logloss']['point']:+.2f}% [{100 * v['logloss']['ci95'][0]:+.2f}, {100 * v['logloss']['ci95'][1]:+.2f}] | brier {100 * v['brier']['point']:+.2f}% [{100 * v['brier']['ci95'][0]:+.2f}, {100 * v['brier']['ci95'][1]:+.2f}]")


if __name__ == "__main__":
    import sys
    {"main": main, "d3c_d4": d3c_d4}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
