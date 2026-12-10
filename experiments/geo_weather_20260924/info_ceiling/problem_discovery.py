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


if __name__ == "__main__":
    main()
