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



def _bvn(h, k, rho):
    """Bivariate standard normal CDF P(X<=h, Y<=k) with correlation rho, via Owen's T (vectorised)."""
    from scipy.special import ndtr, owens_t
    h = np.where(np.abs(h) < 1e-9, 1e-9, h); k = np.where(np.abs(k) < 1e-9, 1e-9, k)
    sq = np.sqrt(1 - rho ** 2)
    beta = np.where(h * k > 0, 0.0, 0.5)
    return 0.5 * ndtr(h) + 0.5 * ndtr(k) - owens_t(h, (k - rho * h) / (h * sq)) - owens_t(k, (h - rho * k) / (k * sq)) - beta


def d5() -> None:
    """D5a residual field of the host, D5b persistence across events, D5c regional-count calibration (independent vs copula)."""
    from scipy.optimize import minimize
    from scipy.special import expit, logit, ndtri
    from scipy.stats import kstest, multivariate_normal
    from sklearn.linear_model import LogisticRegression
    from geo_evidence import fold_of_unit
    s = load_static(); z = np.load(FEAT, allow_pickle=False)
    w, reg, sysv, peak = s["w"].astype(float), s["regime"].astype(str), s["system"].astype(str), s["peak"].astype(float)
    n = len(peak); S = peak >= .10; cust = z["cust"].astype(float)
    fips = z["fips"].astype(str); fold = fold_of_unit(n)
    assert all(len(np.unique(fold[sysv == q])) == 1 for q in np.unique(sysv)), "systems must be nested in folds"
    gz = pd.read_csv(ROOT / "data" / "raw" / "census" / "2020_Gaz_counties_national.txt", sep="\t", dtype={"GEOID": str}, encoding="latin-1")
    gz.columns = [c.strip() for c in gz.columns]
    pos = {g.zfill(5): (a, b) for g, a, b in zip(gz.GEOID, gz.INTPTLAT, gz.INTPTLONG)}
    la = np.radians([pos[f][0] for f in fips]); lo = np.radians([pos[f][1] for f in fips])

    def hav(a, b):
        return 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la[a][:, None] - la[b][None, :]) / 2) ** 2 + np.cos(la[a][:, None]) * np.cos(la[b][None, :]) * np.sin((lo[a][:, None] - lo[b][None, :]) / 2) ** 2))
    systems = np.unique(sysv); idx = {q: np.where(sysv == q)[0] for q in systems}; Dm = {q: hav(idx[q], idx[q]) for q in systems}
    sys_reg = {q: reg[idx[q][0]] for q in systems}
    # sanity check of the bivariate normal CDF
    rr = np.random.default_rng(0); hh, kk, ro = rr.normal(size=5), rr.normal(size=5), rr.uniform(-.9, .9, 5)
    ref = np.array([multivariate_normal(cov=[[1, r_], [r_, 1]]).cdf([a_, b_]) for a_, b_, r_ in zip(hh, kk, ro)])
    assert np.allclose(_bvn(hh, kk, ro), ref, atol=1e-5), (_bvn(hh, kk, ro), ref)
    P = collect("v1_host_s0", n)[0]
    score = {"host": np.log(np.clip(P.max(1), 0, None) + 1e-3),
             "M5": logit(np.clip(np.load(OUT / "event_oof.npz")["M5_prob"].astype(float), 1e-6, 1 - 1e-6))}

    def crossfit(sc):
        p = np.empty(n)
        for k in range(1, 6):
            tr = fold != k
            lr = LogisticRegression(C=1e6).fit(sc[tr, None], S[tr])
            p[fold == k] = lr.predict_proba(sc[fold == k, None])[:, 1]
        return np.clip(p, 1e-5, 1 - 1e-5)
    pcal = {k: crossfit(v) for k, v in score.items()}

    def centred(r):
        rc = r.copy()
        for q in systems:
            ii = idx[q]; rc[ii] = r[ii] - np.average(r[ii], weights=w[ii])
        return rc
    out = {"D5a": {}, "D5b": {}, "D5c": {}}
    # ---------------- D5a
    edges = np.array([0, 25, 50, 75, 100, 150, 200, 300, 400.]); nb = len(edges) - 1
    rng = np.random.default_rng(20261209)

    def band_sums(rc):
        SP, CNT, SD = np.zeros((len(systems), nb)), np.zeros((len(systems), nb)), np.zeros((len(systems), nb))
        SS, NN = np.zeros(len(systems)), np.zeros(len(systems))
        for si, q in enumerate(systems):
            ii = idx[q]; iu = np.triu_indices(len(ii), 1); d = Dm[q][iu]
            prod = (rc[ii][:, None] * rc[ii][None, :])[iu]; b = np.digitize(d, edges) - 1; ok = (b >= 0) & (b < nb)
            SP[si] = np.bincount(b[ok], prod[ok], nb); CNT[si] = np.bincount(b[ok], minlength=nb); SD[si] = np.bincount(b[ok], d[ok], nb)
            SS[si] = (rc[ii] ** 2).sum(); NN[si] = len(ii)
        return SP, CNT, SD, SS, NN

    def expfit(corr, cnt, dmean):
        ok = cnt > 0
        f = lambda th: float(np.sum(cnt[ok] * (corr[ok] - expit(th[0]) * np.exp(-dmean[ok] / np.exp(th[1]))) ** 2))  # noqa: E731
        th = min((minimize(f, [a, b], method="Nelder-Mead") for a in (-2, 0) for b in (np.log(30), np.log(150))), key=lambda r_: r_.fun).x
        return float(expit(th[0])), float(np.exp(th[1]))
    by_reg_sys = {}
    for si, q in enumerate(systems):
        by_reg_sys.setdefault(sys_reg[q], []).append(si)
    resid = {"logpeak": centred(np.log(np.clip(peak, 0, None) + 1e-3) - score["host"]), "severe": centred(S.astype(float) - pcal["host"])}
    for key, rc in resid.items():
        SP, CNT, SD, SS, NN = band_sums(rc)
        corr = SP.sum(0) / CNT.sum(0) / (SS.sum() / NN.sum()); dmean = SD.sum(0) / CNT.sum(0)
        bs = []
        for _ in range(2000):
            sel = np.concatenate([rng.choice(v, len(v)) for v in by_reg_sys.values()])
            bs.append(SP[sel].sum(0) / np.maximum(CNT[sel].sum(0), 1) / (SS[sel].sum() / NN[sel].sum()))
        bs = np.array(bs); c, ell = expfit(corr, CNT.sum(0), dmean)
        cb = [expfit(b_, CNT.sum(0), dmean) for b_ in bs[:300]]
        out["D5a"][key] = dict(bands={f"{int(edges[b])}-{int(edges[b + 1])}km": dict(corr=float(corr[b]), ci95=[float(np.quantile(bs[:, b], .025)), float(np.quantile(bs[:, b], .975))], pairs=int(CNT.sum(0)[b]), mean_km=float(dmean[b])) for b in range(nb)},
                               exp_fit=dict(c=c, range_km=ell, c_ci95=[float(np.quantile([x[0] for x in cb], .025)), float(np.quantile([x[0] for x in cb], .975))], range_ci95=[float(np.quantile([x[1] for x in cb], .025)), float(np.quantile([x[1] for x in cb], .975))]),
                               by_regime={})
        for rg, sis in by_reg_sys.items():
            sis = np.array(sis); cr = SP[sis].sum(0) / np.maximum(CNT[sis].sum(0), 1) / (SS[sis].sum() / NN[sis].sum())
            c_, l_ = expfit(cr, CNT[sis].sum(0), SD[sis].sum(0) / np.maximum(CNT[sis].sum(0), 1))
            out["D5a"][key]["by_regime"][rg] = dict(systems=int(len(sis)), corr_0_50=float(SP[sis][:, :2].sum() / max(CNT[sis][:, :2].sum(), 1) / (SS[sis].sum() / NN[sis].sum())), c=c_, range_km=l_)
    # ---------------- D5b (log-peak residual of the host)
    rc = resid["logpeak"]; var = float(np.mean(rc ** 2))
    cty = np.unique(fips); cid = {f: j for j, f in enumerate(cty)}; units_of = [[] for _ in cty]
    for i, f in enumerate(fips):
        units_of[cid[f]].append(i)
    first = np.array([u[0] for u in units_of]); Dc = hav(first, first)
    same = [(i, j) for u in units_of for a, i in enumerate(u) for j in u[a + 1:] if sysv[i] != sysv[j]]
    si_, sj_ = np.array([p_[0] for p_ in same]), np.array([p_[1] for p_ in same])
    a_, b_ = np.where((Dc < 50) & (Dc > 0)); keep = a_ < b_; a_, b_ = a_[keep], b_[keep]
    cross, within = [], []
    for ca, cb_ in zip(a_, b_):
        for i in units_of[ca]:
            for j in units_of[cb_]:
                (within if sysv[i] == sysv[j] else cross).append((i, j))
    def corr_pairs(pairs, boot_key):
        pi_, pj_ = np.array([p_[0] for p_ in pairs]), np.array([p_[1] for p_ in pairs]); prod = rc[pi_] * rc[pj_]
        g = np.array([cid[fips[i]] for i in pi_]); grp = pd.Series(np.arange(len(g))).groupby(g).apply(np.array).tolist()
        bs = []
        for _ in range(2000):
            sel = np.concatenate([grp[t] for t in rng.integers(0, len(grp), len(grp))])
            bs.append(prod[sel].mean() / var)
        return dict(pairs=int(len(prod)), corr=float(prod.mean() / var), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], resampled=boot_key)
    out["D5b"] = dict(same_county_other_system=corr_pairs(same, "county"), neighbours_lt50km_other_system=corr_pairs(cross, "county of first unit"),
                      neighbours_lt50km_same_system=corr_pairs(within, "county of first unit"))
    # ---------------- D5c
    def pair_arrays(sys_list, h, p):
        H1, H2, S1, S2, Dd, P1, P2 = [], [], [], [], [], [], []
        for q in sys_list:
            ii = idx[q]; iu = np.triu_indices(len(ii), 1); d = Dm[q][iu]; ok = d < 300
            a, b = ii[iu[0][ok]], ii[iu[1][ok]]
            H1.append(h[a]); H2.append(h[b]); S1.append(S[a]); S2.append(S[b]); Dd.append(d[ok]); P1.append(p[a]); P2.append(p[b])
        return [np.concatenate(x) for x in (H1, H2, S1, S2, Dd, P1, P2)]

    def negcl(th, H1, H2, S1, S2, Dd, P1, P2):
        rho = expit(th[0]) * np.exp(-Dd / np.exp(th[1])); p11 = _bvn(H1, H2, np.clip(rho, 0, .999))
        pr = np.where(S1 & S2, p11, np.where(S1, P1 - p11, np.where(S2, P2 - p11, 1 - P1 - P2 + p11)))
        return -float(np.sum(np.log(np.clip(pr, 1e-12, None))))
    NSIM = 4000
    for name, p in pcal.items():
        h = ndtri(p); rows = []; fits = {}
        for k in range(1, 6):
            tr = [q for q in systems if fold[idx[q][0]] != k]
            arr = pair_arrays(tr, h, p)
            res = min((minimize(negcl, [a, b], args=tuple(arr), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3)) for a in (-1.5,) for b in (np.log(40), np.log(150))), key=lambda r_: r_.fun)
            c, ell = float(expit(res.x[0])), float(np.exp(res.x[1])); fits[k] = dict(c=c, range_km=ell)
            for q in systems:
                if fold[idx[q][0]] != k:
                    continue
                ii = idx[q]; R = c * np.exp(-Dm[q] / ell); np.fill_diagonal(R, 1.0)
                L = np.linalg.cholesky(R + 1e-9 * np.eye(len(ii)))
                eta = L @ rng.standard_normal((len(ii), NSIM)); ind = rng.standard_normal((len(ii), NSIM))
                obsN = int(S[ii].sum()); obsK = float((cust[ii] * S[ii]).sum() / cust[ii].sum())
                row = dict(system=q, fold=k, n=int(len(ii)), obsN=obsN, obsK=obsK)
                for lab, lat in (("indep", ind), ("copula", eta)):
                    Ss = lat <= h[ii][:, None]; N = Ss.sum(0); K = (cust[ii][:, None] * Ss).sum(0) / cust[ii].sum()
                    for qn, obs, sim in (("N", obsN, N), ("K", obsK, K)):
                        lt, eq = np.mean(sim < obs - 1e-12), np.mean(np.abs(sim - obs) <= 1e-12)
                        row[f"{lab}_{qn}_pit"] = float(lt + rng.uniform() * eq)
                        row[f"{lab}_{qn}_mean"] = float(sim.mean()); row[f"{lab}_{qn}_var"] = float(sim.var())
                        for a_lev in (.5, .8, .95):
                            lo_, hi_ = np.quantile(sim, [(1 - a_lev) / 2, (1 + a_lev) / 2])
                            row[f"{lab}_{qn}_cov{int(a_lev * 100)}"] = bool(lo_ - 1e-12 <= obs <= hi_ + 1e-12)
                        if qn == "N":
                            row[f"{lab}_N_logscore"] = float(-np.log(max(np.mean(sim == obs), 1 / (2 * NSIM))))
                rows.append(row)
        df = pd.DataFrame(rows); summ = {"fits_by_fold": fits, "systems": int(len(df))}
        for lab in ("indep", "copula"):
            for qn in ("N", "K"):
                summ[f"{lab}_{qn}"] = dict(cov50=float(df[f"{lab}_{qn}_cov50"].mean()), cov80=float(df[f"{lab}_{qn}_cov80"].mean()), cov95=float(df[f"{lab}_{qn}_cov95"].mean()),
                                          pit_ks=float(kstest(df[f"{lab}_{qn}_pit"], "uniform").statistic), pit_ks_p=float(kstest(df[f"{lab}_{qn}_pit"], "uniform").pvalue),
                                          dispersion=float(((df[f"obs{qn}"] - df[f"{lab}_{qn}_mean"]) ** 2).sum() / df[f"{lab}_{qn}_var"].sum()))
            summ[f"{lab}_N"]["mean_logscore"] = float(df[f"{lab}_N_logscore"].mean())
        summ["median_sd_ratio_copula_over_indep_N"] = float(np.median(np.sqrt(df["copula_N_var"] / np.maximum(df["indep_N_var"], 1e-12))))
        summ["obs_vs_expected_total_N"] = [int(df["obsN"].sum()), float(df["indep_N_mean"].sum())]
        out["D5c"][name] = summ
        df.to_csv(RES / f"problem_discovery_d5c_{name}.csv", index=False)
    (RES / "problem_discovery_d5.json").write_text(json.dumps(out, indent=1) + "\n")
    for key, v in out["D5a"].items():
        print("D5a", key, {b: f"{x['corr']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]" for b, x in v["bands"].items()})
        print("     fit", {k: (round(x, 3) if isinstance(x, float) else [round(t, 3) for t in x]) for k, x in v["exp_fit"].items()})
        print("     by regime", {r_: f"n{x['systems']} corr0-50 {x['corr_0_50']:+.3f} c {x['c']:.2f} range {x['range_km']:.0f}" for r_, x in v["by_regime"].items()})
    for k, v in out["D5b"].items():
        print("D5b", k, f"pairs {v['pairs']} corr {v['corr']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    for name, v in out["D5c"].items():
        print("D5c", name, "fits", {k: f"c {x['c']:.2f} range {x['range_km']:.0f}" for k, x in v["fits_by_fold"].items()}, "| obs vs expected severe total", v["obs_vs_expected_total_N"], "| median SD ratio", round(v["median_sd_ratio_copula_over_indep_N"], 2))
        for lab in ("indep", "copula"):
            for qn in ("N", "K"):
                x = v[f"{lab}_{qn}"]
                print(f"     {lab:6s} {qn}: cov50 {x['cov50']:.2f} cov80 {x['cov80']:.2f} cov95 {x['cov95']:.2f} | PIT KS {x['pit_ks']:.3f} (p {x['pit_ks_p']:.3f}) | dispersion {x['dispersion']:.2f}" + (f" | logscore {x['mean_logscore']:.3f}" if 'mean_logscore' in x else ""))


if __name__ == "__main__":
    import sys
    {"main": main, "d3c_d4": d3c_d4, "d5": d5}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
