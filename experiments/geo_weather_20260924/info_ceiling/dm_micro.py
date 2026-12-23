"""Data mining for the design (exploratory, UKPN development years only): from the job queue to the customer curve, no fitted pace.

If crews finish c faults per hour, largest first, and the customers left after the share x of the faults is R(x) = exp(-a x), then customers out fall by
the constant share a c / J per hour, J = faults of the storm: the pace does not change while the queue shrinks (the queue cannot be seen within the
storm) and is inversely proportional to the damage per crew (it can be seen across storms).
  sizes   R(x) of the storm's faults against exp(-a x); a from the area under R (1 / a when a is large), no fit to any curve over time
  pace    a c / J from the recorded repairs per hour, against the recorded share of customers back per hour
  across  periods of overload: pace of the customers' recovery against the number of faults

usage: python dm_micro.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from probe import RES
from tf2_ukpn import DEV, load
from tf3_blind import SPEC, backlog, periods


def concentration(n):
    """a of R(x) = exp(-a x) with the same area as the remainder curve of the sizes (largest first)."""
    v = np.sort(n)[::-1]; R = 1 - np.r_[0, np.cumsum(v)] / v.sum(); x = np.linspace(0, 1, len(R)); area = float(np.trapezoid(R, x)); lo, hi = 1e-3, 1e4
    for _ in range(80):
        a = np.sqrt(lo * hi); lo, hi = (a, hi) if (1 - np.exp(-a)) / a > area else (lo, a)
    return a, x, R


def main():
    S = json.loads(SPEC.read_text()); j, _ = load(DEV); hit = j.mei.astype(str).isin(S["storm_hit"]).to_numpy(); B = backlog(j, hit, S["areas"]); T = B["T"]; X = B["open"] / np.array(S["usual"])[:, None]; ep = periods(X >= 2); n = j.n.to_numpy(float); out = {}
    st = j.attrs["stages"]; ix = {v: k for k, v in enumerate(j.inc)}; sj = st.inc.map(ix).to_numpy(); hr = lambda c: ((st[c] - B["t0"]) / pd.Timedelta(hours=1)).to_numpy()  # noqa: E731
    ss, se, sn = hr("s"), hr("e"), st.n.to_numpy(float); at = lambda t: int((pd.Timestamp(t) - B["t0"]) / pd.Timedelta(hours=1)); ts = B["t0"] + pd.to_timedelta(np.arange(T), unit="h"); hod = np.asarray(ts.hour)  # noqa: E731
    for r in (0, 2):
        a0, b0 = at("2022-02-18 00:00"), at("2022-02-22 00:00"); q = np.flatnonzero(hit & (B["a"] == r) & (B["s"] >= a0) & (B["s"] < b0)); J = len(q); a, x, R = concentration(n[q]); fit = np.exp(-a * x); H = np.arange(at("2022-02-19 00:00"), at("2022-02-23 00:00")); inp = np.isin(sj, np.flatnonzero(hit & (B["a"] == r)))
        rep = np.array([(hit & (B["a"] == r) & (B["e"] >= h) & (B["e"] < h + 1)).sum() for h in H]); cus = np.array([sn[inp & (ss <= h) & (se > h)].sum() for h in H]); bk = np.array([sn[inp & (se >= h) & (se < h + 1) & (ss <= h)].sum() for h in H]); d = (hod[H] >= 8) & (hod[H] < 20)
        c = float(rep.mean()); obs = float(-np.polyfit(np.arange(len(H)), np.log(cus + 10), 1)[0]); v = dict(faults=J, customers=float(n[q].sum()), a=float(a), largest_gap_between_curve_and_exponential=float(np.abs(R - fit).max()), repairs_per_hour=c, predicted_share_back_per_hour=float(a * c / J), net_decline_per_hour=obs, gross_share_back_per_hour=float(bk.sum() / cus.sum()), daytime=dict(predicted=float(a * rep[d].mean() / J), recorded=float(bk[d].sum() / cus[d].sum())))
        out[f"February 2022, area {r + 1}"] = v; print(f"area {r + 1}: {J} faults, a = {a:.1f}, largest gap |R - exp| {v['largest_gap_between_curve_and_exponential']:.2f}, repairs per hour {c:.1f} | share of customers back per hour: predicted a c / J {v['predicted_share_back_per_hour']:.1%}, recorded gross {v['gross_share_back_per_hour']:.1%}, net decline {obs:.1%} | daytime predicted {v['daytime']['predicted']:.1%}, recorded {v['daytime']['recorded']:.1%}")
    rows = []                                                                     # across periods: one row per area and overloaded period
    for r in range(3):
        for e in range(ep.max() + 1):
            w = np.flatnonzero(ep == e); m = hit & (B["a"] == r) & (B["s"] >= w[0] - 3) & (B["s"] < w[-1] + 1)
            if m.sum() < 8 or X[r, w].max() < 4: continue
            k = m[sj]; ch = float((sn[k] * np.minimum(se[k] - ss[k], 240)).sum()); rows.append((r, e, m.sum(), n[m].sum(), ch, concentration(n[m])[0], float(np.minimum((B["e"] - B["s"])[m], 240).mean())))
    Q = pd.DataFrame(rows, columns=["area", "ep", "J", "cust", "ch", "a", "hours"]); Q["mean_out"] = Q.ch / Q.cust; print(f"area-periods {len(Q)}, faults {Q.J.min()}-{Q.J.max()}, concentration a: median {Q.a.median():.1f} [{Q.a.quantile(.1):.1f}, {Q.a.quantile(.9):.1f}]")
    rng = np.random.default_rng(1); D = pd.get_dummies(Q.area).to_numpy(float); lj = np.log(Q.J.to_numpy(float))
    for nm, y in (("customer-hours per customer hit", Q.mean_out), ("hours per fault", Q.hours)):
        f = lambda i, y=np.log(y.to_numpy()): np.linalg.lstsq(np.c_[lj[i], D[i]], y[i], rcond=None)[0][0]; bs = np.quantile([f(rng.integers(0, len(Q), len(Q))) for _ in range(2000)], [.025, .975]); b = float(f(np.arange(len(Q)))); rest = np.flatnonzero(Q.J < 200); b2 = float(f(rest)); bs2 = np.quantile([f(rest[rng.integers(0, len(rest), len(rest))]) for _ in range(2000)], [.025, .975]); out[nm] = dict(all=[b, *bs.tolist()], below_200_faults=[b2, *bs2.tolist()], n=len(Q), n_below=len(rest)); print(f"{nm} on number of faults, log-log slope {b:.2f} [{bs[0]:.2f}, {bs[1]:.2f}]; periods below 200 faults {b2:.2f} [{bs2[0]:.2f}, {bs2[1]:.2f}] (n {len(rest)})")
    # mean time out = hands-on time + waiting per fault x faults (linear in the damage, one line per area)
    edges = [8, 25, 50, 100, 200, 400, 2000]; tab = []
    for lo, hi in zip(edges, edges[1:]):
        g = Q[(Q.J >= lo) & (Q.J < hi)]; tab.append(dict(faults=f"{lo}-{hi}", area_periods=len(g), hours_per_customer=float(g.ch.sum() / g.cust.sum()), hours_per_fault=float((g.hours * g.J).sum() / g.J.sum())))
    print(pd.DataFrame(tab).round(2).to_string(index=False)); out["by number of faults"] = tab; big = Q.J.idxmax(); keep = np.flatnonzero((Q.ep != Q.ep[big]).to_numpy())
    for nm, y in (("hours per customer", Q.mean_out.to_numpy()), ("hours per fault", Q.hours.to_numpy())):
        J = Q.J.to_numpy(float); g = lambda i, y=y: np.linalg.lstsq(np.c_[J[i] / 100, D[i]] * np.sqrt(J[i])[:, None], y[i] * np.sqrt(J[i]), rcond=None)[0][0]; r = {}  # noqa: E731
        for tag, idx in (("all", np.arange(len(Q))), ("without the largest storm", keep)):
            bs = np.quantile([g(idx[rng.integers(0, len(idx), len(idx))]) for _ in range(2000)], [.025, .975]); r[tag] = [float(g(idx)), *bs.tolist()]
        out[f"extra {nm} per 100 more faults"] = r; print(f"extra {nm} per 100 more faults: " + " | ".join(f"{t} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for t, v in r.items()))
    (RES / "dm_micro.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
