"""CF (notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md): does the regional burden couple dynamically to a county's
restoration pace? County-event fixed effects absorb the damage depth of each county-event; storm x 6-h fixed effects
absorb storm-wide timing. Public panel D.   python congestion_fe.py  -> results/v1/info_ceiling/congestion_fe.json
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from probe import OUT, RES, ROOT, load_static

EPS, STEP = 0.002, 3
SINCE = [6, 12, 24, 48]


def demean(V, groups, wt, tol=1e-11, maxit=2000):
    V = V.astype(np.float64).copy()
    for _ in range(maxit):
        old = V.copy()
        for g in groups:
            den = np.bincount(g, weights=wt)
            mu = np.zeros((den.size, V.shape[1]))
            np.add.at(mu, g, wt[:, None] * V)
            V -= (mu / np.maximum(den, 1e-300)[:, None])[g]
        if np.abs(V - old).max() < tol:
            break
    return V


def wls_cr1(y, X, wt, cl):
    A = X.T @ (wt[:, None] * X); b = np.linalg.solve(A, X.T @ (wt * y)); e = y - X @ b
    G = np.unique(cl); S = np.zeros((X.shape[1], X.shape[1]))
    for g in G:
        k = cl == g; u = X[k].T @ (wt[k] * e[k]); S += np.outer(u, u)
    N, K = len(y), X.shape[1]
    Ai = np.linalg.inv(A); V = Ai @ S @ Ai * (len(G) / (len(G) - 1)) * ((N - 1) / (N - K))
    se = np.sqrt(np.diag(V)); q = stats.t.ppf(.975, len(G) - 1)
    return b, se, q


def build():
    s = load_static(); y, m, w = s["y"].astype(float), s["m"].astype(float), s["w"].astype(float)
    sysv = s["system"].astype(str)
    yo = np.where(m > 0, y, -1.0); tpk = yo.argmax(1); pk = yo.max(1)
    zb = np.load(ROOT / "data" / "interim" / "panel_v1" / "burden_v1D.npz"); c0 = int(zb["col_origin"])
    rings = np.log1p(100 * np.nan_to_num(zb["rings"].astype(float)))                    # [N, 168, 3], column c0 + t = hour t
    Wh = np.asarray(np.load(OUT / "Wh.npy", mmap_mode="r")); wc = list(s["Whcols"].astype(str))
    gi, pi_, si_, ti_ = (wc.index(c) for c in ("gust", "precip", "snowfall", "t2m_c"))
    rec = []
    for i in np.where(pk >= .05)[0]:
        thr = max(.005, .1 * pk[i]); t = int(tpk[i])
        while t + STEP <= 143:
            if m[i, t] > 0 and m[i, t + STEP] > 0:
                if y[i, t] < thr:
                    break
                seg = Wh[i, t:t + STEP]
                rec.append((i, t, np.log(y[i, t + STEP] + EPS) - np.log(y[i, t] + EPS), np.log(y[i, t] + EPS), t - tpk[i],
                            np.nanmax(seg[:, gi]), np.nansum(seg[:, pi_]), np.nansum(seg[:, si_]), np.nanmin(seg[:, ti_])))
            t += STEP
    R = np.array(rec, dtype=float); ui = R[:, 0].astype(int); tt = R[:, 1].astype(int)
    dy, ls, since = R[:, 2], R[:, 3], R[:, 4]
    wx = R[:, 5:9]; wx = np.where(np.isnan(wx), np.nanmean(wx, 0)[None, :], wx)
    SB = np.stack([(since >= a) for a in SINCE], 1).astype(float)                       # cumulative bin dummies
    x3 = rings[ui, c0 + tt, :]
    nunit = np.bincount(ui, minlength=len(y)); wt_w = w[ui] / nunit[ui]; wt_u = np.ones(len(ui))
    _, unit_id = np.unique(ui, return_inverse=True)
    _, sb_id = np.unique(np.char.add(np.char.add(sysv[ui], "|"), (tt // 6).astype(str)), return_inverse=True)
    _, cl = np.unique(sysv[ui], return_inverse=True)
    ctrl = np.c_[ls, SB, wx]
    return dict(y=y, w=w, sysv=sysv, rings=rings, c0=c0, ui=ui, tt=tt, dy=dy, since=since, ctrl=ctrl, x3=x3, wt_w=wt_w, wt_u=wt_u,
                unit_id=unit_id, sb_id=sb_id, cl=cl)


def diag() -> None:
    """Post hoc diagnostics (labelled as such in the note): unweighted placebo; finer time-since-peak control (3-h bins to 48 h)."""
    d = build(); y, sysv, rings, c0, ui, tt, dy, since, ctrl, x3 = (d[k] for k in ("y", "sysv", "rings", "c0", "ui", "tt", "dy", "since", "ctrl", "x3"))
    unit_id, sb_id, cl, wt_u, wt_w = d["unit_id"], d["sb_id"], d["cl"], d["wt_u"], d["wt_w"]
    rng = np.random.default_rng(20261211); res = {"placebo_unweighted": {"A": [], "B": []}}
    for _ in range(20):
        perm = np.arange(len(y))
        for q_ in np.unique(sysv):
            jj = np.where(sysv == q_)[0]; perm[jj] = rng.permutation(jj)
        xp = rings[perm[ui], c0 + tt, 1:2]
        for fe in ("A", "B"):
            groups = [unit_id] if fe == "A" else [unit_id, sb_id]
            Z = demean(np.c_[dy, xp, ctrl], groups, wt_u); b, _, _ = wls_cr1(Z[:, 0], Z[:, 1:], wt_u, cl)
            res["placebo_unweighted"][fe].append(float(b[0]))
    res["placebo_unweighted"] = {fe: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)), "max": float(np.max(v))} for fe, v in res["placebo_unweighted"].items()}
    fine = np.stack([(since >= a) for a in range(3, 49, 3)], 1).astype(float)
    for lab, wt in (("weighted", wt_w), ("unweighted", wt_u)):
        for fe in ("A", "B"):
            groups = [unit_id] if fe == "A" else [unit_id, sb_id]
            Z = demean(np.c_[dy, x3[:, 1:2], ctrl, fine], groups, wt); b, se, q = wls_cr1(Z[:, 0], Z[:, 1:], wt, cl)
            res[f"fine_since_{fe}_{lab}"] = [float(b[0]), float(b[0] - q * se[0]), float(b[0] + q * se[0])]
    # where does the weight sit? share of the weighted total by regime
    reg = load_static()["regime"].astype(str)
    res["weight_share_by_regime"] = {r: float(wt_w[reg[ui] == r].sum() / wt_w.sum()) for r in np.unique(reg[ui])}
    res["step_share_by_regime"] = {r: float((reg[ui] == r).mean()) for r in np.unique(reg[ui])}
    top = np.argsort(-np.bincount(cl, weights=wt_w))[:5]; tot = wt_w.sum()
    res["top5_storm_weight_share"] = float(np.bincount(cl, weights=wt_w)[top].sum() / tot)
    print(json.dumps(res, indent=1))
    (RES / "congestion_fe_diag.json").write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    d = build(); y, w, sysv, rings, c0, ui, tt, dy, ctrl, x3 = (d[k] for k in ("y", "w", "sysv", "rings", "c0", "ui", "tt", "dy", "ctrl", "x3"))
    unit_id, sb_id, cl, wt_u, wt_w = d["unit_id"], d["sb_id"], d["cl"], d["wt_u"], d["wt_w"]
    out = {"design": "notes/SPATIAL_DISSOCIATION_SCOPE_20261210_ZH.md (CF)", "steps": int(len(ui)), "units": int(len(np.unique(ui))),
           "storms": int(len(np.unique(cl))), "x_mean": float(x3[:, 1].mean()), "specs": {}}
    # within-unit variation of x
    xd = demean(x3[:, 1:2], [unit_id], wt_u)[:, 0]
    out["x_within_unit_sd"] = float(xd.std())

    def run(xcols, wt, fe, label):
        groups = [unit_id] if fe == "A" else [unit_id, sb_id]
        Z = demean(np.c_[dy, xcols, ctrl], groups, wt)
        b, se, q = wls_cr1(Z[:, 0], Z[:, 1:], wt, cl)
        k = xcols.shape[1]
        res = {f"x{j}": [float(b[j]), float(b[j] - q * se[j]), float(b[j] + q * se[j])] for j in range(k)}
        res["own_log_stock"] = [float(b[k]), float(b[k] - q * se[k]), float(b[k] + q * se[k])]
        out["specs"][label] = res
        print(label, {kk: [round(v, 4) for v in vv] for kk, vv in res.items()}, flush=True)
        return b[0]
    for fe in ("A", "B"):
        run(x3[:, 1:2], wt_w, fe, f"{fe}_ring50_150_weighted")
        run(x3[:, 1:2], wt_u, fe, f"{fe}_ring50_150_unweighted")
        run(x3, wt_w, fe, f"{fe}_three_rings_weighted")
    rng = np.random.default_rng(20261210); plc = {"A": [], "B": []}
    for _ in range(20):
        perm = np.arange(len(y))
        for q_ in np.unique(sysv):
            jj = np.where(sysv == q_)[0]; perm[jj] = rng.permutation(jj)
        xp = rings[perm[ui], c0 + tt, 1:2]
        for fe in ("A", "B"):
            groups = [unit_id] if fe == "A" else [unit_id, sb_id]
            Z = demean(np.c_[dy, xp, ctrl], groups, wt_w)
            b, _, _ = wls_cr1(Z[:, 0], Z[:, 1:], wt_w, cl); plc[fe].append(float(b[0]))
    out["placebo_within_storm_permuted"] = {fe: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "min": float(np.min(v)), "max": float(np.max(v))} for fe, v in plc.items()}
    print("placebo", out["placebo_within_storm_permuted"], flush=True)
    a_, b_ = out["specs"]["A_ring50_150_weighted"]["x0"], out["specs"]["B_ring50_150_weighted"]["x0"]
    out["verdict"] = ("dynamic coupling" if a_[1] > 0 and b_[1] > 0 else
                      "coupling not separable from storm-wide timing" if a_[1] > 0 else "static association")
    print("verdict:", out["verdict"], "| steps", out["steps"], "units", out["units"], "storms", out["storms"], "| within-unit sd of x", round(out["x_within_unit_sd"], 3))
    (RES / "congestion_fe.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    {"main": main, "diag": diag}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
