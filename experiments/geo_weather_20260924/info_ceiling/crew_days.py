"""Registered (notes/CREW_DAYS_SCOPE_20261222_ZH.md): do repairs per day follow the crews or the open outages? Three storms with published daily crew
numbers, one utility. Values read off figures 2 and 3a of Wanik, He, Layton, Anagnostou, Hartman, "Estimated Time of Restoration (ETR) Guidance for
Electric Distribution Networks" (author copy) by pixel position; pixel rows of the points and of the axis ticks are kept below.

usage: python crew_days.py
"""
from __future__ import annotations

import json

import numpy as np

from probe import RES

PX = {  # pixel rows: outages remaining at the end of day 0, 1, ...; crews on day 1, 2, ...; outages fixed per crew on day 1, 2, ...
    "October 2011": ([89, 96, 109, 126.5, 149, 188, 231, 289, 367.5, 435, 472.5, 491.5], [449, 448, 369, 347, 339, 271, 219, 167, 136.5, 139, 161], [361.5, 172, 379, 361.5, 214.5, 291, 274, 224, 310, 448, 529]),
    "Irene 2011": ([243.5, 247.5, 262.5, 287.5, 310, 335, 370, 411, 455, 482, 491], [442.5, 442.5, 394, 347, 250, 280, 239, 236, 238, 276], [491, 152, 202, 363.5, 459, 347, 349, 333, 454, 551]),
    "Sandy 2012": ([259, 267.5, 284, 305, 331, 365, 404, 439, 465, 491.5], [420, 417.5, 411, 376.5, 321, 290.5, 286.5, 289, 294], [424, 279, 172, 246, 303.5, 310, 336.5, 411.5, 399])}


def days():
    R = []
    for k, (s, (o, c, q)) in enumerate(PX.items()):
        O = np.maximum((491.5 - np.array(o)) * 25000 / 385, 0); C = (491.5 - np.array(c)) * 2000 / 403; Q = (621.5 - np.array(q)) / 126.0
        for d in range(len(c)): R.append((k, d + 1, O[d], C[d], O[d] - O[d + 1], Q[d] * C[d], O[d] / O.max()))
    return np.array(R)                                                                  # storm, day, open outages at the start, crews, fixed (difference), fixed (rate x crews), share still open


def ols(D, extra=False, f=4):
    s = D[:, 0].astype(int); X = np.c_[np.eye(3)[s], np.log(D[:, 3]), np.log(D[:, 2])]
    if extra: X = np.c_[X, D[:, 1]]
    y = np.log(D[:, f]); Mi = np.linalg.pinv(X.T @ X); b = Mi @ X.T @ y; e = y - X @ b; h = np.einsum("ij,jk,ik->i", X, Mi, X); V = Mi @ ((X * ((e / (1 - h)) ** 2)[:, None]).T @ X) @ Mi; return b, V


def read(D, name, extra=False, f=4, B=5000):
    b, V = ols(D, extra, f); rng = np.random.default_rng(1); idx = [np.flatnonzero(D[:, 0] == k) for k in range(3)]; Z = []
    for _ in range(B):                                                                  # blocks of two consecutive days within each storm
        q = np.concatenate([np.concatenate([i[[a, a + 1]] for a in rng.integers(0, len(i) - 1, int(np.ceil(len(i) / 2)))])[:len(i)] for i in idx]); Z.append(ols(D[q], extra, f)[0][3:5])
    Z = np.array(Z); ci = lambda v: np.quantile(v, [.025, .975]).tolist(); hc = lambda a: float(1.96 * np.sqrt(a @ V[3:5, 3:5] @ a)); r = {}  # noqa: E731
    for lab, a in (("crews", np.array([1., 0])), ("open outages", np.array([0, 1.])), ("sum", np.array([1., 1]))): v = float(a @ b[3:5]); r[lab] = dict(value=v, blocks=ci(Z @ a), hc3=[v - hc(a), v + hc(a)])
    print(f"{name} ({len(D)} days): " + " | ".join(f"{k} {v['value']:.2f} [{v['blocks'][0]:.2f}, {v['blocks'][1]:.2f}], HC3 [{v['hc3'][0]:.2f}, {v['hc3'][1]:.2f}]" for k, v in r.items())); return r


def forms(D):
    """Leave one storm out: independent F = r O, crews only F = q C, load F = r O / (1 + k O / C)."""
    y, O, C, s = np.log(D[:, 4]), D[:, 2], D[:, 3], D[:, 0]; out = {}; K = np.r_[0, np.geomspace(.001, 1000, 400)]
    for nm in ("independent", "crews only", "load"):
        e = []
        for k in range(3):
            t = s != k
            if nm == "load": L = [(float(((y[t] - (g := np.log(O[t] / (1 + a * O[t] / C[t]))) - (y[t] - g).mean()) ** 2).sum()), a) for a in K]; a = min(L)[1]; g = np.log(O / (1 + a * O / C))
            else: g = np.log(O if nm == "independent" else C)
            e.append(np.abs(y[~t] - g[~t] - (y[t] - g[t]).mean()).mean())
        out[nm] = dict(mean=float(np.mean(e)), by_storm=[float(v) for v in e])
    print("leave one storm out, mean |log error| of the daily repairs: " + " | ".join(f"{k} {v['mean']:.2f} ({', '.join(f'{x:.2f}' for x in v['by_storm'])})" for k, v in out.items())); return out


if __name__ == "__main__":
    A = days(); D = A[A[:, 6] >= .05]; print("fixed per day, difference of remaining against rate x crews, ratio:", np.round(A[:, 5] / A[:, 4], 2).tolist())
    out = dict(days=[dict(zip(("storm", "day", "open", "crews", "fixed", "fixed_from_rate", "share_open"), [list(PX)[int(r[0])], int(r[1]), *[round(float(v), 3) for v in r[2:]]])) for r in A]); out["primary"] = read(D, "registered, days with at least 5% still open"); out["all days"] = read(A[A[:, 4] > 0], "all days"); out["with a day trend"] = read(D, "with a day trend", True); out["fixed = rate x crews"] = read(D, "fixed taken from the rate figure", f=5); out["forms"] = forms(D)
    (RES / "crew_days.json").write_text(json.dumps(out, indent=1) + "\n")
