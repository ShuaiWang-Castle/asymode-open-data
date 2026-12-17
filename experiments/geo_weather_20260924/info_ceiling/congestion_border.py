"""BD (notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md): is the local restoration coupling organized by state lines (lines that
divide restoration resources) or by physical proximity (weather, ground conditions)? EAGLE-I county outages 2018-2025, the
D2 steps of congestion_structure.py, no model.
  python congestion_border.py smoke 2018   build check on one year: shapes, part shares, equality with the cached D2 steps
  python congestion_border.py              build all years, check against the D2 step table and coefficients, readings
  python congestion_border.py analyse      readings from the cached border step table
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import maximum_filter1d

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                # congestion_replication parses sys.argv when imported
from congestion_replication import EPS, HOR, PEAK_W, STEP, T_ABS0, county_table, haversine, load_span, panel_windows
from congestion_structure import EVIDENCE_CACHE, RINGS, STEPS, clusters, fe_fit, svc_any
from probe import RES

BSTEPS = EVIDENCE_CACHE / "congestion_border_steps.parquet"   # not in git
K_PSEUDO, PSEUDO_SEEDS, PSEUDO_BASE = 48, (0, 1, 2), 20261216
# D2 was built (12-11) when only the 2018-2025 files existed; the 2017 file restored on 12-14 (J11) would move the first
# timestamp and the start-of-2018 edge and service rules. Reading from 2018-01-01 reproduces the D2 data state exactly.
DATA_START = pd.Timestamp("2018-01-01")
BASE_COLS = ["ep", "clI", "clA", "inpanel", "tabs", "dy", "ls", "since", "x", "r0", "r1", "r2", "r3", "e0", "e2", "e3", "b"]
CHECK_COLS = ["ep", "clI", "clA", "inpanel", "tabs", "dy", "ls", "since", "x", "r0", "r1", "r2", "r3", "e0", "e2", "e3", "b"]
XA = ["s0", "so0", "s1", "so1", "r2", "r3"]     # coefficient on s0 = Delta0 = beta_S0 - beta_O0, on so0 = beta_O0
XD = ["s0", "o0", "s1", "o1", "r2", "r3"]       # direct: beta_S0, beta_O0, beta_S1, beta_O1


def pseudo_states(la, lo, seed):
    """k-means (k-means++ start, Lloyd) of the county centroids into K_PSEUDO pseudo-jurisdictions."""
    xy = np.c_[6371.0 * lo * np.cos(np.radians(39.0)), 6371.0 * la]
    rng = np.random.default_rng(PSEUDO_BASE + seed)
    cen = [xy[rng.integers(len(xy))]]
    for _ in range(K_PSEUDO - 1):
        d2 = np.min(((xy[:, None, :] - np.array(cen)[None]) ** 2).sum(-1), 1)
        cen.append(xy[rng.choice(len(xy), p=d2 / d2.sum())])
    cen = np.array(cen)
    for _ in range(300):
        lab = np.argmin(((xy[:, None, :] - cen[None]) ** 2).sum(-1), 1)
        new = np.array([xy[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(K_PSEUDO)])
        if np.allclose(new, cen):
            break
        cen = new
    return lab


def part_mats(fips, la, lo, cust, D):
    """Indicator matrices of the ring parts: same-state / other-state for rings 0 and 1, and for ring 0 the same-state part
    split by pseudo-jurisdiction (placebo). Returns the matrices, their customers per county, mean distances of s0 and o0."""
    st = np.array([f[:2] for f in fips])
    same = st[:, None] == st[None, :]
    P = {}
    for r in (0, 1):
        a, b = RINGS[r]; inr = (D > a) & (D <= b)
        P[f"s{r}"] = sparse.csr_matrix((inr & same).astype(np.float64))
        P[f"o{r}"] = sparse.csr_matrix((inr & ~same).astype(np.float64))
    inr0 = (D > RINGS[0][0]) & (D <= RINGS[0][1])
    for sd in PSEUDO_SEEDS:
        ps = pseudo_states(la, lo, sd); sp = ps[:, None] == ps[None, :]
        P[f"sp0_{sd}"] = sparse.csr_matrix((inr0 & same & sp).astype(np.float64))
        P[f"op0_{sd}"] = sparse.csr_matrix((inr0 & same & ~sp).astype(np.float64))
    pc = {k: np.asarray(K @ cust).ravel() for k, K in P.items()}
    pdist = {}
    for k in ("s0", "o0"):
        num = np.asarray(P[k].multiply(D) @ cust).ravel()
        pdist[k] = np.where(pc[k] > 0, num / np.maximum(pc[k], 1e-300), np.nan)
    return P, pc, pdist


def part_values(K, pc, counts, nranh, cs, ts):
    """log1p(100 x customer-weighted outage share) of the part's counties at each step (county cs, hour ts)."""
    ip, ix = K.indptr, K.indices
    lens = ip[cs + 1] - ip[cs]; tot = int(lens.sum())
    s = np.zeros(len(cs))
    if tot:
        pos = np.repeat(ip[cs] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(tot)
        s = np.bincount(np.repeat(np.arange(len(cs)), lens), weights=counts[ix[pos], np.repeat(ts, lens)], minlength=len(cs))
    share = np.clip(s / np.maximum(nranh[ts], 1) / np.maximum(pc[cs], 1), 0, 1)
    return np.log1p(100 * share), s


def build(years: list, smoke: bool = False) -> pd.DataFrame:
    from build_train_mask import flags
    fips, la, lo, cust = county_table(); C = len(fips); col = {f: j for j, f in enumerate(fips)}
    D = haversine(la, lo, la, lo)
    Ks = [sparse.csr_matrix(((D > a) & (D <= b)).astype(np.float64)) for a, b in RINGS]
    rcust = [K @ cust for K in Ks]
    big = cust >= 1000
    wins = panel_windows()
    P, pc, pdist = part_mats(fips, la, lo, cust, D)
    first_ts = None
    R = []; parts = {k: [] for k in P}; r0chk = []
    ep_off = clI_off = clA_off = 0
    for Y in years:
        y0, y1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        t0, t1 = y0 - pd.Timedelta(days=31), y1 + pd.Timedelta(days=8)
        df = load_span(max(t0, DATA_START), t1)
        if df.empty:
            continue
        lo_ts, hi_ts = df.ts.min(), df.ts.max()
        first_ts = lo_ts if first_ts is None else min(first_ts, lo_ts)
        t0 = lo_ts.floor("h"); NH = int((hi_ts.floor("h") - t0) / pd.Timedelta(hours=1)) + 1
        q = ((df.ts - t0) / pd.Timedelta(minutes=15)).astype(np.int64).to_numpy()
        ranq = np.bincount(q, minlength=4 * NH) >= 5
        keep = ranq[q]; df = df[keep]; q = q[keep]
        nranh = ranq[:4 * NH].reshape(NH, 4).sum(1)
        j = df.fips.map(col); ok = j.notna().to_numpy(); df, q = df[ok], q[ok]; jj = j[ok].astype(int).to_numpy()
        h = q // 4
        counts = np.zeros((C, NH), np.float64); np.add.at(counts, (jj, h), df.customers_out.to_numpy(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(nranh[None, :] > 0, counts / np.maximum(nranh, 1)[None, :] / np.maximum(cust, 1)[:, None], np.nan)
            ring = np.where(nranh[None, :] > 0, (Ks[1] @ counts) / np.maximum(nranh, 1)[None, :] / np.maximum(rcust[1], 1)[:, None], np.nan)
        f = np.clip(f, 0, 1); ring = np.clip(ring, 0, 1)
        others = {}
        for r in (0, 2, 3):
            with np.errstate(invalid="ignore", divide="ignore"):
                v = (Ks[r] @ counts) / np.maximum(nranh, 1)[None, :] / np.maximum(rcust[r], 1)[:, None]
            others[r] = np.clip(np.where(nranh[None, :] > 0, v, np.nan), 0, 1).astype(np.float32)
        pos = df.customers_out.to_numpy() > 0; day0 = t0.floor("D")
        dd = ((df.ts[pos] - day0) / pd.Timedelta(days=1)).astype(int).to_numpy()
        ND = int((hi_ts.floor("D") - day0) / pd.Timedelta(days=1)) + 1
        posday = np.zeros((C, ND), bool); posday[jj[pos], dd] = True
        del df
        fv = np.where(np.isnan(f), -1.0, f)
        trail = maximum_filter1d(fv, PEAK_W, axis=1, origin=(PEAK_W - 1) // 2, mode="constant", cval=-1.0)
        lead = maximum_filter1d(fv, PEAK_W, axis=1, origin=-(PEAK_W // 2), mode="constant", cval=-1.0)
        left = np.full_like(fv, -1.0); left[:, 1:] = trail[:, :-1]
        right = np.full_like(fv, -1.0); right[:, :-1] = lead[:, 1:]
        del trail, lead
        hy0, hy1 = int((y0 - t0) / pd.Timedelta(hours=1)), int((y1 - t0) / pd.Timedelta(hours=1))
        cand = (fv >= .05) & (fv > left) & (fv >= right) & big[:, None]
        cand[:, :max(hy0, 0)] = False; cand[:, hy1:] = False
        del fv, left, right
        ca, pa = np.where(cand); del cand
        clA = clusters(ca, pa, D); nA = int(clA.max()) + 1 if len(ca) else 0
        pt = t0 + pd.to_timedelta(pa, unit="h")
        inwin = np.zeros(len(ca), bool)
        for a_, b_ in wins:
            inwin |= (pt >= a_) & (pt <= b_)
        edge = (pt < first_ts + pd.Timedelta(days=30)) | (pa + HOR + 1 >= NH)
        svc = np.zeros(len(ca), bool)
        for e in range(len(ca)):
            d1 = int(((pt[e] - pd.Timedelta(hours=72)).floor("D") - day0) / pd.Timedelta(days=1))
            svc[e] = d1 > 0 and svc_any(posday, ca[e], d1)
        useF = ~edge & svc; useI = useF & ~inwin
        iF = np.where(useF)[0]; iI = np.where(useI)[0]
        clI = np.full(len(ca), -1); clI[iI] = clusters(ca[iI], pa[iI], D)
        habs0 = int((t0 - T_ABS0) / pd.Timedelta(hours=1))
        cs_, ts_ = [], []
        for e in iF:
            c, Pk = ca[e], pa[e]; thr = max(.005, .1 * f[c, Pk])
            seg = f[c, Pk - 1:Pk + HOR + 2]; ob = np.isfinite(seg)
            bad = np.zeros(len(seg), bool)
            for v in flags(np.nan_to_num(seg)[None, :], ob[None, :]).values():
                bad |= v[0]
            t = Pk
            while t + STEP <= Pk + HOR:
                a_, b_ = f[c, t], f[c, t + STEP]
                if np.isfinite(a_) and np.isfinite(b_):
                    if a_ < thr:
                        break
                    if not bad[t - Pk + 1:t - Pk + 1 + STEP + 1].any() and np.isfinite(ring[c, t]):
                        rv = [others[0][c, t], ring[c, t], others[2][c, t], others[3][c, t]]
                        emp = [float(rcust[r][c] <= 0) for r in (0, 2, 3)]
                        rv = [0.0 if not np.isfinite(x) else float(np.log1p(100 * x)) for x in rv]
                        k = clA[e]
                        R.append([ep_off + e, (clI_off + clI[e]) if useI[e] else -1, clA_off + k, float(inwin[e]), habs0 + t,
                                  np.log(b_ + EPS) - np.log(a_ + EPS), np.log(a_ + EPS), t - Pk, float(np.log1p(100 * ring[c, t])),
                                  *rv, *emp, float(ring[c, t]), float(c), float(a_ == b_)])
                        cs_.append(c); ts_.append(t)
                t += STEP
        cs_ = np.array(cs_, np.int64); ts_ = np.array(ts_, np.int64)
        raw = {}
        for kname, K in P.items():
            v, raw[kname] = part_values(K, pc[kname], counts, nranh, cs_, ts_)
            parts[kname].append(v)
        share0 = np.clip((raw["s0"] + raw["o0"]) / np.maximum(nranh[ts_], 1) / np.maximum(pc["s0"][cs_] + pc["o0"][cs_], 1), 0, 1)
        r0chk.append(np.log1p(100 * share0))
        ep_off += len(ca); clI_off += int(clI.max()) + 1 if len(iI) else 0; clA_off += nA
        print(Y, f"candidates {len(ca)}, storms {nA}, sample F {len(iF)}, sample I {len(iI)}, steps so far {len(R)}", flush=True)
        del f, ring, others, counts, posday
    A = pd.DataFrame(np.array(R, float), columns=BASE_COLS + ["cty", "flat"])
    for kname in P:
        A[kname] = np.concatenate(parts[kname])
    c = A["cty"].to_numpy().astype(np.int64)
    A["cs0"], A["co0"] = pc["s0"][c], pc["o0"][c]
    A["ds0"], A["do0"] = pdist["s0"][c], pdist["o0"][c]
    A["no1"] = (pc["o1"][c] > 0).astype(float)
    r0c = np.concatenate(r0chk)
    print("r0 rebuilt from its two parts: max |diff|", float(np.abs(r0c - A["r0"].to_numpy()).max()), flush=True)
    return A


def check_cache(A: pd.DataFrame, n: int | None = None) -> bool:
    Cc = pd.read_parquet(STEPS, columns=CHECK_COLS)
    if n is None and len(Cc) != len(A):
        print("CHECK FAILED: rows", len(A), "vs cached", len(Cc), flush=True)
        return False
    Cc = Cc.iloc[:len(A) if n is None else n].reset_index(drop=True)
    B = A[CHECK_COLS].iloc[:len(Cc)].reset_index(drop=True)
    bad = {c: int((~np.isclose(B[c].to_numpy(), Cc[c].to_numpy(), rtol=0, atol=0, equal_nan=True)).sum()) for c in CHECK_COLS}
    okk = all(v == 0 for v in bad.values())
    print("step table vs cached D2 steps:", "identical" if okk else f"MISMATCH {bad}", f"({len(Cc)} rows)", flush=True)
    return okk


def analyse(A: pd.DataFrame) -> None:
    A = A.copy()
    A["inc20"] = (A["dy"] > np.log(1.2)).astype(float)
    for r in (0, 1):
        A[f"so{r}"] = A[f"s{r}"] + A[f"o{r}"]
    for sd in PSEUDO_SEEDS:
        A[f"spop_{sd}"] = A[f"sp0_{sd}"] + A[f"op0_{sd}"]
    SI = A[A["clI"] >= 0].reset_index(drop=True); SF = A
    f_ = lambda v: "absorbed" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"  # noqa: E731
    out = {"design": "notes/BORDER_JURISDICTION_SCOPE_20261216_ZH.md", "steps_F": int(len(SF)), "steps_I": int(len(SI))}
    # check 2: D2 coefficients from the new table (same column list as D2)
    ref = json.loads((RES / "congestion_structure.json").read_text())["D2"]
    rc = ["r0", "r1", "r2", "r3", "e0", "e2", "e3"]; worst = 0.0
    for sn, (S, clc) in (("F", (SF, "clA")), ("I", (SI, "clI"))):
        for fe in ("A", "B"):
            r_ = fe_fit(S, "dy", [c_ for c_ in rc if S[c_].std() > 0], fe, clc)
            for k in ("r0", "r1", "r2", "r3"):
                worst = max(worst, float(np.abs(np.array(r_[k]) - np.array(ref[sn]["all"][fe][k])).max()))
    out["check_D2_max_abs_diff"] = worst
    print("D2 coefficients recomputed from the border table: max |diff|", worst, flush=True)
    if worst > 1e-9:
        print("CHECK FAILED: D2 not reproduced; no readings", flush=True)
        (RES / "congestion_border.json").write_text(json.dumps(out, indent=1) + "\n")
        return
    both = (SF["cs0"] > 0) & (SF["co0"] > 0)
    q0 = SF["co0"] / (SF["cs0"] + SF["co0"]).where(lambda s: s > 0)
    Sb = SF[both & (q0 >= .5)].reset_index(drop=True)
    Sc = SF[both & (SF["do0"] <= SF["ds0"])].reset_index(drop=True)
    fits = {
        "a": fe_fit(SF, "dy", XA, "B", "clA"), "a_direct": fe_fit(SF, "dy", XD, "B", "clA"),
        "b": fe_fit(Sb, "dy", XA, "B", "clA"), "c": fe_fit(Sc, "dy", XA, "B", "clA"),
        "e": fe_fit(SI, "dy", XA, "B", "clI"), "e_direct": fe_fit(SI, "dy", XD, "B", "clI"),
        "f": fe_fit(SF[SF["flat"] == 0].reset_index(drop=True), "dy", XA, "B", "clA"),
        "g_damage_direct": fe_fit(SF, "inc20", XD, "B", "clA"),
        "h_settingA": fe_fit(SF, "dy", XA, "A", "clA"),
    }
    for sd in PSEUDO_SEEDS:
        fits[f"p{sd}"] = fe_fit(SF, "dy", [f"sp0_{sd}", f"spop_{sd}", "o0", "s1", "so1", "r2", "r3"], "B", "clA")
    out["fits"] = fits
    D0 = fits["a"]["s0"]
    for nm in ("a", "b", "c", "e", "f", "h_settingA"):
        r_ = fits[nm]
        print(f"BD-{nm:10s} Delta0 {f_(r_['s0'])} | beta_O0 {f_(r_['so0'])} | Delta1 {f_(r_['s1'])} | beta_O1 {f_(r_['so1'])}"
              f" | steps {r_['n_steps']}, storms {r_['n_storms']}", flush=True)
    for nm in ("a_direct", "e_direct", "g_damage_direct"):
        r_ = fits[nm]
        print(f"BD-{nm:16s} beta_S0 {f_(r_['s0'])} | beta_O0 {f_(r_['o0'])} | beta_S1 {f_(r_['s1'])} | beta_O1 {f_(r_['o1'])}", flush=True)
    for sd in PSEUDO_SEEDS:
        print(f"BD-p seed {sd}: Delta_p {f_(fits[f'p{sd}'][f'sp0_{sd}'])}", flush=True)
    okA = D0 is not None and D0[1] > 0
    okB = fits["b"]["s0"] is not None and fits["b"]["s0"][0] > 0
    okC = fits["c"]["s0"] is not None and fits["c"]["s0"][0] > 0
    p0 = fits["p0"]["sp0_0"]
    okP = D0 is not None and p0 is not None and (p0[1] <= 0 <= p0[2] or p0[0] < D0[0] / 2)
    est = okA and okB and okC and okP
    out["reading"] = {"BD_a": okA, "BD_b": okB, "BD_c": okC, "BD_p": okP, "established": est,
                      "negative_significant": bool(D0 is not None and D0[2] < 0)}
    out["describe"] = {
        "share_steps_other_state_ring0": float((SF["co0"] > 0).mean()), "share_steps_other_state_ring1": float(SF["no1"].mean()),
        "share_steps_both_ring0": float(both.mean()),
        "Sb_steps": int(len(Sb)), "Sb_storms": int(Sb["clA"].nunique()), "Sc_steps": int(len(Sc)), "Sc_storms": int(Sc["clA"].nunique()),
        "mean_customers_s0_o0_both": [float(SF.loc[both, "cs0"].mean()), float(SF.loc[both, "co0"].mean())],
        "mean_distance_s0_o0_both": [float(SF.loc[both, "ds0"].mean()), float(SF.loc[both, "do0"].mean())],
        "share_flat_steps": float(SF["flat"].mean())}
    print("BD reading:", out["reading"], flush=True)
    print("describe:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["describe"].items()}, flush=True)
    (RES / "congestion_border.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if _ARGS[:1] == ["analyse"]:
        analyse(pd.read_parquet(BSTEPS))
    elif _ARGS[:1] == ["smoke"]:
        A = build([int(a) for a in _ARGS[1:]], smoke=True)
        print("smoke:", A.shape, "| non-finite cells", int((~np.isfinite(A.drop(columns=["ds0", "do0"]).to_numpy())).sum()),
              "| steps with an other-state part, ring 0", round(float((A["co0"] > 0).mean()), 3), "ring 1", round(float(A["no1"].mean()), 3),
              "| pseudo split non-empty (seed 0)", round(float(((A["sp0_0"] > 0) | (A["op0_0"] > 0)).mean()), 3), flush=True)
        check_cache(A, n=len(A))
    else:
        A = build([int(a) for a in _ARGS] or list(range(2018, 2026)))
        if check_cache(A):
            A.to_parquet(BSTEPS)
            analyse(A)
        else:
            print("CHECK FAILED: step table differs from the D2 table; no readings", flush=True)
