"""Do the three asymmetries help where many customers nearby are out? (notes/LOADED_STORMS_SCOPE_20261224_ZH.md)

  python loaded_storms.py pick           storms of the frame that were never drawn, thinned by warnings only, and their forecasts with many loaded counties
  python loaded_storms.py build <i> <n>  storm by storm in the random order of the draw (functions of new_storms.py)
  python loaded_storms.py features       model inputs of the storms that are built
  python loaded_storms.py read           the registered reading (once) -> results/v1/info_ceiling/loaded_storms.json
  (the same primary reading for the literal equation: one_equation.py loaded)

A county is loaded at a forecast origin if at least 1% of its customers are out and over 0.5% of the customers 50-150 km away are out, both in the
hour before the origin. A forecast (storm and origin) is scored if at least five of the storm's counties are loaded. The choice of a forecast uses
nothing after its own origin. The models are the frozen five-fold models of the US panel; nothing is trained."""
from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

import new_storms as N
from new_storms import EXP, INTERIM, ORIGINS, OUT, REG

DIR = OUT / "loaded"
OWN, NEAR, MIN_COUNTIES, APART_H, SEED = .01, .005, 5, 216, 20261225


def frame() -> pd.DataFrame:
    """Never drawn, clear of every storm drawn before (no common family; no county in common within 16 days); then the largest first by customers under warnings, and a storm is kept if no kept storm shares a county with it within the 216 hours of a window."""
    d = pd.read_parquet(OUT / "draws.parquet"); col = [c for c in d.columns if c.startswith("tr")][0]; dom = pd.read_parquet(OUT / "system_counties.parquet").groupby("system").fips.apply(set).to_dict(); new = pd.read_parquet(N.NEW / "draws.parquet")
    D = pd.concat([d[d[col] == "D"][["system", "family", "window_start"]], new[["system", "family", "window_start"]]]); U = d[(d[col] == "U") & ~d.used & ~d.blocked_by_C & ~d.system.isin(new.system)].copy(); fam = set(D.family); h = lambda v: v.to_numpy("datetime64[h]").astype(int); W, sets, keep = h(D.window_start), [dom[s] for s in D.system], []  # noqa: E731
    for s, f, w in zip(U.system, U.family, h(U.window_start)): keep.append(f not in fam and not any(dom[s] & sets[k] for k in np.nonzero(np.abs(W - w) <= 16 * 24)[0]))
    U = U[keep]; t, last, ok = h(U.origin), {}, np.zeros(len(U), bool)
    for i in np.argsort(-U.M.to_numpy(), kind="stable"):
        F = dom[U.system.iloc[i]]
        if all(abs(t[i] - v) >= APART_H for f in F for v in last.get(f, ())):
            ok[i] = True
            for f in F: last.setdefault(f, []).append(t[i])
    print("never drawn and clear of earlier draws", len(U), "| after thinning by warnings", int(ok.sum())); return U[ok & U.regime.isin(REG).to_numpy()], dom


def pick() -> None:
    import gates as GT
    from frame_common import counties
    U, dom = frame(); c = counties(); c = c[c.customers > 0].reset_index(drop=True); ix = {f: i for i, f in enumerate(c.fips)}; cu = c.customers.to_numpy(float); la, lo = np.radians(c.lat.to_numpy()), np.radians(c.lon.to_numpy()); cm, rows = GT.CMask(), []
    km = 2 * 6371 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2, 0, 1))); K = ((km > 50) & (km <= 150)).astype(np.float32); hour = pd.Timedelta(hours=1)
    for y in sorted(set(U.origin.dt.year)):
        q = U[U.origin.dt.year == y]; need = pd.DatetimeIndex(sorted({o + (d - 1) * hour for o in q.origin for d in ORIGINS})); parts = []
        for yy in sorted(set(need.year)): e = pd.read_parquet(INTERIM / f"eaglei_outages_{yy}.parquet", columns=["fips", "ts", "customers_out"], filters=[("ts", ">=", need.min()), ("ts", "<", need.max() + hour)]); parts.append(e[e.ts.dt.floor("h").isin(need) & e.customers_out.notna()])
        e = pd.concat(parts, ignore_index=True); e["fips"] = e.fips.astype(str).str.zfill(5); e = cm.drop(e); e["h"] = e.ts.dt.floor("h"); g = e.groupby(["fips", "h"]).customers_out.sum() / 4; g = g[g.index.get_level_values(0).isin(ix)]; hx = {h: i for i, h in enumerate(need)}
        M = np.zeros((len(c), len(need)), np.float32); M[[ix[a] for a in g.index.get_level_values(0)], [hx[b] for b in g.index.get_level_values(1)]] = g.to_numpy(); P = np.clip(M / cu[:, None], 0, 1); R = (K @ M) / np.maximum(K @ cu[:, None], 1)
        for s, o in zip(q.system, q.origin):
            fs = [f for f in sorted(dom[s]) if f in ix]; i = np.array([ix[f] for f in fs])
            for d in ORIGINS: k = hx[o + (d - 1) * hour]; m = (P[i, k] >= OWN) & (R[i, k] >= NEAR); rows += [(s, d, f) for f, v in zip(fs, m) if v] if m.sum() >= MIN_COUNTIES else []
    L = pd.DataFrame(rows, columns=["system", "d", "fips"]); g = U[U.system.isin(L.system)].copy(); g["pi"] = 1.0; g["rank"] = np.random.default_rng(SEED).permutation(len(g)); DIR.mkdir(exist_ok=True); assert not (DIR / "draws.parquet").exists(), "picked once"
    g.sort_values("rank")[["rank", "system", "regime", "family", "origin", "window_start", "pi", "M", "season", "compound", "region", "period", "used"]].to_parquet(DIR / "draws.parquet", index=False); L.to_parquet(DIR / "forecasts.parquet", index=False)
    n = L.groupby(["system", "d"]).size(); rec = dict(rule=dict(own=OWN, nearby=NEAR, counties=MIN_COUNTIES, hours_apart=APART_H, seed=SEED), storms=len(g), families=int(g.family.nunique()), by_regime=g.regime.value_counts().to_dict(), forecasts=len(n), rows=len(L), by_origin=L.groupby("d").system.nunique().to_dict(), order=g.sort_values("rank").system.tolist(), loaded={s: {str(d): int(v) for d, v in n[s].items()} for s in sorted(g.system)})
    (EXP / "data_provenance" / "loaded_storms.json").write_text(json.dumps(rec, indent=1) + "\n"); print({k: rec[k] for k in ("storms", "families", "by_regime", "forecasts", "rows", "by_origin")})


def build(i="0", n="1") -> None:
    """Every loaded county that passes the gates is taken with certainty; the others as in the panel design (they serve the literal equation, whose neighbours' outages move)."""
    g = pd.read_parquet(DIR / "draws.parquet").sort_values("rank"); L = pd.read_parquet(DIR / "forecasts.parquet").groupby("system").fips.apply(set).to_dict(); B = N.Builder(DIR); SC = B.SC

    def sample(s, d, W):
        c = SC.sample_one(s, d, W); m = c.gated & c.fips.isin(L[s]); c.loc[m, "sampled"] = True; c.loc[m, "pi_c"] = 1.0; return c
    B.SC = SimpleNamespace(gate_domain=SC.gate_domain, sample_one=sample)
    for k, s in zip(g["rank"], g.system):
        if k % int(n) == int(i): r = B.one(s); print(time.strftime("%H:%M:%S"), k, r, flush=True)


def rows_of(data: str):
    """Rows of the reading: loaded counties of the picked forecasts, by the values of the built panel."""
    import screen
    from post_onset import etr
    z = np.load(OUT / f"features_{data}.npz"); F0 = {k: z[k] for k in z.files}; sy, fi = F0["system"].astype(str), F0["fips"].astype(str); L = set(zip(*(pd.read_parquet(DIR / "forecasts.parquet")[c] for c in ("system", "d", "fips")))); Y0, To, ok, near = [], [], [], []
    for d in ORIGINS:
        Fs = screen.shift_origin(F0, d); y, m, y0 = Fs["y"].astype(float), Fs["m"].astype(float), Fs["y0"].astype(float); b = screen.attach_burden(Fs, data, d, "real")["burden"][:, 1]
        Y0.append(y0); To.append(etr(np.where(m > 0, y, np.inf), y0, .1, 48)); near.append(b); ok.append(np.array([(s, d, f) in L for s, f in zip(sy, fi)]) & (y0 >= OWN) & (b >= NEAR) & (m[:, :48].sum(1) > 0))
    return F0, Y0, np.concatenate(To), np.concatenate(ok), np.concatenate(near)


def reading(names, primary, secondary, extra=None, data="v1H"):
    """Mean over the five fold models of |forecast - record| of the 90% restoration time; every row counts once; storm families resampled within regime, 2,000 draws."""
    from evidence import t90_of
    from probe import B, BOOT_SEED
    F0, Y0, T, ok, near = rows_of(data); reg, fam = F0["regime"].astype(str), F0["family"].astype(str); R, G0, O = np.tile(reg, 4), np.tile(fam, 4), np.repeat(ORIGINS, len(reg)); A, S, V = {}, {}, {}
    for name in names:
        t = np.concatenate([np.stack([t90_of(p.astype(float), Y0[j]) for p in N.rollout(F0, data, name, d)]) for j, d in enumerate(ORIGINS)], 1) if extra is None or name not in extra else extra[name](F0, Y0, data); A[name], S[name], V[name] = np.abs(t - T).mean(0), (T - t).mean(0), np.abs(t - T); ok &= ~np.isnan(A[name]); print(name, "forecast", flush=True)
    keys = sorted(set(zip(R[ok], G0[ok]))); gid = {k: j for j, k in enumerate(keys)}; G = np.array([gid.get(k, -1) for k in zip(R, G0)]); rng = np.random.default_rng(BOOT_SEED); C = np.zeros((B, len(keys)))
    for r in REG:
        js = np.array([gid[k] for k in keys if k[0] == r], int)
        if len(js): C[:, js] = rng.multinomial(len(js), np.full(len(js), 1 / len(js)), size=B)
    tot = lambda v, s: np.bincount(G[s], v[s], len(keys)); q3 = lambda p, x: [float(p), *map(float, np.nanquantile(x, [.025, .975]))]; one = np.ones(len(T))  # noqa: E731

    def lower(a, b, s): p, q = tot(a, s), tot(b, s); x, y = C @ p, C @ q; d = 1 - x / np.where(y > 0, y, np.nan); return q3(1 - p.sum() / q.sum(), d), float(min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (B + 1)))

    def mean(v, s): p, q = tot(v, s), tot(one, s); return q3(p.sum() / q.sum(), (C @ p) / np.where(C @ q > 0, C @ q, np.nan))

    def diff(v, s): p, q = tot(v, s), tot(one, s); d = (C @ p) / np.where(C @ q > 0, C @ q, np.nan); return q3(p.sum() / q.sum(), d), float(min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (B + 1)))
    two = lambda D, n: (D[f"{n} s1"] + D[f"{n} s2"]) / 2; a, b = primary; v, p = lower(A[a], A[b], ok); size = lambda s: dict(rows=int(s.sum()), storms=int(len(set(G[s]))), recorded=float(T[s].mean()), beyond_window=float((T[s] > 48).mean()))  # noqa: E731
    res = dict(**size(ok), error={k: mean(x, ok) for k, x in A.items()}, early={k: mean(x, ok) for k, x in S.items()}, primary=v, primary_p=p, primary_passed=bool(v[1] > 0), secondary={})
    fam_ = {"early": lambda: diff(S[b] - S[a], ok), "inputs": lambda: lower(A[a], A["no inputs s1"], ok), "rates": lambda: lower(two(A, "AsymODE"), two(A, "no rates"), ok), "population": lambda: lower(A[a], A["no populations s1"], ok)}; fam_ = {k: fam_[k]() for k in secondary}; good = True
    for i, k in enumerate(sorted(fam_, key=lambda k: fam_[k][1])): good = good and fam_[k][1] < .05 / (len(fam_) - i); res["secondary"][k] = dict(value=fam_[k][0], p=fam_[k][1], passed=bool(good and fam_[k][0][0] > 0))
    cells = {"nearby 0.5-5%": near < .05, "nearby over 5%": near >= .05, **{f"origin {o}": O == o for o in ORIGINS}, **{f"regime {r}": R == r for r in REG}}; res["cells"] = {}
    for n in names:
        if n == a or (n.startswith("AsymODE") and a.startswith("AsymODE")): continue
        o = a if n.endswith("s1") or f"AsymODE {n[-2:]}" not in A else f"AsymODE {n[-2:]}"; res["cells"][n] = {c: dict(**size(ok & s), asymode=mean(A[o], ok & s)[0], control=mean(A[n], ok & s)[0], lower_by=lower(A[o], A[n], ok & s)[0], early=dict(asymode=mean(S[o], ok & s), control=mean(S[n], ok & s))) for c, s in {"all": ok, **cells}.items() if (ok & s).sum() > 9}
    k = tot(one, ok); e = lambda D: tot(D, ok) / np.maximum(k, 1); x, y = e(A[a]), e(A[b]); res["storms_count_once"] = q3(1 - x.sum() / y.sum(), 1 - (C @ x) / (C @ y)); order = np.argsort(-(tot(A[b], ok) - tot(A[a], ok)))[:2]; res["without_two_most_helpful_storms"] = lower(A[a], A[b], ok & ~np.isin(G, order))[0]
    res["by_fold_model"] = [float(1 - V[a][k][ok].sum() / V[b][k][ok].sum()) for k in range(len(V[a]))]; f = lambda v: "%.1f%% [%.1f, %.1f]" % tuple(100 * u for u in v); print("storms", res["storms"], "rows", res["rows"], "| PRIMARY", a, "against", b, "error lower by", f(v), "PASSED" if res["primary_passed"] else "NOT passed")
    for k, u in res["secondary"].items(): print("  %-12s %s  p %.4f  %s" % (k, f(u["value"]) if k != "early" else "%.1f h [%.1f, %.1f]" % tuple(u["value"]), u["p"], "passed" if u["passed"] else "not passed"))
    return res


def read() -> None:
    from forecast_table import ARMS
    out = N.EXP / "results/v1/info_ceiling/loaded_storms.json"; assert not out.exists(), "read once"
    out.write_text(json.dumps(reading(list(ARMS), ("AsymODE s1", "none s1"), ("early", "inputs", "rates", "population")), indent=1) + "\n")


if __name__ == "__main__":
    {"pick": pick, "build": build, "features": lambda: N.features(DIR, "v1H"), "read": read}[sys.argv[1]](*sys.argv[2:])
