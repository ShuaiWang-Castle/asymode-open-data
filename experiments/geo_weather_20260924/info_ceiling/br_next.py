"""Real crews in a year whose records no longer name the vehicle: the roster comes from the year before (notes/NEXT_YEAR_SCOPE_20261226_ZH.md).

    python -I br_next.py load <tag> <zip file>          e.g. occ2026: the new format -> one file of arrays per company; prints counts of rows only
    python -I br_next.py roster <prior tag>             e.g. occ2025: which sets form a crew pool, and the share of its weekday crews that it keeps at weekends
    python -I br_next.py days <tag> <prior tag>         e.g. occ2026: pool-days without vehicles; prints counts of rows, companies and pools only
    python -I br_next.py read <tag> <prior tag> [out.json]

Repair without a vehicle code: the rows of one set of consumer units that end in the same second (several calls about one fault), known from its first
call. Crew pools and rosters as in br_panel.py and br_parts.py, from the prior year alone; pool-days, usual levels, weekends and holidays as there.
  read   log hours of a pool-day on log(1 / roster) times weekend, given pool effects, a weekend effect that all pools share and the log size of
         the day; weights are faults; the larger standard error of clustering by company and by pool and week. A queue: the wait grows, the work does
         not; every repair slower: both grow alike. "half": half the elasticity of the wait minus that of the work, above zero = closer to a queue.
         Rosters change from year to year, which shrinks all elasticities by the same factor and leaves the sign of "half" alone."""
import io, json, os, sys, zipfile
from datetime import date
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import br_crews as K
import br_panel as B

DATA = Path(os.environ.get("BR_DATA", B.DATA)); lg = np.log


def year(tag): y = int(tag[3:7]); return y, (date(y + 1, 1, 1) - date(y, 1, 1)).days


def load(tag, archive):
    """The format from January 2026 on: no vehicle; the minutes until a crew left may be missing and are then what the other times leave of the whole."""
    import pandas as pd
    use = ["NomAgente", "CodMunicipioIBGE", "CodConjUnidConsumidora", "DthIniOcorrencia", "DthFimOcorrencia", "DscInterrupcaoAssociada", "DscFatoGeradorTipo", "NumTempoPreparacao", "NumTempoDeslocamento", "NumTempoExecucao"]; y = year(tag)[0]; t0 = np.datetime64(f"{y}-01-01"); out = DATA / tag; out.mkdir(parents=True, exist_ok=True); A, P, n, every = {}, {}, 0, {}; num = lambda c: pd.to_numeric(c.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce").to_numpy(np.float64); who = lambda c: pd.to_numeric(c, errors="coerce").fillna(-1).to_numpy(np.int32); none = derived = 0  # noqa: E731
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as f:
        for D in pd.read_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), sep=";", dtype=str, usecols=use, keep_default_na=False, on_bad_lines="skip", chunksize=400_000):
            n += len(D); a, b = (((pd.to_datetime(D[k], errors="coerce").to_numpy() - t0) / np.timedelta64(1, "s") / 60).astype(np.float64) for k in ("DthIniOcorrencia", "DthFimOcorrencia")); p, r, w = (num(D[k]) for k in ("NumTempoPreparacao", "NumTempoDeslocamento", "NumTempoExecucao")); miss = ~np.isfinite(p); p = np.where(miss, b - a - r - w, p); ok = np.isfinite(a) & np.isfinite(p) & np.isfinite(r) & np.isfinite(w); none += int((~ok).sum()); derived += int((miss & ok).sum()); kind = D.DscFatoGeradorTipo.str.strip().str.upper().to_numpy()
            R = dict(set=who(D.CodConjUnidConsumidora), city=who(D.CodMunicipioIBGE), start=a, end=b, prep=p.astype(np.float32), travel=r.astype(np.float32), work=w.astype(np.float32), cause=np.where(kind == "PROGRAMADA", 7, 0).astype(np.int8), outage=(D.DscInterrupcaoAssociada.str.strip().str.upper() == "SIM").to_numpy())
            for nm, k in D.groupby("NomAgente").indices.items(): i = A.setdefault(nm.strip(), len(A)); every[i] = every.get(i, 0) + len(k); k = k[ok[k]]; P.setdefault(i, []).append({q: v[k] for q, v in R.items()})
    J = dict(tag=tag, rows=n, agents=list(A), jobs={}, all_rows=every, without_times=none, derived_preparation=derived, planned=0)
    for i, L in P.items(): R = {q: np.concatenate([x[q] for x in L]) for q in L[0]}; np.savez(out / f"{i:03d}.npz", **R); J["jobs"][i] = len(R["set"]); J["planned"] += int((R["cause"] == 7).sum())
    json.dump(J, open(out / "info.json", "w"), ensure_ascii=False, indent=0); print(tag, n, "rows,", len(A), "companies,", none, "without times,", derived, "with the wait taken from the other times,", J["planned"], "planned")


def roster(tag):
    """set -> pool of the prior year, and per pool the roster m, the overlap of its vehicle codes and its weekday crews"""
    K.DATA = B.DATA = DATA; f = K.days(tag); I = json.load(open(DATA / tag / "pools.json")); s = f["new"] / f["usual_new"]; pool, w, cell = f["pool"], f["new"], f["cell"]; we = (f["weekday"] >= 5).astype(float); C, S = np.maximum(f["crews"], 1), np.maximum(f["S"], 1); good = f["ok"] & (f["overlap"] < .25); ordinary = good & (s >= .7) & (s < 1.3); P = len(I); m = np.full(P, np.nan)
    for p in range(P):                                                                                                # exactly as in br_parts.main
        q, k = ordinary & (pool == p), good & (we == 0) & (pool == p)
        if we[q].sum() >= 5 and k.sum() >= 15: m[p] = np.exp(K.ols(lg(C[q]), [we[q], lg(S[q])], w[q], cell[q], cell[q])[0][0])
    crews = np.array([np.median(C[(pool == p) & (we == 0) & (f["new"] > 0)]) for p in range(P)]); T = year(tag)[1] * 24; at = {(i["index"], i["pool"]): j for j, i in enumerate(I)}; SET, POOL, CO = [], [], []
    for i in sorted({k[0] for k in at}):
        Q = B.repairs(dict(np.load(DATA / tag / f"{i:03d}.npz")), T); lab = B.pools(Q["s"], Q["v"]); u, j = np.unique(Q["s"], return_index=True)
        for a, b in zip(u, lab[j]):
            if (i, int(b)) in at: SET.append(int(a)); POOL.append(at[i, int(b)]); CO.append(i)
    np.savez(DATA / tag / "roster.npz", set=np.array(SET), pool=np.array(POOL), company=np.array(CO), m=m, overlap=np.array([i["overlap"] for i in I]), crews=crews, utility=np.unique([i["utility"] for i in I], return_inverse=True)[1]); print(tag, P, "pools,", int(np.isfinite(m).sum()), "with a roster, quantiles", np.round(np.nanquantile(m, [.1, .5, .9]), 2), "|", len(SET), "sets,", len(set(SET)), "different")


def repairs(R, T):
    """usable rows, merged to repairs without looking at the vehicle"""
    m = (R["cause"] != 7) & (R["prep"] >= 0) & (R["travel"] >= 0) & (R["work"] >= 0) & (R["travel"] + R["work"] > 0) & (R["start"] >= 0) & (R["start"] < T * 60); a, s = R["start"][m], R["set"][m]; l = a + R["prep"][m]; r = l + R["travel"][m]; e = r + R["work"][m]; o = np.lexsort((a, e, s)); a, l, r, e, s = (x[o] for x in (a, l, r, e, s))
    if len(a) == 0: return None
    f = np.flatnonzero(np.r_[True, (s[1:] != s[:-1]) | (e[1:] - e[:-1] > .02)]); low = lambda x: np.minimum.reduceat(x, f); return dict(a=low(a), l=low(l), r=low(r), e=np.maximum.reduceat(e, f), s=s[f], rows=int(m.sum()))


def days(tag, prior, SHIFT=B.SHIFT):
    """pool-days of the new year; a set belongs to the pool that it had in the prior year. Prints counts only."""
    M = np.load(DATA / prior / "roster.npz"); to = dict(zip(M["set"].tolist(), M["pool"].tolist())); y, N = year(tag); T = N * 24; J = json.load(open(DATA / tag / "info.json")); X, seen, lost, rows, timed = {}, 0, 0, 0, {}; hol = np.isin(np.arange(N), B.holidays(y)); wd = np.where(hol, 7, (np.arange(N) + date(y, 1, 1).weekday()) % 7); L = []
    for i, _ in enumerate(J["agents"]):
        g = DATA / tag / f"{i:03d}.npz"
        if not g.exists(): continue
        Q = repairs(dict(np.load(g)), T)
        if Q is None: continue
        rows += Q["rows"]; p_ = np.array([to.get(int(k), -1) for k in np.unique(Q["s"])])[np.unique(Q["s"], return_inverse=True)[1]]; seen += int((p_ >= 0).sum()); lost += int((p_ < 0).sum())
        for p in np.unique(p_[p_ >= 0]): z = p_ == p; X.setdefault(int(p), []).append(np.stack([Q[k][z] for k in "alre"], 1)); timed[int(p)] = min(timed.get(int(p), 1.0), J["jobs"][str(i)] / J["all_rows"][str(i)])
    for p in sorted(X):
        a, l, r, e = np.concatenate(X[p]).T
        if len(a) < B.LEAST * .75: continue
        cap = lambda x: np.minimum(x, np.percentile(x, 99.9)); W, D, V, H = cap(l - a), cap(r - l), cap(e - r), cap(e - a); d = ((a / 60 - SHIFT) // 24).astype(int); u = (d >= 0) & (d < N); cnt = np.bincount(d[u], minlength=N).astype(float); A = lambda x: np.bincount(d[u], x[u], minlength=N) / np.maximum(cnt, 1) / 60; edge = (np.arange(N) * 24 + SHIFT) * 60.0; left = np.searchsorted(np.sort(a), edge) - np.searchsorted(np.sort(l), edge); L.append(np.stack([np.full(N, p), np.arange(N), wd, cnt, left, A(H), A(W), A(D), A(V), np.full(N, np.percentile(a, 99.99) // 1440), np.full(N, timed[p])], 1))
    np.savez(DATA / tag / f"next_{prior}.npz", x=np.concatenate(L), names=np.array("pool day weekday new left hours wait travel work last timed".split())); print(tag, "after", prior, "|", rows, "usable rows,", seen + lost, "repairs,", seen, "in known sets |", len(L), "pools with enough repairs")


def read(tag, prior, out=None, least=3):
    Z = np.load(DATA / tag / f"next_{prior}.npz"); M = np.load(DATA / prior / "roster.npz"); f = {str(k): Z["x"][:, i] for i, k in enumerate(Z["names"])}; pool, day = f["pool"].astype(int), f["day"].astype(int); N = year(tag)[1]; ut = M["utility"][pool]; m = M["m"][pool]; cell = pool * 12 + np.minimum(day * 12 // N, 11); live = (day >= 3) & (day < f["last"] - 5); live &= day >= day[(f["new"] > 0)].min() + 3; usual = np.ones(len(day))
    for c in np.unique(cell[live]): usual[cell == c] = max(np.median(f["new"][(cell == c) & live]), 1)
    s = f["new"] / usual; S = np.maximum(f["new"] + f["left"], 1); w = f["new"]; we = (f["weekday"] >= 5).astype(float); H = np.maximum(f["hours"], .01); use = live & (f["new"] >= least) & (f["hours"] > 0) & np.isfinite(m) & (M["overlap"][pool] < .25) & (M["crews"][pool] >= 3); thin = -lg(np.nan_to_num(m, nan=1.0)); P = pool.max() + 1; tau, kap = np.ones(P), np.zeros(P)
    for p in np.unique(pool[use]):
        k = use & (we == 0) & (pool == p)
        if k.sum() >= 15: u = S[k].mean(); t = K.line(S[k] / u, H[k], w[k]); tau[p], kap[p] = t[0], t[1] / u
    t, k = tau[pool], kap[pool]; law = lg((t + k * S * np.exp(thin)) / (t + k * S)); Y = {n: lg(np.maximum(f[n], 1 / 60)) for n in ("wait", "travel", "work")} | dict(hours=lg(H))

    def fit(y, z, X, level=1.96):
        b, V = K.ols(y[z], [x[z] for x in X], w[z], pool[z], ut[z]); _, V2 = K.ols(y[z], [x[z] for x in X], w[z], pool[z], pool[z] * 60 + day[z] // 7); return [K.ci(b[j], np.sqrt(max(V[j, j], V2[j, j])), level) for j in range(len(X))]

    def table(z, d=we, extra=()):
        X = [d * thin, d, lg(S), *extra]; g = lambda y, level=1.96: fit(y, z, X, level)[0]; R = {n: g(y) for n, y in Y.items()}; R["half"], R["work90"], R["wait_minus_work"], R["law"], R["gap90"] = g(Y["wait"] / 2 - Y["work"]), g(Y["work"], 1.645), g(Y["wait"] - Y["work"]), g(d * law), g(Y["hours"] - d * law, 1.645); return R | dict(common={n: fit(y, z, X)[1] for n, y in Y.items()}, size={n: fit(y, z, X)[2] for n, y in Y.items()}, days=int(z.sum()), special_days=int(d[z].sum()))
    false = np.isin(f["weekday"], (3, 4)).astype(float); O = dict(tag=tag, prior=prior, pools=len(np.unique(pool[use])), utilities=len(np.unique(ut[use])), faults=int(w[use].sum()), last_day=int(day[use].max()), roster=np.nanquantile(M["m"][np.unique(pool[use])], [.1, .5, .9]).tolist(), hours={n: float(np.average(f[n][use & (we == 0)], weights=w[use & (we == 0)])) for n in ("wait", "travel", "work", "hours")})
    O["all days"] = table(use); O["busy days (1.5 times the usual faults)"] = table(use & (s >= 1.5)); O["other days"] = table(use & (s < 1.5)); O["companies with times on 80% of their rows"] = table(use & (f["timed"] >= .8)) | dict(utilities=len(np.unique(ut[use & (f["timed"] >= .8)])), pools=len(np.unique(pool[use & (f["timed"] >= .8)]))); O["company weekend effects"] = table(use, extra=[we * (ut == c) for c in np.unique(ut[use])[1:]]); O["false weekend, Thursday and Friday"] = table(use & (f["weekday"] < 5) & (f["weekday"] >= 1), d=false)
    A, BU, PL = O["all days"], O["busy days (1.5 times the usual faults)"], O["false weekend, Thursday and Friday"]; O["passed"] = dict(primary=bool(A["half"][1] > 0), wait=bool(A["wait"][1] > 0), busy=bool(BU["wait"][1] > 0), work_within=bool(max(abs(A["work90"][1]), abs(A["work90"][2])) < .15), placebo=bool(max(abs(PL["wait"][1]), abs(PL["wait"][2])) < .2)); r = lambda v: "%6.3f [%6.3f, %6.3f]" % tuple(v)
    print(tag, "roster of", prior, "|", O["pools"], "pools of", O["utilities"], "utilities,", O["faults"], "repairs, last day", O["last_day"], "| roster 10/50/90%", np.round(O["roster"], 2), "| weekday hours", {k_: round(v, 2) for k_, v in O["hours"].items()})
    for nm in ("all days", "busy days (1.5 times the usual faults)", "other days", "companies with times on 80% of their rows", "company weekend effects", "false weekend, Thursday and Friday"): R = O[nm]; print("  %-40s wait %s drive %s work %s hours %s\n  %-40s half the wait minus the work %s | work (90%%) %s, wait minus work %s, law says %s, recorded minus law (90%%) %s" % (nm, *(r(R[n]) for n in ("wait", "travel", "work", "hours")), "%d days, %d special" % (R["days"], R["special_days"]), r(R["half"]), r(R["work90"]), r(R["wait_minus_work"]), r(R["law"]), r(R["gap90"])))
    print("  ", O["passed"])
    if out: Path(out).write_text(json.dumps(O, indent=1) + "\n")


if __name__ == "__main__": dict(load=load, roster=roster, days=days, read=read)[sys.argv[1]](*sys.argv[2:])
