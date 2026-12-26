"""Registered (notes/UTILITY_REPORTS_SCOPE_20261223_ZH.md): with the same number of repairs, do more people end a storm's outages sooner?
Event reports that one US utility must file with the Oregon Public Utility Commission after each major event (docket RE 107, 2013 on). Each report gives the
sustained interruptions N (repairs), customers interrupted A, customer-minutes lost, and often the people who worked and the material used.

The work is split so that nobody sees outcome and crews side by side before the table is frozen:
  power              what a set of n reports could detect (simulation, no data)
  fetch  re107       downloads the reports listed in data_provenance/regulator_reports_files.json to data/raw/reg_reports/ (not in the repository)
  table  <dir>       parses N, A, customer-minutes and dates of every pdf; prints only whether they agree with each other, never the values
  people <dir>       prints the passages on people and material with every other number hidden; the counts go by hand into results/.../reg_crews_people.json
  freeze <dir>       joins both, applies the rules of the note, writes results/.../reg_crews_table.json (committed before the reading); prints counts only
  smoke              the reading on made-up storms (checks the code)
  read               the registered readings, once

usage: python reg_crews.py power | fetch <docket> | smoke | read;   python -I reg_crews.py table|people|freeze <dir>
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results" / "v1" / "info_ceiling"
MIN_N, MIN_REPORTS = 20, 20                                                              # smallest storm (interruptions) and smallest number of storms for a reading


# ---------------------------------------------------------------- getting and reading the reports
def fetch(docket):
    import ssl, time, urllib.request, certifi  # noqa: E401
    root = Path(__file__).resolve().parents[3]; L = json.loads((root / "experiments/geo_weather_20260924/data_provenance/regulator_reports_files.json").read_text())[docket]; to = root / "data" / "raw" / "reg_reports" / docket; to.mkdir(parents=True, exist_ok=True); ctx = ssl.create_default_context(cafile=certifi.where())
    for f in L["files"]:
        q = to / f["file"]
        if q.exists() and q.stat().st_size == f["bytes"]: continue
        for wait in (5, 20, None):                                                          # three tries per file, then stop: the server is down or does not want us
            try: b = urllib.request.urlopen(L["url"].format(**f), timeout=45, context=ctx).read(); break
            except OSError:
                if wait is None: raise
                time.sleep(wait)
        assert b[:5] == b"%PDF-" and len(b) == f["bytes"], f["file"]; q.write_bytes(b); time.sleep(1)
    print(docket, sum((to / f["file"]).exists() for f in L["files"]), "of", len(L["files"]), "files present")


def text(path):
    from pypdf import PdfReader
    r = PdfReader(str(path))
    if r.is_encrypted: r.decrypt("")
    clean = lambda t: re.sub(r"[^\S\n]+", " ", re.sub(r"[\u2010-\u2015]", "-", unicodedata.normalize("NFKC", t)))  # noqa: E731   (odd spaces, hyphens and ligatures)
    return [clean(p.extract_text() or "") for p in r.pages]


NUM, COLS = r"([\d,]+(?:\.\d+)?)", r"((?: +[\d,]+)+)"                                      # one number; one number per region (reports up to early 2015), added up
SUM = dict(N=[r"# ?(?:Interruptions|Outages)\s+\(sustained\)\s*" + NUM, r"Sustained Interruptions" + COLS], A=[r"Total Customers?\s+Interrupted\s+\(sustained\)\s*" + NUM, r"Customers Sustained" + COLS],
           cml=[r"Total Customer Minutes\s+Lost\s*" + NUM, r"Customer Minutes Lost" + COLS], caidi=[r"\n(?:I )?CAIDI\d?\s+" + NUM])
ROW = re.compile(r"^[A-Z][A-Za-z]\s+(.+?)\s+([\d,]+)\s+(\d+)%\s+([\d,]+)\s+([\d,]+)\s+[\d,]+\s", re.M)       # area, customers off, %, customer-minutes, interruptions


def parse(path, event=0):
    """event: which summary, for a report on two events"""
    P = text(path); T = "\n".join(P); f = lambda s: sum(float(x.replace(",", "")) for x in s.split()); out = dict(file=path.name, pages=len(P), characters=len(T))  # noqa: E731
    for k, pats in SUM.items():
        m = next((m for p in pats if (m := list(re.finditer(p, T)))), None); out[k] = f(m[event].group(1)) if m else None
    out["areas"] = [dict(area=a.strip(), A=f(b), cml=f(c), N=f(d)) for a, b, _, c, d in ROW.findall(T)]
    d = re.search(r"Event Date:?\s*(.+)", T); out["dates"] = d.group(1).strip() if d else None
    c = re.search(r"Primary Cause:?\s*(.+)", T); out["cause"] = c.group(1).strip() if c else None
    return out


def table(folder):
    R = [parse(p) for p in sorted(Path(folder).glob("*.pdf"))]
    for r in R:
        full = all(r[k] for k in ("N", "A", "cml", "caidi")); same = full and abs(r["cml"] / r["A"] / r["caidi"] - 1) < .02; tot = [a for a in r["areas"] if r["A"] and abs(a["A"] - r["A"]) < 1.5 and abs(a["cml"] - r["cml"]) < 1.5]
        print(f"{r['file']}: {r['pages']} pages, {r['characters']} characters | summary complete {full} | minutes / customers = CAIDI {same} | {len(r['areas'])} area rows, summary found among them {bool(tot)} and with the same repairs {bool(tot and tot[0]['N'] == r['N'])} | large enough {bool(r['N'] and r['N'] >= MIN_N)} | {re.sub('[0-9]', '#', r['dates'] or '-')[:40]} | cause {re.sub('[0-9]', '#', r['cause'] or 'not stated')[:60]}")
    return R


PEOPLE = re.compile(r"\b(crews?|crewm[ae]n|personnel|employees?|contractors?|line(?:m[ae]n|workers?)|workers?|people|staff|journeym[ae]n|foreman|troublem[ae]n|estimators?|mutual|poles?|transformers?|crossarms?|conductor|line feet|spans?|TOTAL|logistics|mechanic|wirem[ae]n|flaggers?|trimmers?|tree|patrolman|inspectors?|engineer|relay|foremen)\b", re.I)
HIDE = re.compile(r"\b(customers?|minutes?|hours?|hrs?|a\.?m|p\.?m|SAIDI|SAIFI|CAIDI|percent)\b|%|\$", re.I)


def people(folder):
    """Sentences and table lines that name people or material. A line that also names customers, minutes, hours or times is shown with its digits hidden."""
    for p in sorted(Path(folder).glob("*.pdf")):
        print("=====", p.name); T = "\n".join(t for t in text(p) if "SSC by" not in t and "Customer Analysis" not in t)
        for s in re.split(r"(?<=[a-z\)]\.)\s+|\n(?=[^\n]{0,60}\d[^\n]{0,20}\n)|\n(?=[A-Z][a-z]+ [A-Z(])", T):
            s = " ".join(s.split())
            if s and PEOPLE.search(s): print("   ", (re.sub(r"\d", "#", s) if HIDE.search(s) else s)[:420])


def freeze(folder):
    """reg_crews_people.json: one entry per event with file, event (0, or 1 for the second event of a report), people, poles_transformers (null if not stated), weather (true / false),
    start, end, replaced_by (null, or the file of the amended report)."""
    import datetime as dt
    H = json.loads((RES / "reg_crews_people.json").read_text())["reports"]; out, last, g = [], None, -1; day = dt.date.fromisoformat
    for h in sorted(H, key=lambda h: (h["start"], h["file"], h["event"])):
        r = parse(Path(folder) / h["file"], h["event"]); full = all(r[k] for k in ("N", "A", "cml")); why = "amended later" if h["replaced_by"] else "not a storm" if not h["weather"] else "repairs, customers or minutes missing" if not full else "fewer than %d repairs" % MIN_N if r["N"] < MIN_N else "people not stated" if not h["people"] else None
        if last is None or (day(h["start"]) - last).days > 2: g += 1                    # storms: reports at most two days apart belong together
        last = max(last or day(h["end"]), day(h["end"])); out.append(dict(file=h["file"], event=h["event"], start=h["start"], end=h["end"], storm=g, why_out=why, N=r["N"], A=r["A"], H=round(r["cml"] / r["A"] / 60, 4) if full else None, c=h["people"], d=h["poles_transformers"], g=g))
    use = [r for r in out if r["why_out"] is None]; x, c = np.log([r["N"] for r in use]), np.log([r["c"] for r in use]); print(f"{len(out)} reports; left out: { {w: sum(r['why_out'] == w for r in out) for w in {r['why_out'] for r in out} - {None}} }; usable {len(use)} from {len({r['g'] for r in use})} storms, {sum(r['d'] is not None for r in use)} of them with material; correlation of log repairs and log people {np.corrcoef(x, c)[0, 1]:.2f}, spread of log people given repairs {(c - np.polyval(np.polyfit(x, c, 1), x)).std():.2f}")
    (RES / "reg_crews_table.json").write_text(json.dumps(dict(source="Oregon Public Utility Commission, docket RE 107", reports=out), indent=1) + "\n")


# ---------------------------------------------------------------- the readings
def ols(y, X): return np.linalg.lstsq(X, y, rcond=None)[0]


def reading(D, B=4000, seed=1):
    """D: arrays H (hours out per customer), N (repairs), c (people), d (poles and transformers, may be nan), g (storm: reports with overlapping dates share one)."""
    y, x, c, u = np.log(D["H"]), np.log(D["N"]), np.log(D["c"]), np.log((np.asarray(D["d"], float) + 1) / D["N"]); g = np.unique(D["g"], return_inverse=True)[1]; J = [np.flatnonzero(g == j) for j in range(g.max() + 1)]; rng = np.random.default_rng(seed)
    q = [np.concatenate([J[j] for j in rng.integers(0, len(J), len(J))]) for _ in range(B)]; one = np.ones(len(y)); out = dict(reports=len(y), storms=len(J)); ci = lambda v, a=.05: [float(np.quantile(v, a / 2)), float(np.quantile(v, 1 - a / 2))]  # noqa: E731
    for nm, X in (("with damage per repair", np.c_[one, x, c, u]), ("without it", np.c_[one, x, c])):
        ok = np.isfinite(X).all(1); b = ols(y[ok], X[ok]); Z = np.array([ols(y[i[ok[i]]], X[i[ok[i]]]) for i in q]); out[nm] = dict(reports=int(ok.sum()), repairs=[float(b[1]), *ci(Z[:, 1])], people=[float(b[2]), *ci(Z[:, 2])], sum=[float(b[1] + b[2]), *ci(Z[:, 1] + Z[:, 2])], people_spread_given_the_rest=float((X[ok][:, 2] - X[ok][:, [0, 1, *range(3, X.shape[1])]] @ ols(X[ok][:, 2], X[ok][:, [0, 1, *range(3, X.shape[1])]])).std()))
    out["line"] = line_errors(D, g); return out


def line_errors(D, g):
    """Leave one storm out: H = tau + kappa L with L = repairs per person against L = repairs; mean absolute error of log H, difference with a 90% interval over storms."""
    from scipy.optimize import nnls
    H, N, c = (np.asarray(D[k], float) for k in "HNc"); E = {}
    for nm, L in (("repairs per person", N / c * np.median(c)), ("repairs", N)):
        e = np.empty(len(H))
        for j in np.unique(g): tr = g != j; w = 1 / H[tr]; v, _ = nnls(np.c_[np.ones(tr.sum()), L[tr]] * w[:, None], H[tr] * w); e[~tr] = np.abs(np.log(np.maximum(v[0] + v[1] * L[~tr], 1e-3)) - np.log(H[~tr]))
        E[nm] = e
    d = E["repairs per person"] - E["repairs"]; s = np.array([d[g == j].sum() for j in np.unique(g)]); k = np.array([(g == j).sum() for j in np.unique(g)]); i = np.random.default_rng(2).integers(0, len(s), (4000, len(s))); z = s[i].sum(1) / k[i].sum(1)
    return {**{a: float(v.mean()) for a, v in E.items()}, "difference": [float(d.mean()), float(np.quantile(z, .05)), float(np.quantile(z, .95))]}


def show(r):
    f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
    print(f"{r['reports']} reports, {r['storms']} storms")
    for k in ("with damage per repair", "without it"): print(f"   {k}: {r[k]['reports']} reports | repairs {f(r[k]['repairs'])} | people {f(r[k]['people'])} | sum {f(r[k]['sum'])} | spread of log people given the rest {r[k]['people_spread_given_the_rest']:.2f}")
    print(f"   line, one storm left out: repairs per person {r['line']['repairs per person']:.3f}, repairs {r['line']['repairs']:.3f}, difference {f(r['line']['difference'])}")


# ---------------------------------------------------------------- simulation
def world(n, w, b, s, rng, a=.5, su=.3, noise=.25):
    """Hours = exp(u) x (repair time + waiting time in proportion to repairs per person) x noise; people follow the size (power a) and the difficulty u (power b), spread s."""
    x, u = rng.normal(0, 1, n), rng.normal(0, su, n); c = a * x + b * u + rng.normal(0, s, n); return dict(H=6 * np.exp(u + rng.normal(0, noise, n)) * (1 - w + w * np.exp(x - c)), N=300 * np.exp(x), c=150 * np.exp(c), d=300 * np.exp(x) * .2 * np.exp(.5 * u / su + rng.normal(0, .6, n)), g=np.arange(n))


def power(R=300, B=300):
    out = []
    for n in (20, 30, 40):
        for w in (0., .3, .5, .7):
            for b in (0., .5, 1.):
                for s in (.35, .55):
                    rng = np.random.default_rng(int(1000 * n + 100 * w + 10 * b + s * 100)); hit = {}; est = {}
                    for _ in range(R):
                        D = world(n, w, b, s, rng); y, x, c, u = np.log(D["H"]), np.log(D["N"]), np.log(D["c"]), np.log((D["d"] + 1) / D["N"]); I = rng.integers(0, n, (B, n))
                        for k, X in (("with damage per repair", np.c_[np.ones(n), x, c, u]), ("without it", np.c_[np.ones(n), x, c])): A, v = X[I], y[I]; z = np.linalg.solve(np.einsum("bij,bik->bjk", A, A) + 1e-9 * np.eye(X.shape[1]), np.einsum("bij,bi->bj", A, v)[..., None])[:, 2, 0]; hit[k] = hit.get(k, 0) + (np.quantile(z, .975) < 0) / R; est[k] = est.get(k, 0) + ols(y, X)[2] / R
                    out.append(dict(reports=n, waiting_share=w, people_follow_difficulty=b, spread=s, **{f"passes, {k}": round(v, 3) for k, v in hit.items()}, **{f"mean estimate, {k}": round(v, 3) for k, v in est.items()}))
        print("done", n, flush=True)
    (RES / "reg_crews_power.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in out:
        if r["spread"] == .55 or r["waiting_share"] == .5: print(r)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "power": power()
    elif a[0] == "fetch": fetch(a[1])
    elif a[0] == "table": table(a[1])
    elif a[0] == "people": people(a[1])
    elif a[0] == "freeze": freeze(a[1])
    elif a[0] == "smoke":
        for w in (0., .5): print("made-up storms, waiting share", w); show(reading(world(400, w, 0., .55, np.random.default_rng(5)), B=300))
    elif a[0] == "read":
        T = [r for r in json.loads((RES / "reg_crews_table.json").read_text())["reports"] if r["why_out"] is None]; D = {k: np.array([np.nan if r[k] is None else r[k] for r in T], float) for k in ("H", "N", "c", "d", "g")}; n = int(np.isfinite(D["d"]).sum())
        if len(T) < MIN_REPORTS: print(f"only {len(T)} usable reports: no reading"); sys.exit()
        main = "with damage per repair" if n >= MIN_REPORTS else "without it"; r = reading(D); r["primary"] = main; r["passed"] = bool(r[main]["people"][2] < 0); show(r); print(f"PRIMARY ({main}): coefficient on log people, upper end {r[main]['people'][2]:+.2f} -> {'passed' if r['passed'] else 'not passed'}"); (RES / "reg_crews_read.json").write_text(json.dumps(r, indent=1) + "\n")
