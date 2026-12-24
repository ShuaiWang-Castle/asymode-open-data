"""Planned safety shut-offs: a restoration queue without damage.

In a public safety power shut-off the utility switches lines off before a wind storm. Nothing has to be broken for the power to
be out, yet after the "all clear" every mile must be patrolled before it is switched on again. The work is known (miles), the crews
are on record (patrol people and helicopters), and the regulator publishes the all-clear and restoration time of every circuit.

    fetch                 download the public files listed in data_provenance/shutoff_files.json and extract the text of the reports
    design, old           parse the yearly workbooks and the 2026 reports, and the reports of 2018 to 2020; print counts and checks only
    freeze                write the event table without outcomes and the hashes of the tables with outcomes
    power                 what the registered readings can detect, with the real miles and crews and made-up hours
    smoke                 the reading code on made-up hours
    read                  the registered readings, once
Run everything that opens downloaded files with `python -I`."""
import hashlib, json, re, sys, unicodedata, warnings
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; ROOT = EXP.parents[1]
RAW = ROOT / "data/raw/psps"; OUT = EXP / "results/v1/info_ceiling"; TXT = RAW / "txt"
nan = float("nan")
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[‐-―−]", "-", unicodedata.normalize("NFKC", str(s if s is not None else "")))).strip()


# ---------------------------------------------------------------- files
def text(a):
    import logging, pypdf
    logging.disable(logging.CRITICAL); f, q = a; T = []
    if q.exists(): return
    for p in pypdf.PdfReader(f).pages:
        try: T.append(p.extract_text() or "")
        except Exception: T.append("")
    q.write_text("\n\f\n".join(T))


def fetch():
    import certifi, concurrent.futures as cf, ssl, urllib.request
    ctx = ssl.create_default_context(cafile=certifi.where()); J = json.load(open(EXP / "data_provenance/shutoff_files.json"))["files"]; TXT.mkdir(parents=True, exist_ok=True)
    def get(r):
        q = RAW / r["dir"] / r["url"].split("/")[-1]; q.parent.mkdir(parents=True, exist_ok=True)
        if q.exists() and q.stat().st_size == r["bytes"]: return 0
        b = urllib.request.urlopen(urllib.request.Request(r["url"], headers={"User-Agent": "Mozilla/5.0 (research script)"}), timeout=120, context=ctx).read(); assert len(b) == r["bytes"], q.name; q.write_bytes(b); return 1
    with cf.ThreadPoolExecutor(4) as ex: print("new files", sum(ex.map(get, J)), "of", len(J))
    with cf.ProcessPoolExecutor(3) as ex: list(ex.map(text, [(f, TXT / (f.stem + ".txt")) for f in sorted((RAW / "pge").glob("*.pdf"))]))
    print("texts", len(list(TXT.glob("*.txt"))))


# ---------------------------------------------------------------- parsing
def number(x):
    if isinstance(x, (int, float)): return float(x)
    m = re.fullmatch(r"\s*([\d,]*\.?\d+)\s*", norm(x)); return float(m.group(1).replace(",", "")) if m else nan


def clock(x):
    """hour and minute of a cell: a time, a datetime, 1924, 436, '13:10 PM', '14:35'"""
    if hasattr(x, "hour"): return x.hour, x.minute
    s = norm(x); m = re.search(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([AP]M)?", s, re.I) or re.fullmatch(r"(\d{1,2}?)(\d{2})\s*([AP]M)?", s, re.I)
    if not m: return None
    h, k, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").upper()
    if ap == "PM" and h < 12: h += 12
    if ap == "AM" and h == 12: h = 0
    return (h, k) if h < 24 and k < 60 else None


def day(x):
    if hasattr(x, "year"): return datetime(x.year, x.month, x.day)
    m = re.search(r"(\d{1,2})/(\d{1,2})/ ?(\d{2,4})", norm(x))
    if m: y = int(m.group(3)); return datetime(y + 2000 if y < 100 else y, int(m.group(1)), int(m.group(2)))
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", norm(x)); return datetime(*map(int, m.groups())) if m else None


def when(d, t=None):
    """one time stamp from a date cell and a time cell, or from one cell that holds both"""
    a = day(d)
    if a is None: return None
    if t is None:
        if hasattr(d, "hour"): return datetime(d.year, d.month, d.day, d.hour, d.minute)
        s = re.sub(r"\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}", " ", norm(d)); c = clock(s.strip())
    else: c = clock(t)
    return a + timedelta(hours=c[0], minutes=c[1]) if c else None


def workbook(f, util):
    """rows of the circuit sheets: event, circuit, miles, customers, off, clear, on"""
    import openpyxl
    wb = openpyxl.load_workbook(f, read_only=True, data_only=True); R = []
    for ws in wb.worksheets:
        kind = "D" if re.search(r"distribution", ws.title, re.I) else "T" if re.search(r"transmission", ws.title, re.I) else None
        if kind is None: continue
        rows = [r for r in ws.iter_rows(values_only=True)]; h = next((i for i, r in enumerate(rows) if any(re.search(r"line miles", norm(c), re.I) for c in r)), None)
        if h is None: continue
        H = [norm(c).lower() for c in rows[h]]; col = lambda pat, bad=None: next((i for i, x in enumerate(H) if re.search(pat, x) and not (bad and re.search(bad, x))), None)
        c = dict(event=col(r"event name"), circuit=col(r"circuit (segment )?name|transmission line", r"miles"), miles=col(r"line miles", r"hftd|tiers"), d0=col(r"date de-?energ"), t0=col(r"time de-?energ"), clear=col(r"all clear"),
                 d1=col(r"date re-?energ"), t1=col(r"time re-?energ"), hours=col(r"total hours"), cust=col(r"total customers"), place=col(r"county"))
        for r in rows[h + 1:]:
            g = lambda k: r[c[k]] if c[k] is not None and c[k] < len(r) else None
            if g("event") in (None, "") or norm(g("event")).lower() in ("na", "n/a"): continue
            R.append(dict(util=util, file=Path(f).name, kind=kind, event=norm(g("event")), circuit=norm(g("circuit")), miles=number(g("miles")), cust=number(g("cust")), off=when(g("d0"), g("t0")), clear=when(g("clear")), on=when(g("d1"), g("t1")), hours=number(g("hours")), place=norm(g("place"))))
    return R


DT = r"(\d{1,2}/\d{1,2}/ ?\d{2,4}|\d{4}-\d{2}-\d{2})\s+(\d{1,2}:?\d{2})(?::\d{2})?"
def appendix(txt, util, file):
    """2026 reports: 'Distribution NAME off clear on ... tier total residential ...' in the text of appendix B"""
    t = re.sub(r"\s+", " ", re.sub(r"[‐-―−]", "-", unicodedata.normalize("NFKC", txt))); R = []
    a = re.search(r"APPENDIX B: DE-ENERGIZED TIME", t, re.I); a = [m.start() for m in re.finditer(r"APPENDIX B: DE-ENERGIZED TIME", t, re.I)][-1] if a else None
    if a is None: return R
    b = re.search(r"APPENDIX C\b", t[a + 50:], re.I); t = t[a:a + 50 + b.start()] if b else t[a:]
    M = list(re.finditer(DT + r"\s+" + DT + r"\s+" + DT, t))
    for i, m in enumerate(M):
        left = t[M[i - 1].end() if i else max(0, m.start() - 160):m.start()]; right = t[m.end():M[i + 1].start() if i + 1 < len(M) else m.end() + 200]
        k = re.search(r"(Distribution|Transmission)\s+([A-Z0-9][A-Z0-9 .,&'/\-*()]+?)\s*$", left); n = re.search(r"(?:HFTD|Tier\s*\d(?:,? ?Tier\s*\d)?|Zone 1)\s+([\d,]+)\s+[\d,]+\s+[\d,]+", right)
        R.append(dict(util=util, file=file, kind=(k.group(1)[0] if k else "?"), event=file, circuit=(k.group(2).strip() if k else ""), miles=nan, cust=number(n.group(1)) if n else nan, off=when(m.group(1), m.group(2)), clear=when(m.group(3), m.group(4)), on=when(m.group(5), m.group(6)), hours=nan, place=""))
    return R


BOOKS = {"pge": ["copy-of-pge_psdr_4-1-2022---data-report_public.xlsx", "pge_psdr_3-1-2024_public.xlsx", "pge_psdr_2024_public.xlsx", "pge_psdr_2025_public.xlsx"],
         "sce": ["copy-of-public_sce_psdr_4-1-2022.xlsx", "sce-2022-psdr.xlsx", "public_-sce_psdr_4-1-2024.xlsx", "01_public_sce_psdr_5-1-20251.xlsx", "public_sce_psdr_3-2-2026.xlsx"],
         "sdge": ["copy-of-public_sdge_psdr_4-1-2022.xlsx", "sdge_psdr_public_4-1-2024.xlsx", "sdge_psdr_public_4-1-2025.xlsx", "sdge_psdr_3-16-2026_public.xlsx"],
         "pacificorp": ["copy-of-pacificorp_psdr_4-1-2022---redacted.xlsx"]}


def rows():
    R = []
    for u, F in BOOKS.items():
        for f in F: R += workbook(RAW / "workbooks" / f, u)
    for f in sorted(TXT.glob("r1812005pge*26-psps-postevent*.txt")): R += appendix(f.read_text(), "pge", f.stem)
    return R


def design():
    import collections
    R = rows(); G = collections.defaultdict(list)
    for r in R: G[(r["util"], r["file"][:44], r["kind"])].append(r)
    print(f"{'file':52s}{'kind':>5s}{'rows':>6s}{'events':>7s}{'miles':>8s}{'off':>6s}{'clear':>7s}{'on':>6s}{'all':>6s}{'off<=clear':>11s}{'clear<=on':>10s}{'hours ok':>9s}{'cust':>6s}")
    for (u, f, k), L in G.items():
        ok = [r for r in L if r["off"] and r["clear"] and r["on"]]; hh = [r for r in L if r["off"] and r["on"] and r["hours"] == r["hours"]]
        print(f"{u + ' ' + f:52s}{k:>5s}{len(L):6d}{len({r['event'] for r in L}):7d}{sum(r['miles'] == r['miles'] for r in L):8d}{sum(r['off'] is not None for r in L):6d}{sum(r['clear'] is not None for r in L):7d}{sum(r['on'] is not None for r in L):6d}{len(ok):6d}"
              f"{sum(r['off'] <= r['clear'] for r in ok):11d}{sum(r['clear'] <= r['on'] for r in ok):10d}{(sum(abs((r['on'] - r['off']).total_seconds() / 3600 - r['hours']) <= 1.01 for r in hh) / max(len(hh), 1)):9.2f}{sum(r['cust'] == r['cust'] for r in L):6d}")
    return R


NAME = r"[A-Z][A-Z0-9 .&'/]*?(?:[A-Z.]|#\d)[ -]{1,2}\d{4}"
def earlier(start, file):
    """2018-2020 reports: the circuit table gives switch-off and restoration, the all-clear is stated by area"""
    t = re.sub(r"\s+", " ", re.sub(r"[‐-―−]", "-", unicodedata.normalize("NFKC", (TXT / (Path(file).stem + ".txt")).read_text()))); d0 = datetime.fromisoformat(start); M = list(re.finditer(DT, t)); R = {}
    cust = {}
    for m in re.finditer(r"(" + NAME + r")\*?\d? (?:\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:?\d{2} )?(\d[\d,]*) (\d[\d,]*) (\d[\d,]*) (\d[\d,]*)(?= )", t): cust.setdefault(re.sub(r"[ -]+", " ", m.group(1)).strip(), number(m.group(2)))
    for a, b in zip(M[:-1], M[1:]):
        if b.start() - a.end() > 420: continue
        left = t[max(0, a.start() - 200):a.start()]; k = list(re.finditer(r"(" + NAME + r")\*?\d?(?= |$)", left)); off, on = when(a.group(1), a.group(2)), when(b.group(1), b.group(2))
        if not k or off is None or on is None or not (d0 - timedelta(days=1) <= off <= d0 + timedelta(days=5)) or on < off or on > off + timedelta(days=10): continue
        gap = left[k[-1].end():]
        if re.search(r"\d{1,2}/\d{1,2}/|Transmission|kV", gap, re.I) or not re.fullmatch(r"[*\d]? ?(?:(?:TIER|Tier) \d|PARTIALLY|Partially|OUTSIDE|Outside|HFTD|non-HFTD|NON-HFTD|Zone \d|ZONE \d|[, ])*", gap): continue
        n = re.sub(r"[ -]+", " ", k[-1].group(1)).strip(); right = t[b.end():b.end() + 420]; c = re.match(r"[^\d]*?(?:(?:Tier|TIER|Zone|ZONE) \d[ ,]*|HFTD[ ,]*)+(\d[\d,]*) (\d[\d,]*) (\d[\d,]*)", right)
        inline = c and not re.search(DT, right[:c.end()]) and not re.search(NAME, right[:c.start(1)]); R.setdefault((n, off), dict(util="pge", file=file, kind="D", event=start, start=start, circuit=n, miles=nan, cust=number(c.group(1)) if inline else cust.get(n, nan), off=off, clear=None, on=on, hours=nan, place=""))
    return list(R.values())


def light_hours(a, b, u, step=0.05):
    """daylight hours between two moments"""
    if b <= a: return 0.0
    s, x = 0.0, a
    while x < b:
        r, z = light(datetime(x.year, x.month, x.day), u); day0 = datetime(x.year, x.month, x.day); e = min(b, day0 + timedelta(days=1)); lo, hi = max(x, day0 + timedelta(hours=float(r))), min(e, day0 + timedelta(hours=float(z))); s += max((hi - lo).total_seconds(), 0) / 3600; x = e
    return s


# ---------------------------------------------------------------- design quantities (known at the all-clear)
PLACE = {"pge": (38.5, -121.0), "sce": (34.2, -118.0), "sdge": (33.0, -117.0), "pacificorp": (41.5, -122.5)}


def light(d, u):
    """sunrise and sunset on that day, local clock hours"""
    lat, lon = PLACE[u]; n = d.timetuple().tm_yday; dec = np.radians(-23.44) * np.cos(2 * np.pi / 365 * (n + 10)); w = np.degrees(np.arccos(np.clip(-np.tan(np.radians(lat)) * np.tan(dec), -1, 1))) / 15
    first = lambda m, k: datetime(d.year, m, 1) + timedelta(days=(6 - datetime(d.year, m, 1).weekday()) % 7 + 7 * (k - 1)); noon = 12 + (-120 - lon) / 15 + (first(3, 2) <= d < first(11, 1)); return noon - w, noon + w


def dark(t, u, span=12.0, step=0.25):
    """share of the next 12 hours without daylight"""
    k = 0; m = int(span / step)
    for j in range(m):
        x = t + timedelta(hours=step * (j + 0.5)); a, b = light(datetime(x.year, x.month, x.day), u); h = x.hour + x.minute / 60; k += not (a <= h < b)
    return k / m


def circuits():
    """2021 on: distribution circuits with customers and all three times"""
    R = [r for r in rows() if r["kind"] in "D?" and r["cust"] == r["cust"] and r["cust"] >= 1 and r["off"] and r["clear"] and r["on"]]
    starts = {r["start"] for r in json.load(open(OUT / "shutoff_crews.json"))["circuit_level"]}; E = {}
    for r in R:
        r["wait"] = max((r["on"] - r["clear"]).total_seconds() / 3600, 0.0); r["day"] = light_hours(r["clear"], r["on"], r["util"]); r["dark"] = dark(r["clear"], r["util"]); E.setdefault((r["util"], r["event"]), []).append(r)
        if r["util"] == "pge": r["start"] = min(starts, key=lambda q: abs((datetime.fromisoformat(q) - r["off"]).days + 0.1) if datetime.fromisoformat(q) <= r["off"] + timedelta(days=1.5) else 1e9)
    for (u, e), L in E.items():
        for r in L: r["n24"] = sum(0 <= (r["clear"] - q["clear"]).total_seconds() <= 86400 for q in L)
        if u == "pge":                                                                            # one event, one start: the crew-table day most of its circuits point to
            v = [r["start"] for r in L]; k = max(set(v), key=v.count)
            for r in L: r["start"] = k
    return R, E


def before(r):
    """circuits of one 2018-2020 event; a circuit's all-clear is averaged over the area all-clears issued before it was restored"""
    L = earlier(r["start"], r["file"]); cut = datetime(2019, 9, 24, 12)
    if r["start"] == "2019-09-23": L = [x for x in L if x["off"] < cut]
    if r["start"] == "2019-09-25": L = [x for x in L if x["off"] >= cut]
    A = [(datetime.fromisoformat(a), float(w)) for a, w in r["all_clear"]]; c = np.nanmedian([x["cust"] for x in L])
    for x in L:
        x["cust"] = x["cust"] if x["cust"] == x["cust"] else c; ok = [(a, w) for a, w in A if a <= x["on"]] or [(min(a for a, _ in A), 1.0)]; W = sum(w for _, w in ok)
        x["wait"] = sum(w * max((x["on"] - a).total_seconds() / 3600, 0) for a, w in ok) / W; x["day"] = sum(w * light_hours(a, x["on"], "pge") for a, w in ok) / W; x["dark"] = sum(w * dark(a, "pge") for a, w in A) / sum(w for _, w in A)
    return L


def table(E):
    """one row per event of the utility whose reports give miles and crews"""
    J = json.load(open(OUT / "shutoff_crews.json")); C = {}
    for r in J["circuit_level"]:
        c = C.setdefault(r["start"], dict(miles=0.0, people=r["people"], helicopters=r["helicopters"])); c["miles"] += r["miles_distribution"] + r["miles_transmission"]
    G = {L[0]["start"]: ("by circuit", L) for (u, e), L in E.items() if u == "pge"}; assert set(G) == set(C)
    for r in J["area_level"]:
        if r["miles_distribution"]: C[r["start"]] = dict(miles=float(r["miles_distribution"] + r["miles_transmission"]), people=r["people"], helicopters=r["helicopters"]); G[r["start"]] = ("by area", before(r))
    T = []
    for k, (how, L) in sorted(G.items()):
        w = np.array([r["cust"] for r in L], float); a = lambda n: np.array([r[n] for r in L], float); m = a("miles"); fill = np.where(np.isfinite(m), m, C[k]["miles"] / len(L))
        load = np.array([fill[[0 <= (r["clear"] - q["clear"]).total_seconds() <= 86400 for q in L]].sum() for r in L]) if how == "by circuit" else np.full(len(L), nan)
        T.append(dict(start=k, all_clear=how, circuits=len(L), customers=int(w.sum()), **C[k], table_miles=float(np.nansum(m)), miles24=float((w * load).sum() / w.sum()) if how == "by circuit" else None, dark=float((w * a("dark")).sum() / w.sum()), year=int(k[:4]) + (int(k[5:7]) - 0.5) / 12,
                      day_hours=float((w * a("day")).sum() / w.sum()), hours=float((w * a("wait")).sum() / w.sum()), day_hours_circuit=float(a("day").mean()), day_hours_median=float(np.median(a("day")))))
    return T


HIDE = ("day_hours", "hours", "day_hours_circuit", "day_hours_median")


def freeze():
    R, E = circuits(); T = table(E); full = json.dumps(T, sort_keys=True); q = json.dumps([[r["util"], r["event"], r["circuit"], r["cust"], str(r["clear"]), str(r["on"])] for r in R])
    D = dict(note="event table without outcomes; the hashes commit to the outcomes before anything is read", events=[{k: v for k, v in r.items() if k not in HIDE} for r in T], sha256_event_table=hashlib.sha256(full.encode()).hexdigest(), sha256_circuits=hashlib.sha256(q.encode()).hexdigest(),
             circuits_2021_on={u: sum(r["util"] == u for r in R) for u in BOOKS}, events_2021_on={u: sum(k[0] == u for k in E) for u in BOOKS})
    json.dump(D, open(OUT / "shutoff_design.json", "w"), indent=0); print({k: v for k, v in D.items() if k not in ("events", "note")})
    for r in D["events"]: print(f"{r['start']} {r['all_clear']:10s} circuits {r['circuits']:4d} customers {r['customers']:6d} miles {r['miles']:7.0f} helicopters {r['helicopters']:3d} people {r['people']:5d} dark {r['dark']:.2f}")


# ---------------------------------------------------------------- readings
def boot_ols(X, Y, g, B=4000, seed=0):
    g = np.unique(g, return_inverse=True)[1]; n = g.max() + 1; I = [np.flatnonzero(g == k) for k in range(n)]; XX = np.array([X[i].T @ X[i] for i in I]); XY = np.array([X[i].T @ Y[i] for i in I]); rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); A = np.einsum("g,gij->ij", w, XX)
        if np.linalg.cond(A) < 1e10: out.append(np.linalg.solve(A, w @ XY))
    return np.linalg.lstsq(X, Y, rcond=None)[0], np.array(out)


def line(L, H):
    """two constants, tau and kappa >= 0, least squares in logs"""
    from scipy.optimize import minimize
    s = L.mean(); f = lambda q: ((np.log(H) - np.log(np.exp(q[0]) + np.exp(q[1]) * L / s)) ** 2).sum(); best = min((minimize(f, [np.log(np.median(H) * a), np.log(np.median(H) * (1 - a) + 1e-6)], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10)) for a in (0.1, 0.5, 0.9)), key=lambda r: r.fun)
    return np.exp(best.x[0]), np.exp(best.x[1]) / s


def readings(T, E, B=4000):
    ci = lambda v, a: [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]; O = {"events": len(T), "circuits": sum(r["circuits"] for r in T)}
    def reg(T, y="day_hours", w="miles", crew=("helicopters",), year=True, night=False):
        a = lambda k: np.array([r[k] for r in T], float); n = len(T); X = [np.ones(n), np.log(a(w)), np.mean([np.log(a(c)) for c in crew], 0)] + ([a("year") - 2022] if year else []) + ([a("dark")] if night else []); X = np.column_stack(X); Y = np.log(a(y) + 0.5)
        b, S = boot_ols(X, Y, np.arange(n), B); return dict(events=n, crews=[float(b[2]), *ci(S[:, 2], 2.5)], miles=[float(b[1]), *ci(S[:, 1], 2.5)], sum90=[float(b[1] + b[2]), *ci(S[:, 1] + S[:, 2], 5)], sd=float(np.sqrt(((Y - X @ b) ** 2).sum() / (n - X.shape[1]))))
    O["primary"] = reg(T); late, early = [r for r in T if r["all_clear"] == "by circuit"], [r for r in T if r["all_clear"] == "by area"]
    O["checks"] = {"clock hours, night held fixed": reg(T, "hours", night=True), "without the year": reg(T, year=False), "people instead of helicopters": reg(T, crew=("people",)), "people and helicopters, geometric mean": reg(T, crew=("people", "helicopters")), "every circuit counts once": reg(T, "day_hours_circuit"), "median circuit": reg(T, "day_hours_median"),
                   "2021 on, all-clear by circuit": reg(late), "2021 on, miles cleared in the last 24 h": reg(late, w="miles24"), "2018 to 2020, all-clear by area": reg(early, year=False), "without January 2021 (much damage)": reg([r for r in T if r["start"] != "2021-01-18"]), "without the three largest": reg(sorted(T, key=lambda r: r["miles"])[:-3])}
    a = lambda k, T=T: np.array([r[k] for r in T], float); H, W, c = a("day_hours") + 0.5, a("miles"), a("helicopters"); loads = {"miles per helicopter": W / c, "miles": W, "one over helicopters": 1 / c, "constant": None}; err = {}
    for k, L in loads.items():
        e = []
        for i in range(len(T)):
            m = np.arange(len(T)) != i; q = np.exp(np.log(H[m]).mean()) if L is None else (lambda t, s: t + s * L[i])(*line(L[m], H[m])); e.append(abs(np.log(q / H[i])))
        err[k] = np.array(e)
    rng = np.random.default_rng(1); J = rng.integers(0, len(T), (B, len(T))); O["left out"] = {k: float(v.mean()) for k, v in err.items()}; O["left out, miles per helicopter minus"] = {k: [float((err["miles per helicopter"] - err[k]).mean()), *ci((err["miles per helicopter"] - err[k])[J].mean(1), 5)] for k in err if k != "miles per helicopter"}
    t, s = line(W / c, H); O["line"] = dict(tau=float(t), kappa=float(s), waiting_share_at_median=float(1 - t / (t + s * np.median(W / c))))
    iL = np.array([r["all_clear"] == "by circuit" for r in T]); O["line of 2021 on, tried on 2018 to 2020"] = {k: float(np.mean([abs(np.log(((lambda t, s: t + s * L[~iL])(*line(L[iL], H[iL])) if L is not None else np.full((~iL).sum(), np.exp(np.log(H[iL]).mean()))) / H[~iL]))])) for k, L in loads.items()}
    def queue(us, y="day"):                                                                       # circuits of one event, cleared at different times
        X, Y, g = [], [], []
        for (u, e), L in E.items():
            if u not in us or len({r["n24"] for r in L}) < 2: continue
            m = np.array([r["miles"] for r in L]); ok = np.isfinite(m) & (m > 0); x = np.column_stack([np.log([r["n24"] for r in L]), np.where(ok, np.log(np.where(ok, m, 1)), 0), ~ok, np.log([r["cust"] for r in L]), [r["dark"] for r in L]]).astype(float); v = np.log(np.array([r[y] for r in L]) + 0.5)
            X.append(x - x.mean(0)); Y.append(v - v.mean()); g += [u + e] * len(L)
        X, Y = np.vstack(X), np.concatenate(Y); X = X[:, X.std(0) > 1e-9]; b, S = boot_ols(X, Y, np.array(g), B); return dict(circuits=len(Y), events=len(set(g)), slope=[float(b[0]), *ci(S[:, 0], 2.5)])
    O["queue"] = {"all": queue(("pge", "sce", "sdge")), **{u: queue((u,)) for u in ("pge", "sce", "sdge")}, "all, clock hours": queue(("pge", "sce", "sdge"), "wait")}
    p = O["primary"]; O["verdicts"] = {"more helicopters, fewer hours": p["crews"][2] < 0, "miles and helicopters cancel within 0.2": abs(p["sum90"][1]) < 0.2 and abs(p["sum90"][2]) < 0.2, "miles per helicopter predicts better than miles": O["left out, miles per helicopter minus"]["miles"][2] < 0, "circuits wait longer when more were cleared in the last day": O["queue"]["all"]["slope"][1] > 0}
    return O


def power(S=600, B=400):
    """registered event readings on the frozen miles, helicopters and dates with made-up hours: H = median x (1 - share + share x load), noise by event, noisier before 2021; "harder" = events with longer hours also got more helicopters"""
    D = json.load(open(OUT / "shutoff_design.json"))["events"]; a = lambda k: np.array([r[k] for r in D], float); lw, lc, y = np.log(a("miles")), np.log(a("helicopters")), a("year") - 2022; early = np.array([r["all_clear"] == "by area" for r in D]); n = len(D); rng = np.random.default_rng(0); out = {}
    for sd in (0.35, 0.5):
        for share in (0.0, 0.3, 0.5, 0.7):
            for harder in ((0.0, 0.3) if share else (0.0,)):
                hit = np.zeros(2)
                for _ in range(S):
                    e = rng.normal(0, 1, n) * np.where(early, np.hypot(sd, 0.25), sd); c = lc + harder * e; L = np.exp(lw - c); Y = np.log(1 - share + share * L / np.median(L)) - 0.03 * y + e; X = np.column_stack([np.ones(n), lw, c, y]); w = rng.multinomial(n, np.ones(n) / n, size=B).astype(float)
                    b = np.linalg.solve(np.einsum("bn,ni,nj->bij", w, X, X) + 1e-9 * np.eye(4), np.einsum("bn,ni,n->bi", w, X, Y)[..., None])[..., 0]; s = np.percentile(b[:, 1] + b[:, 2], [5, 95]); hit += [np.percentile(b[:, 2], 97.5) < 0, s[0] > -0.2 and s[1] < 0.2]
                out[f"sd {sd}, waiting share {share}, harder events get more helicopters {harder}"] = [round(float(v), 3) for v in hit / S]
    json.dump(dict(note="share of made-up data sets that pass: [95% upper end of the helicopter coefficient below 0, 90% interval of the sum within 0.2]", runs=S, power=out), open(OUT / "shutoff_power.json", "w"), indent=0)
    for k, v in out.items(): print(k, v)


def smoke():
    """the same code on made-up hours: with a queue and without one"""
    R, E = circuits(); T = table(E); rng = np.random.default_rng(5)
    for nm, sh in (("no queue", 0.0), ("half of the hours are waiting", 0.5)):
        med = np.median([r["miles"] / r["helicopters"] for r in T])
        for r in T:
            v = 6 * ((1 - sh) + sh * r["miles"] / r["helicopters"] / med) * np.exp(rng.normal(0, 0.4))
            for k in HIDE: r[k] = v
        for L in E.values():
            for r in L: r["wait"] = r["day"] = 6 * ((1 - sh) + sh * r["n24"] / 10) * np.exp(rng.normal(0, 0.6))
        O = readings(T, E, 500); print("==", nm, O["events"], O["circuits"], "| helicopters %.2f [%.2f, %.2f]" % tuple(O["primary"]["crews"]), "| miles %.2f" % O["primary"]["miles"][0], "| sum %.2f [%.2f, %.2f]" % tuple(O["primary"]["sum90"]), "| left out", {k: round(v, 2) for k, v in O["left out"].items()}, "| later line on earlier", {k: round(v, 2) for k, v in O["line of 2021 on, tried on 2018 to 2020"].items()}, "| queue slope", np.round(O["queue"]["all"]["slope"], 2), O["queue"]["all"]["events"], O["verdicts"])


def read():
    out = OUT / "shutoff_read.json"; assert not out.exists(), "already read"; R, E = circuits(); T = table(E); D = json.load(open(OUT / "shutoff_design.json")); q = json.dumps([[r["util"], r["event"], r["circuit"], r["cust"], str(r["clear"]), str(r["on"])] for r in R])
    assert (hashlib.sha256(json.dumps(T, sort_keys=True).encode()).hexdigest(), hashlib.sha256(q.encode()).hexdigest()) == (D["sha256_event_table"], D["sha256_circuits"]), "a table changed after freezing"
    O = readings(T, E); O["table"] = T; json.dump(O, open(out, "w"), indent=0); print(json.dumps({k: v for k, v in O.items() if k != "table"}, indent=1))


def old():
    """checks on the 2018-2020 tables; prints counts only"""
    J = json.load(open(OUT / "shutoff_crews.json"))["area_level"]
    for r in J:
        if not r["miles_distribution"]: continue
        t = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", (TXT / (Path(r["file"]).stem + ".txt")).read_text())); L = [x for x in earlier(r["start"], r["file"]) if r["start"] != "2019-09-23" or x["off"] < datetime(2019, 9, 24, 12)]
        if r["start"] == "2019-09-25": L = [x for x in L if x["off"] >= datetime(2019, 9, 24, 12)]
        ac = [datetime.fromisoformat(a) for a, _ in r["all_clear"]]; m = re.findall(r"([\d,]+) (?:distribution circuits|circuits)", t)[:4]
        print(r["start"], "circuits", len(L), "| with customers", sum(x["cust"] == x["cust"] for x in L), "sum", int(sum(x["cust"] for x in L if x["cust"] == x["cust"])), "| restored after the first all-clear", sum(x["on"] >= min(ac) for x in L), "| the report speaks of", m, re.findall(r"Total ([\d,]{4,})", t)[:3])


if __name__ == "__main__":
    a = sys.argv[1:]; {"fetch": fetch, "old": old, "design": design, "freeze": freeze, "power": power, "smoke": smoke, "read": read}[a[0]]()
