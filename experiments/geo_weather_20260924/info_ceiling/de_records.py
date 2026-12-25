"""Single outage records of all German network operators, published by the regulator (Bundesnetzagentur, "Einzelstörungsdaten der gemeldeten Versorgungsunterbrechungen",
https://www.bundesnetzagentur.de/SAIDI-Strom.html, Datenlizenz Deutschland - Namensnennung - Version 2.0): one row per interruption of more than three minutes with an anonymous
operator number, start, minutes, planned or not, cause, voltage level and extent.

usage: python -I de_records.py pack <folder of xlsx files> <year> ...     one small table per year (counts are printed, durations are not)"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "interim" / "bnetza"
CAUSES = (("atmosph", "weather"), ("einwirkung", "third party"), ("zuständigkeit", "operator"), ("kein erkennbar", "operator"), ("rückwirk", "other network"), ("höhere", "force majeure"), ("zähler", "meter change"))      # by the first letters: the wording changes between years


def kind(v): return next((k for a, k in CAUSES if v.startswith(a)), "other" if v.startswith(("sonstig", "--")) else "? " + v)


def pack(folder, *years):
    import datetime as dt

    import openpyxl
    OUT.mkdir(parents=True, exist_ok=True)
    for y in years:
        f = next(p for p in Path(folder).iterdir() if p.suffix == ".xlsx" and str(y) in p.name); ws = openpyxl.load_workbook(f, read_only=True, data_only=True).worksheets[0]; it = ws.iter_rows(values_only=True); head = [re.sub(r"\s+", " ", str(c or "")).strip() for c in next(it)]
        while not head[0].lower().startswith("netzbetreiber"): head = [re.sub(r"\s+", " ", str(c or "")).strip() for c in next(it)]
        rows, bad = [], 0
        for r in it:
            if r[0] is None: continue
            t = r[1]
            if isinstance(t, str):
                m = re.match(r"(\d{1,2})[.-](\d{1,2})[.-](\d{4})\s+(\d{1,2}):(\d{2})", t); t = dt.datetime(int(m[3]), int(m[2]), int(m[1]), int(m[4]), int(m[5])) if m else None
            try: rows.append((int(r[0]), np.datetime64(t, "m"), float(r[2]), str(r[3]).strip().lower(), str(r[4]).strip().lower(), *[float(v or 0) for v in r[5:13]]))
            except (TypeError, ValueError): bad += 1
        c = list(zip(*rows)); cause = np.array([kind(v) for v in c[4]]); z = dict(op=np.array(c[0], np.int32), start=np.array(c[1], "datetime64[m]"), minutes=np.array(c[2], np.float32), planned=np.array([v.startswith("geplant") for v in c[3]]), cause=cause, level=np.column_stack(c[5:9]).astype(np.int8), extent=np.column_stack(c[9:13]).astype(np.float32))
        np.savez_compressed(OUT / f"{y}.npz", **z); un = ~z["planned"]
        print(y, "|", head[:14]); print("   rows", len(rows), "not readable", bad, "| operators", len(np.unique(z["op"])), "| from", z["start"].min(), "to", z["start"].max(), "| kinds", dict(zip(*np.unique(np.array(c[3]), return_counts=True))))
        print("   unplanned by cause", dict(zip(*(v.tolist() for v in np.unique(cause[un], return_counts=True)))), "| planned", dict(zip(*(v.tolist() for v in np.unique(cause[~un], return_counts=True)))), "| level (EHV, HV, MV, LV), unplanned", z["level"][un].sum(0).tolist(), "| extent missing", int((z["extent"][un].sum(1) == 0).sum()), "| minutes missing or below zero", int((~(z["minutes"] >= 0)).sum()), flush=True)


if __name__ == "__main__": {"pack": pack}[sys.argv[1]](*sys.argv[2:])
