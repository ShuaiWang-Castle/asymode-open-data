"""Dispatch records of the Brazilian regulator (one row per emergency repair) -> compact arrays.

    python -I br_load.py <year tag> [<year tag> ...]      e.g. occ2020
reads data/raw/aneel/parts/<tag>.<first byte>-<last byte>.gz (the file in consecutive pieces) or data/raw/aneel/<tag>.csv.gz (also cut)

Every record gives when the fault became known, the minutes until a crew left (preparation), on the road and at work, the vehicle,
the cause, the set of consumer units and the municipality. Rows that repeat a repair (one per interruption or set) are dropped."""
import gzip, io, json, sys, time, warnings, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]; RAW, OUT = ROOT / "data/raw/aneel", ROOT / "data/interim/aneel"
NAMES = ["DatGeracaoConjuntoDados", "NomAgente", "NumCPFCNPJ", "NumOcorrencia", "NumConjunto", "DthInicioOcorrenciaAberta", "DscCanalAtendimento", "DthFimOcorrenciaAberta", "DscOcorrenciaAberta", "DscNumInterrupcao", "MdaPreparo", "MdaDeslocamento", "MdaExecucao", "NumVeiculo", "CodIBGE"]
USE = ["NomAgente", "NumConjunto", "DthInicioOcorrenciaAberta", "DthFimOcorrenciaAberta", "DscOcorrenciaAberta", "DscNumInterrupcao", "MdaPreparo", "MdaDeslocamento", "MdaExecucao", "NumVeiculo", "CodIBGE"]


def cause(s):
    """0 other, 1 lightning, 2 wind, 3 tree, 4 equipment, 5 not classified or unknown, 6 inside one customer, 7 planned, 8 third parties, 9 other weather"""
    s = s.upper(); p = s.split(";")
    if len(p) > 1 and p[1].strip() == "PROGRAMADA": return 7
    for k, c in (("DESCARGA", 1), ("VENTO", 2), ("ARVORE", 3), ("ÁRVORE", 3), ("DEFEITO INTERNO", 6), ("MATERIAL OU EQUIP", 4)):
        if k in s: return c
    if "MEIO AMBIENTE" in s: return 9
    if "TERCEIROS" in s: return 8
    return 5 if ("CLASSIFICADA" in s or "IDENTIFICAD" in s) else 0


def parse(t, year):
    """bytes of whole lines without a header -> (arrays, utilities, vehicles, rows read)"""
    A, V = {}, {}; t0 = np.datetime64(f"{year}-01-01"); num = lambda c: pd.to_numeric(c.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce").to_numpy(np.float32)
    code = lambda c, T: np.array([T.setdefault(k, len(T)) for k in c.cat.categories], np.int32)[c.cat.codes]; P, n = [], 0
    for D in pd.read_csv(io.BytesIO(t), sep=";", encoding="latin-1", dtype=str, header=None, names=NAMES, usecols=USE, quotechar='"', on_bad_lines="skip", keep_default_na=False, chunksize=400_000):
        n += len(D); D = D.drop_duplicates(["NomAgente", "DthInicioOcorrenciaAberta", "DthFimOcorrenciaAberta", "NumVeiculo", "MdaPreparo", "MdaExecucao"])
        a = pd.to_datetime(D.DthInicioOcorrenciaAberta, errors="coerce").to_numpy(); b = pd.to_datetime(D.DthFimOcorrenciaAberta, errors="coerce").to_numpy(); ag = D.NomAgente.astype("category"); ca = D.DscOcorrenciaAberta.astype("category"); ve = (D.NomAgente + "|" + D.NumVeiculo.str.strip()).astype("category")
        C = np.array([cause(k) for k in ca.cat.categories], np.int8)[ca.cat.codes]
        P.append(dict(agent=code(ag, A).astype(np.int16), set=pd.to_numeric(D.NumConjunto, errors="coerce").fillna(-1).to_numpy(np.int32), city=pd.to_numeric(D.CodIBGE, errors="coerce").fillna(-1).to_numpy(np.int32), start=((a - t0) / np.timedelta64(1, "s") / 60).astype(np.float64), end=((b - t0) / np.timedelta64(1, "s") / 60).astype(np.float64),
                      prep=num(D.MdaPreparo), travel=num(D.MdaDeslocamento), work=num(D.MdaExecucao), vehicle=code(ve, V), novehicle=(D.NumVeiculo.str.strip() == "").to_numpy(), cause=C, outage=(D.DscNumInterrupcao.str.strip().str.len() > 1).to_numpy()))
    return {k: np.concatenate([p[k] for p in P]) for k in P[0]}, list(A), list(V), n


def piece(job):
    """one piece of the file: the whole lines in it, and the broken lines at both ends"""
    f, year = job; t = gzip.open(f, "rb").read(); i, j = t.find(b"\n") + 1, t.rfind(b"\n") + 1; return t[:i], t[j:], parse(t[i:j], year)


def cut(f, year):
    """a file that may stop in the middle"""
    t = zlib.decompressobj(31).decompress(open(f, "rb").read()); return t[:t.find(b"\n") + 1], b"", parse(t[t.find(b"\n") + 1:t.rfind(b"\n") + 1], year)


def load(tag, workers=3):
    year = int(tag[3:7]); F = sorted((RAW / "parts").glob(tag + ".*.gz")); ends = [tuple(int(x) for x in f.name.split(".")[1].split("-")) for f in F]
    for a, b in zip(ends[:-1], ends[1:]): assert b[0] == a[1] + 1, ("missing piece between", a, b)
    if F:
        head = [c.strip().strip('"') for c in gzip.open(F[0], "rb").readline().decode("latin-1").lstrip("\ufeff\u00ef\u00bb\u00bf").split(";")]; assert head == NAMES, ("columns differ", head)
        with ProcessPoolExecutor(workers) as ex: Q = list(ex.map(piece, [(f, year) for f in F]))
        broken = b"".join(q[1] + n[0] for q, n in zip(Q[:-1], Q[1:])); stops = len(Q[-1][1]) > 0; R = [q[2] for q in Q] + ([parse(broken, year)] if broken else [])
    else: R = [cut(RAW / (tag + ".csv.gz"), year)[2]]; stops = True
    A, V = {}, {}; P = []
    for d, a, v, _ in R:
        d["agent"] = np.array([A.setdefault(k, len(A)) for k in a], np.int16)[d["agent"]]; d["vehicle"] = np.array([V.setdefault(k, len(V)) for k in v], np.int32)[d["vehicle"]]; P.append(d)
    D = {k: np.concatenate([p[k] for p in P]) for k in P[0]}; k = np.lexsort((D["start"], D["agent"])); D = {q: v[k] for q, v in D.items()}; (OUT / tag).mkdir(parents=True, exist_ok=True); n = sum(r[3] for r in R)
    for f in (OUT / tag).glob("*.npz"): f.unlink()
    for i, a in enumerate(A):
        m = slice(*np.searchsorted(D["agent"], [i, i + 1])); np.savez(OUT / tag / f"{i:03d}.npz", **{q: v[m] for q, v in D.items() if q != "agent"})
    json.dump(dict(tag=tag, rows=n, kept=len(k), agents=list(A), jobs=np.bincount(D["agent"], minlength=len(A)).tolist(), vehicles=len(V), stops_in_the_middle=stops, bytes=ends[-1][1] + 1 if F else None), open(OUT / tag / "info.json", "w"), ensure_ascii=False, indent=0); print(tag, n, "rows", len(k), "kept", len(A), "utilities", len(V), "vehicles")


if __name__ == "__main__":
    for t in sys.argv[1:]: load(t)
