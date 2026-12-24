"""What is it worth to a two-flow model to know the weekend roster? (forecasts of info_ceiling/br_shift.py, read again)

    python br_roster.py <year tag> [out.json]

Both models were trained on working days and never saw a weekend. Told the roster m (weekend crews over weekday crews, from ordinary
days), AsymODE divides its load by m, so that only waiting gets longer; the usual assumption slows every repair, in the model without a
ceiling. Reading: the change of the mean absolute error of the repairs of the first 24 hours, in %, when a model is told m instead of
ignoring it (negative: the roster helps), for weekends by size, and for working days, where the roster does not apply and must not help."""
import json, sys
from pathlib import Path
import numpy as np
import br_flows as F
from br_shift import HOURS


def main(tag, out=None, B=2000):
    D = F.load(tag); Z = {k: np.load(F.DATA / tag / f"shift_{k}_0.npz") for k in ("full", "rates")}; p, o, w = Z["full"]["G"].T; m = Z["full"]["m"][p]; cum = lambda k: (lambda c: np.stack([c[p, o + 1 + h] - c[p, o + 1] for h in HOURS], 1))(np.concatenate([np.zeros((len(D["s"]), 1)), np.cumsum(D[k].astype(float), 1)], 1)); Y, n = cum("C"), cum("N"); size = D["B"][p, o] + n[:, -1]; med = {i: np.median(size[(p == i) & (w == 0)]) for i in np.unique(p)}; s = size / np.array([med[i] for i in p])
    g = np.unique(D["utility"][p] * 60 + o // 168, return_inverse=True)[1]; K = g.max() + 1; cnt = np.random.default_rng(0).multinomial(K, np.full(K, 1 / K), B); E = {k: np.abs(Z[a]["p_" + b][:, 2] - Y[:, 2]) for k, a, b in (("AsymODE, told", "full", "ceiling"), ("AsymODE, ignored", "full", "same"), ("every repair, told", "rates", "slower"), ("every repair, ignored", "rates", "same"))}; R = dict(tag=tag, pools=int(len(np.unique(p))), utilities=int(len(np.unique(D["utility"][p]))))
    G = {"weekends": w == 1, "weekends, quiet (size under 0.75)": (w == 1) & (s < .75), "weekends, usual size": (w == 1) & (s >= .75) & (s < 1.5), "weekends, busy (over 1.5)": (w == 1) & (s >= 1.5), "working days": w == 0}
    for nm, z in G.items():
        S = {k: np.bincount(g[z], x[z], K) for k, x in E.items()}; r = lambda a, b: 100 * ((cnt @ S[a]) / (cnt @ S[b]) - 1); q = lambda a, b: 100 * (S[a].sum() / S[b].sum() - 1); I = lambda v, d: [float(v), *np.quantile(d, [.025, .975]).tolist()]; A, V = ("AsymODE, told", "AsymODE, ignored"), ("every repair, told", "every repair, ignored")
        R[nm] = dict(n=int(z.sum()), error={k: float(x[z].mean()) for k, x in E.items()}, asymode=I(q(*A), r(*A)), every_repair=I(q(*V), r(*V)), difference=I(q(*A) - q(*V), r(*A) - r(*V)), told_against_told=I(q(A[0], V[0]), r(A[0], V[0]))); t = R[nm]
        print("%-36s n %6d | told the roster: AsymODE %+.1f%% [%+.1f, %+.1f]  every repair %+.1f%% [%+.1f, %+.1f] | AsymODE told against every repair told %+.1f%% [%+.1f, %+.1f]" % (nm, t["n"], *t["asymode"], *t["every_repair"], *t["told_against_told"]))
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__": main(*sys.argv[1:])
