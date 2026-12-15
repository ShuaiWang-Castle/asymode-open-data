"""Exploratory, training data only (J4: 2018-22, peak): same-county correlation between lags. Observed = correlation of the
training normal scores across rows; implied = each fitted copula's same-county block (A A' + W W' + diag psi), averaged over rows.
Also by burden class and by host-forecast tercile, and pooled within strata (what IND's pooled residual vectors carry)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import joint_holdout as jh
import joint_nfc as jn
import joint_oot as jo
from joint_endog_nfc import rows_b
from joint_gap import EVAL
import torch
torch.set_num_threads(2)

R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
X = torch.as_tensor(jn.features(R, tr)); rw = np.flatnonzero(tr & np.isfinite(zl).all(1))
models = {a: jo.full_model_o(a, "J4", 0, X, R, zl, tr, False) for a in ("NSC", "NFC")}
fits, _ = jn.stored("J4", 0); models["STR"] = jo.str_model(X, fits["STR"])
pr = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]; lab = [f"{EVAL[a]}-{EVAL[c]}" for a, c in pr]


def implied(m, rows):
    with torch.no_grad():
        A, W, P = (t.double().numpy() for t in m(X[torch.as_tensor(rows)]))
    C = np.einsum("nlk,nmk->nlm", A, A) + np.einsum("nlk,nmk->nlm", W, W) + np.stack([np.diag(p) for p in P])
    d = np.sqrt(np.einsum("nll->nl", C)); Rr = C / (d[:, :, None] * d[:, None, :])
    return np.array([Rr[:, a, c].mean() for a, c in pr]), np.array([np.median(P[:, k] / np.einsum("nll->nl", C)[:, k]) for k in range(4)])


def obs(rows):
    Z = zl[rows]; return np.array([np.corrcoef(Z[:, a], Z[:, c])[0, 1] for a, c in pr])


print("rows", len(rw), "| pairs", lab)
print("observed            ", np.round(obs(rw), 3))
for a, m in models.items():
    r, nug = implied(m, rw); print(f"{a:4s} implied        ", np.round(r, 3), "| median nugget share by lag", np.round(nug, 3))
sid = st[rw]; ws = [(s, np.flatnonzero(sid == s)) for s in np.unique(sid)]
within = sum(len(ix) * obs(rw[ix]) for s, ix in ws if len(ix) > 30) / sum(len(ix) for s, ix in ws if len(ix) > 30)
print("observed within strata", np.round(within, 3))
bc = R["bclass"][rw] if "bclass" in R else None
if bc is not None:
    for c in np.unique(bc):
        ix = rw[bc == c]; print(f"burden class {c}: n {len(ix)} | observed", np.round(obs(ix), 3), "| NSC", np.round(implied(models["NSC"], ix)[0], 3))
j12 = R["lags"].index(12); ter = np.digitize(R["pred"][rw, j12], np.quantile(R["pred"][rw, j12], [1 / 3, 2 / 3]))
for t in range(3):
    ix = rw[ter == t]; print(f"forecast tercile {t}: n {len(ix)} | observed", np.round(obs(ix), 3), "| NSC", np.round(implied(models["NSC"], ix)[0], 3),
                              "| NFC", np.round(implied(models["NFC"], ix)[0], 3))
