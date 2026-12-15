"""Descriptive, training storms only (peak origin; both out-of-time splits: 2018-22 and 2018-25). J21: ATC's lead over NSC on the peak
workload comes from the 50 largest test storms. ATC's encoder sees the whole storm; NSC's amplitudes see only the county's own state.
Question: does NSC mis-state the regional dependence as a function of storm-level context? NSC is refitted on all training storms as in
J13. For every training region (storm x 2-degree cell, >= 5 counties): u = regional sum of the normal scores (workload-weighted over the
four leads, and at 48 h), zhat_NSC = u / sd_NSC(u) and zhat_IND = u / sd_IND(u). Reported by bins of storm size (counties in the storm)
and of the storm's customers out: mean zhat_NSC^2 (1 if NSC's variance is right), mean zhat_IND^2 (the observed design effect) and the
mean NSC-implied design effect e'Re / e'e (what NSC thinks it is); storm-cluster bootstrap intervals for mean zhat_NSC^2."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import torch
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from joint_decision import WTS
from joint_endog_nfc import rows_b
from joint_field import pairs, regions
from joint_gap import SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
LWT = np.array(WTS[1:], float)


def corr_block(model, X, R, m):
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
    n, K = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(4 * n, K), w.reshape(4 * n, K); one = np.ones((4, 4))
    C = (Ab @ Ab.T) * np.kron(kap, one) + (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1)); d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def boot_mean(x, cl, rng, B=1000):
    u, inv = np.unique(cl, return_inverse=True); s = np.bincount(inv, x); c = np.bincount(inv); k = len(u); out = np.empty(B)
    for i in range(B):
        j = rng.integers(0, k, k); out[i] = s[j].sum() / c[j].sum()
    return [round(float(x.mean()), 3), round(float(np.quantile(out, .025)), 3), round(float(np.quantile(out, .975)), 3)]


for split in ("J4", "J11"):
    R, b = rows_b(split, 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, _ = jn.stored(split, 0); cf = json.loads((jn.PARTS / f"J13_{split}_o0.json").read_text())["selection"]["NSC"]["configs"]
    i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"])
    nsc = js.make_nsc(X.shape[1], cf[i_n]["cfg"], fits["STR"]); jn.train(nsc, X, zt, rw, pi, pj, dd.astype(np.float32), cf[i_n]["cfg"], cf[i_n]["best_step"], val=None, seed=100 + i_n); nsc.eval()
    g = R["g"]; ust, cnt = np.unique(g, return_counts=True); nst = dict(zip(ust.tolist(), cnt.tolist()))
    cust = dict(zip(ust.tolist(), np.bincount(np.unique(g, return_inverse=True)[1], R["stock"]).tolist()))
    members, r_storm, _, _ = regions(R, rw, np.random.default_rng(0))
    rec = {"work": [], "L48": []}
    for mm, s in zip(members, r_storm):
        m = rw[mm]; n = len(m); Rm = corr_block(nsc, X, R, m); z = zl[m].reshape(-1)
        e48 = np.zeros(4 * n); e48[3::4] = 1.0
        for key, e in (("work", np.tile(LWT, n)), ("L48", e48)):
            u = float(e @ z); vN = float(e @ Rm @ e); vI = float(e @ e)
            rec[key].append((u * u / vN, u * u / vI, vN / vI, nst[int(s)], cust[int(s)], int(s), n))
    print(f"{split} peak: NSC ell {nsc.globals_()['ell']:.0f} km | training regions {len(members)} in {len(np.unique(r_storm))} storms", flush=True)
    for key in ("work", "L48"):
        A = np.array(rec[key]); zN, zI, de, ns, cs, cl = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5]
        for name, v, edges in (("storm counties", ns, [20, 50, 100, 300]), ("storm customers out", cs, list(np.quantile(cs, [.2, .4, .6, .8])))):
            bn = np.digitize(v, edges); rows = []
            for k in range(len(edges) + 1):
                sel = bn == k
                if sel.sum() < 10:
                    continue
                rows.append(f"bin{k} (n {int(sel.sum())}, storms {len(np.unique(cl[sel]))}): NSC z2 {boot_mean(zN[sel], cl[sel], np.random.default_rng(k))} | "
                            f"observed DE {zI[sel].mean():.2f} | NSC DE {de[sel].mean():.2f}")
            print(f"  {key} by {name} (edges {[round(float(x)) for x in edges]}):\n    " + "\n    ".join(rows), flush=True)
