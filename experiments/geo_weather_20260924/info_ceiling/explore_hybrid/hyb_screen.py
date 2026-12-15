"""Exploratory, training period only (J4 split: storms 2018-22, peak origin; fit on training folds 0-3, validate on fold 4; no
test-period data). Screen of a mechanism-anchored residual copula (NSC-R): NSC (trained on folds 0-3 by its composite likelihood,
then frozen) gives each variable's Gaussian conditional given the variables revealed before it (Cholesky of the permuted NSC
correlation); an ATC-type attention decoder (zero-initialized output, so training starts exactly at NSC) adds a 4-component
mixture correction: shifts and log-scales in units of the base conditional sd. Trained by full NLL with random orders; early
stopping on fold 4. Prints the fold-4 NLL per variable of NSC, NSC-R and (for reference) J19's ATC selection runs.
  python explore_hybrid/hyb_screen.py [D] [epochs]"""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import torch
from scipy.linalg import solve_triangular
import joint_atc as ja
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from joint_endog_nfc import rows_b
from joint_field import pairs
from joint_gap import SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
D = int(ARG[0]) if ARG else 32; EP = int(ARG[1]) if len(ARG) > 1 else 40; NL = 4

R, b = rows_b("J4", 0, False); fl = R["fold"]; elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig
Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
ok = tr & np.isfinite(zl).all(1); rw_f = np.flatnonzero(ok & (fl != jn.VAL_FOLD)); rw_v = np.flatnonzero(ok & (fl == jn.VAL_FOLD))


def capped(mask, key):
    pi, pj, dd = pairs(R, mask)
    if len(pi) > PAIR_CAP:
        k = np.sort(np.random.default_rng([SEED, key]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[k], pj[k], dd[k]
    return pi, pj, dd.astype(np.float32)


fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg_n = cf[i_n]["cfg"]
t0 = time.time(); nsc = js.make_nsc(X.shape[1], cfg_n, fits["STR"])
hn = jn.train(nsc, X, zt, rw_f, *capped(tr & (fl != jn.VAL_FOLD), 99), cfg_n, 2000, val=(rw_v, *capped(tr & (fl == jn.VAL_FOLD), 98)), seed=100 + i_n)
nsc.eval(); print(f"NSC on folds 0-3: best step {hn['best_step']} (J13 selection: {cf[i_n]['best_step']}), {time.time() - t0:.0f} s", flush=True)
it_f = ja.storm_items(R, Xn, zl, rw_f); it_v = ja.storm_items(R, Xn, zl, rw_v)
with torch.no_grad():
    FAC = {}
    for it in it_f + it_v:
        m = it[0]; a, w, psi = (t.double().numpy() for t in nsc(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); FAC[int(R["g"][m[0]])] = (a, w, psi, nsc.kap(torch.as_tensor(dist)).double().numpy())


def corr(s):
    a, w, psi, kap = FAC[s]; n, K = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(NL * n, K), w.reshape(NL * n, K); one = np.ones((NL, NL))
    C = (Ab @ Ab.T) * np.kron(kap, one) + (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1)); dg = np.sqrt(np.diag(C))
    return C / np.outer(dg, dg)


def base_cond(items, grp, rank, z):
    """Base (NSC) conditional mean and sd of every variable given those revealed before it."""
    B, T = z.shape; mu0 = np.zeros((B, T), np.float32); sd0 = np.ones((B, T), np.float32)
    for bb, i in enumerate(grp):
        t = len(items[i][2]); C = corr(int(R["g"][items[i][0][0]])); pi_ = np.argsort(rank[bb, :t].numpy()); zz = z[bb, :t].numpy().astype(np.float64)[pi_]
        L = np.linalg.cholesky(C[np.ix_(pi_, pi_)] + 1e-9 * np.eye(t)); eps = solve_triangular(L, zz, lower=True); dL = np.diag(L)
        mu0[bb, pi_] = zz - dL * eps; sd0[bb, pi_] = dL
    return torch.as_tensor(mu0), torch.as_tensor(sd0)


def nll_res(model, X_, z, dist, valid, rank, mu0, sd0):
    B, T = z.shape; h = model.encode(X_, dist, valid)
    tok = torch.cat([model.start.expand(B, 1, -1), h + model.val(z[..., None])], 1); dx = torch.cat([torch.zeros(B, T, 1), dist], 2)
    allow = torch.cat([torch.ones(B, T, 1, dtype=torch.bool), valid[:, None, :] & (rank[:, None, :] < rank[:, :, None])], 2); q = h
    for blk in model.dec:
        q = blk(q, tok, dx, allow)
    lw, mu, ls = model.mix(q); mean = mu0[..., None] + sd0[..., None] * mu; lsd = torch.log(sd0)[..., None] + ls
    lp = torch.logsumexp(lw - lsd - 0.5 * ((z[..., None] - mean) / lsd.exp()) ** 2 - 0.5 * np.log(2 * np.pi), -1)
    return -(lp * valid).sum() / valid.sum()


def val_nll(model):
    rng = np.random.default_rng([SEED, 19, 0]); tot, n = 0.0, 0
    with torch.no_grad():
        for grp in ja.batches(it_v, rng, shuffle=False):
            X_, z, dist, valid, rank = ja.collate(it_v, grp, rng); mu0, sd0 = base_cond(it_v, grp, rank, z); k = int(valid.sum())
            tot += float(nll_res(model, X_, z, dist, valid, rank, mu0, sd0)) * k; n += k
    return tot / n


model = ja.make_atc(Xn.shape[1], dict(D=D)); torch.nn.init.zeros_(model.out.weight); torch.nn.init.zeros_(model.out.bias)
v0 = val_nll(model); print(f"fold-4 NLL per variable: NSC (base) {v0:.5f} | J19 ATC selection runs: D=32 1.07624, D=64 1.01112 (epoch 39-40)", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=ja.LR_A); rng = np.random.default_rng([SEED, 0, 23]); best, wait = v0, 0
for e in range(1, EP + 1):
    t0 = time.time()
    for grp in ja.batches(it_f, rng):
        X_, z, dist, valid, rank = ja.collate(it_f, grp, rng); mu0, sd0 = base_cond(it_f, grp, rank, z)
        loss = nll_res(model, X_, z, dist, valid, rank, mu0, sd0); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    v = val_nll(model); print(f"  epoch {e}: NSC-R fold-4 NLL {v:.5f} ({time.time() - t0:.0f} s)", flush=True)
    if v < best - 1e-6:
        best, wait = v, 0
    else:
        wait += 1
        if wait >= ja.PAT:
            break
print(f"best NSC-R {best:.5f} vs NSC {v0:.5f}", flush=True)
