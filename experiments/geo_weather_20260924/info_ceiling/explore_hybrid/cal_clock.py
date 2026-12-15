"""Exploratory, training period only (J4 split: storms 2018-22, peak origin; fold 4 plays the test, as floor_val.py). TX12/TX13:
same-storm pair correlations of the normal scores follow the overlap of the two counties' forecast windows in calendar time
(t = the county's origin): they vanish once the origins are more than a window apart, and for an ordered pair (i's origin first)
i's 48 h error correlates with j's 24 h error but i's 24 h error does not correlate with j's 48 h error. NSC aligns every county's
clock at its own origin, so its kernel averages simultaneous and staggered pairs. Proposition A says the shared crews act in calendar
time; the clock is then one process C(t) per storm and county i's error is its increment over [t_i, t_i + L].
Candidates (NSC's J13 grid point; M1's protocol shifted by one fold: early stopping on fold 3, refit on folds 0-3 with the best step):
  NSC    as J13
  NSCT   calendar-time shared clock: s_i s_j G(L, L') -> s_i s_j Gc(t_j - t_i; L, L'), the covariance of the increments of one
         integrated-OU process over [t_i, t_i + L] and [t_j, t_j + L'] (Gc(0; .) = G; no new parameter)
  NSCD   symmetric control: s_i s_j G(L, L') exp(-|t_j - t_i| / tau), tau learned (time matters, no window structure)
Metrics: composite NLL of the fold-4 pairs (fold-4 normal scores through the training strata's residual distribution), by |dt|;
regional (storm x cell) CRPS and coverage at 48 h and on the workload; storm totals; both scenario seeds; full-covariance sampling with
shared normal draws, reordering IND's draws."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = sys.argv[:1]
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
import joint_flex as jf
import joint_holdout as jh
import joint_nfc as jn
import joint_nsc as js
from agg_lib import storm_totals
from cohort_kernel import data
from joint_endog_nfc import rows_b
from joint_field import boot_gain, pairs
from joint_gap import EVAL, MDRAW, SEED
from joint_struct import PAIR_CAP
torch.set_num_threads(2)
ARMS = ("IND", "NSC", "NSCT", "NSCD")
LE = torch.tensor(EVAL, dtype=torch.float64)


def gam(x, th):
    """Variogram of the integrated-OU clock (unit velocity variance, velocity correlation exp(-|u| / th))."""
    ax = x.abs()
    return 2 * th * ax - 2 * th ** 2 * (1 - torch.exp(-ax / th))


def gcal(dt, th):
    """[P, 4, 4] covariance of the clock increments over [t_i, t_i + L] and [t_j, t_j + L'] (dt = t_j - t_i), per Var over 48 h."""
    L, Lp, d = LE[None, :, None], LE[None, None, :], dt.double()[:, None, None]
    return 0.5 * (gam(L - d, th) + gam(d + Lp, th) - gam(L - Lp - d, th) - gam(d, th)) / gam(LE[-1:], th)


def make(kind, d, cfg, p0):
    m = js.make_nsc(d, cfg, p0); m.kind = kind
    if kind == "NSCD":
        m.ltau = torch.nn.Parameter(torch.tensor(float(np.log(24.0))))
    return m


def cross(model, a, s, ia, ja, dt):
    rest = torch.einsum("plk,pmk->plm", a[ia][:, :, 4:], a[ja][:, :, 4:])
    if model.kind == "NSCT":
        clk = (s[ia] * s[ja])[:, None, None] * gcal(dt, torch.exp(model.lth).double()).float()
    else:
        clk = torch.einsum("plk,pmk->plm", a[ia][:, :, :4], a[ja][:, :, :4])
        if model.kind == "NSCD":
            clk = clk * torch.exp(-dt.abs().float() / torch.exp(model.ltau))[:, None, None]
    return rest + clk


def terms_t(model, X, zt, rw, pi, pj, d, dt):
    i0, i1 = torch.as_tensor(jn.IU[0]), torch.as_tensor(jn.IU[1])
    need = np.unique(np.concatenate([rw, pi, pj])); loc = np.full(X.shape[0], -1); loc[need] = np.arange(len(need))
    xn = X[torch.as_tensor(need)]; a, w, psi = model(xn); s = model.amps(xn)[0]; V = (a ** 2).sum(-1) + (w ** 2).sum(-1) + psi
    r = torch.as_tensor(loc[rw]); aw, ww, Vw = a[r], w[r], V[r]
    Cw = (torch.einsum("nlk,nmk->nlm", aw, aw) + torch.einsum("nlk,nmk->nlm", ww, ww)) / torch.sqrt(Vw[:, :, None] * Vw[:, None, :])
    zw = zt[torch.as_tensor(rw)]; tw = jn.nll2(Cw[:, i0, i1], zw[:, i0], zw[:, i1])
    ia, ja = torch.as_tensor(loc[pi]), torch.as_tensor(loc[pj]); kap = model.kap(torch.as_tensor(d))
    Cx = cross(model, a, s, ia, ja, torch.as_tensor(dt)) * kap[:, None, None] / torch.sqrt(V[ia][:, :, None] * V[ja][:, None, :])
    tx = jn.nll2(Cx, zt[torch.as_tensor(pi)][:, :, None], zt[torch.as_tensor(pj)][:, None, :])
    return tw, tx


def mean_nll_t(model, X, zt, rw, pi, pj, d, dt, chunk=100_000):
    with torch.no_grad():
        tw, _ = terms_t(model, X, zt, rw, pi[:0], pj[:0], d[:0], dt[:0]); s_, n_ = float(tw.sum()), tw.numel()
        for c in range(0, len(pi), chunk):
            _, tx = terms_t(model, X, zt, rw[:0], pi[c:c + chunk], pj[c:c + chunk], d[c:c + chunk], dt[c:c + chunk])
            s_ += float(tx.sum()); n_ += tx.numel()
    return s_ / max(n_, 1)


def train_t(model, X, zt, rw, pi, pj, d, dt, cfg, steps, val=None, seed=0):
    """jn.train with the calendar-time cross terms (same optimizer, rate, subsets, seeds, evaluation cadence and patience)."""
    torch.manual_seed(SEED + seed); rng = np.random.default_rng([SEED, seed, 17])
    mlp = [p for n_, p in model.named_parameters() if n_.startswith(("body", "head"))]
    base = [p for n_, p in model.named_parameters() if not n_.startswith(("body", "head"))]
    opt = torch.optim.AdamW([dict(params=mlp, weight_decay=cfg["wd"]), dict(params=base, weight_decay=0.0)], lr=jn.LR)
    best, best_t, state, wait = np.inf, 0, None, 0
    if val is not None:
        best = mean_nll_t(model, X, zt, *val); state = {k: v.clone() for k, v in model.state_dict().items()}
    for t in range(1, steps + 1):
        bw = rng.choice(len(rw), max(1, int(jn.FRAC * len(rw))), replace=False); bp = rng.choice(len(pi), max(1, int(jn.FRAC * len(pi))), replace=False)
        tw, tx = terms_t(model, X, zt, rw[bw], pi[bp], pj[bp], d[bp], dt[bp]); loss = (tw.sum() + tx.sum()) / (tw.numel() + tx.numel())
        opt.zero_grad(); loss.backward(); opt.step()
        if val is not None and t % jn.EVAL_EVERY == 0:
            v = mean_nll_t(model, X, zt, *val)
            if v < best - 1e-7:
                best, best_t, wait = v, t, 0; state = {k: x.clone() for k, x in model.state_dict().items()}
            else:
                wait += jn.EVAL_EVERY
                if wait >= jn.PATIENCE:
                    break
    if val is not None:
        model.load_state_dict(state)
    return float(best), int(best_t)


def cov_full(model, X, R, m, tabs):
    """Full [4n, 4n] latent covariance of one storm's rows (row-major in county, lead), as joint_nfc.latents for NSC."""
    with torch.no_grad():
        xm = X[torch.as_tensor(m)]; a, w, psi = model(xm); s = model.amps(xm)[0]
        a, w, psi, s = (t.double().numpy() for t in (a, w, psi, s))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
        n = len(m); one = np.ones((4, 4)); Ar = a[:, :, 4:].reshape(4 * n, -1); Wb = w.reshape(4 * n, -1)
        C = (Ar @ Ar.T) * np.kron(kap, one) + (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1))
        if model.kind == "NSCT":
            th = torch.exp(model.lth).double(); K = np.empty((n, n, 4, 4))
            for r0 in range(0, n, 256):
                dtm = tabs[m][None, :] - tabs[m][r0:r0 + 256, None]
                K[r0:r0 + 256] = ((kap[r0:r0 + 256] * np.outer(s[r0:r0 + 256], s))[:, :, None, None]
                                  * gcal(torch.as_tensor(dtm.reshape(-1)), th).numpy().reshape(-1, n, 4, 4))
        else:
            Ac = a[:, :, :4]; K = np.einsum("ilk,jmk->ijlm", Ac, Ac) * kap[:, :, None, None]
            if model.kind == "NSCD":
                K = K * np.exp(-np.abs(tabs[m][None, :] - tabs[m][:, None]) / float(torch.exp(model.ltau)))[:, :, None, None]
        C = C + K.transpose(0, 2, 1, 3).reshape(4 * n, 4 * n)
    return C


def draw(C, key):
    n4 = C.shape[0]; N = np.random.default_rng(key).standard_normal((n4, MDRAW))
    for jit in (1e-9, 1e-7, 1e-5):
        try:
            Lc = np.linalg.cholesky(C + jit * np.eye(n4)); break
        except np.linalg.LinAlgError:
            continue
    return (Lc @ N).reshape(n4 // 4, 4, MDRAW).transpose(0, 2, 1)


def test_scores(R, zl, st, tr, te):
    """Fold-4 normal scores: each residual through its training stratum's empirical distribution (as the training ranks)."""
    jev = [R["lags"].index(L) for L in EVAL]; res = R["Y"][:, jev] - R["pred"][:, jev]; out = zl.copy()
    for s in np.unique(st[te]):
        m_tr = np.flatnonzero(tr & (st == s) & np.isfinite(res).all(1)); m_te = np.flatnonzero(te & (st == s))
        if len(m_tr) < 20:
            continue
        for k in range(len(jev)):
            ref = np.sort(res[m_tr, k]); x = res[m_te, k]; ok = np.isfinite(x)
            p = (np.searchsorted(ref, x[ok], side="left") + np.searchsorted(ref, x[ok], side="right")) / 2.0
            out[m_te[ok], k] = ndtri((p + 0.5) / (len(ref) + 1.0))
    return out


R, b = rows_b("J4", 0, False); fl0 = R["fold"].copy(); fl = fl0.copy(); fl[fl0 == jh.TEST] = 99; fl[fl0 == jn.VAL_FOLD] = jh.TEST; R["fold"] = fl
D = data(0, False)[0]; assert len(D) == len(R["g"])
tabs = ((pd.to_datetime(D.year.astype(int).astype(str) + "-01-01") - pd.Timestamp("2014-01-01")).dt.total_seconds().to_numpy() / 3600.0) + D.tpk.to_numpy(float)
elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < jh.TEST) & elig; te_mask = fl == jh.TEST
Xn = jn.features(R, tr); X = torch.as_tensor(Xn)
zl4 = test_scores(R, zl, st, tr, te_mask & elig); zt = torch.as_tensor(np.nan_to_num(zl4), dtype=torch.float32)


def pset(mask, cap_seed):
    rw_ = np.flatnonzero(mask & np.isfinite(zl4).all(1)); pi_, pj_, dd_ = pairs(R, mask)
    if len(pi_) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, cap_seed]).choice(len(pi_), PAIR_CAP, replace=False)); pi_, pj_, dd_ = pi_[kk], pj_[kk], dd_[kk]
    ok = np.isfinite(zl4[pi_]).all(1) & np.isfinite(zl4[pj_]).all(1); pi_, pj_, dd_ = pi_[ok], pj_[ok], dd_[ok]
    return rw_, pi_, pj_, dd_.astype(np.float32), (tabs[pj_] - tabs[pi_]).astype(np.float32)


P_in = pset(tr & (fl < 3), 99); P_v3 = pset(tr & (fl == 3), 98); P_all = pset(tr, 99); P_4 = pset(te_mask & elig, 97)
print(f"pairs: train(0-2) {len(P_in[1])} | val(3) {len(P_v3[1])} | refit(0-3) {len(P_all[1])} | fold-4 {len(P_4[1])} | fold-4 |dt| quantiles 50/90 "
      f"{np.quantile(np.abs(P_4[4]), [.5, .9]).round(1).tolist()}", flush=True)
fits, _ = jn.stored("J4", 0); cf = json.loads((jn.PARTS / "J13_J4_o0.json").read_text())["selection"]["NSC"]["configs"]
i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg = cf[i_n]["cfg"]
chk = make("NSC", X.shape[1], cfg, fits["STR"]); th0 = torch.exp(chk.lth).double().detach()
Lg, _, _ = js.bases_t(th0, torch.tensor(js.TD0), torch.tensor(js.TD0 + js.DL0)); G0 = (Lg @ Lg.T).numpy()
assert np.abs(gcal(torch.zeros(1), th0).numpy()[0] - (G0 - 1e-10 * np.eye(4))).max() < 1e-12, "Gc(0) must equal G (NSC adds 1e-10 jitter)"
with torch.no_grad():
    sel = np.arange(2000); a1 = jn.terms(chk, X, zt, P_in[0][:500], P_in[1][sel], P_in[2][sel], torch.as_tensor(P_in[3][sel]))
    a2 = terms_t(chk, X, zt, P_in[0][:500], P_in[1][sel], P_in[2][sel], P_in[3][sel], P_in[4][sel])
assert max(float((a1[0] - a2[0]).abs().max()), float((a1[1] - a2[1]).abs().max())) < 1e-5, "terms_t(NSC) must equal joint_nfc.terms"
models, info = {}, {}
for kind in ARMS[1:]:
    m0 = make(kind, X.shape[1], cfg, fits["STR"]); bv, bt = train_t(m0, X, zt, *P_in, cfg, jn.STEPS_MAX, val=P_v3, seed=100 + i_n)
    mdl = make(kind, X.shape[1], cfg, fits["STR"]); train_t(mdl, X, zt, *P_all, cfg, max(bt, 1), val=None, seed=100 + i_n); mdl.eval(); models[kind] = mdl
    with torch.no_grad():
        _, tx = terms_t(mdl, X, zt, P_4[0][:0], P_4[1], P_4[2], P_4[3], P_4[4]); txp = tx.mean((1, 2)).double().numpy()
    info[kind] = dict(val3=bv, step=bt, nll4=mean_nll_t(mdl, X, zt, *P_4), txp=txp, glob=mdl.globals_())
    extra = f" tau {float(torch.exp(mdl.ltau)):.1f} h" if kind == "NSCD" else ""
    print(f"{kind}: fold-3 best NLL {bv:.5f} at step {bt} | fold-4 composite NLL {info[kind]['nll4']:.5f} | globals "
          + json.dumps({k: round(v, 2) for k, v in info[kind]['glob'].items()}) + extra, flush=True)
adt = np.abs(P_4[4]); gs = R["g"][P_4[1]]
for kind in ("NSCT", "NSCD"):
    dlt = info[kind]["txp"] - info["NSC"]["txp"]; cells = []
    for t0, t1 in ((0, 6), (6, 24), (24, 48), (48, 1e9)):
        s_ = (adt >= t0) & (adt < t1)
        cells.append(f"|dt| [{t0:g},{t1:g}) n {int(s_.sum())}: {dlt[s_].mean():+.5f}±{dlt[s_].std() / np.sqrt(max(s_.sum(), 1)):.5f}")
    us = np.unique(gs); rng = np.random.default_rng(SEED + 3); tot = pd.Series(dlt).groupby(gs).sum().reindex(us).to_numpy(); cnt = pd.Series(dlt).groupby(gs).size().reindex(us).to_numpy()
    bs = [tot[k].sum() / cnt[k].sum() for k in (rng.integers(0, len(us), len(us)) for _ in range(400))]
    print(f"fold-4 cross-county NLL {kind} - NSC (negative = better): overall {dlt.mean():+.5f} storm-boot 95% [{np.quantile(bs, .025):+.5f}, {np.quantile(bs, .975):+.5f}] | "
          + " | ".join(cells), flush=True)
te = np.flatnonzero(fl == jh.TEST); jf.ARMS = ARMS; jf.COMP = (("NSCT", "NSC"), ("NSCD", "NSC"), ("NSCT", "NSCD"), ("NSC", "IND"), ("NSCT", "IND"))
for sd in (0, 1):
    E, te_, pos = jh.generate(R, st, pools, {k: fits[k] for k in ("COP", "SEP", "STR")}, sd); base = SEED + sd; E = {"IND": E["IND"]}
    for a_ in ARMS[1:]:
        E[a_] = np.empty_like(E["IND"])
    for s in np.unique(R["g"][te]):
        m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = [base, int(s) % (2 ** 31), 7]
        for a_ in ARMS[1:]:
            Z = draw(cov_full(models[a_], X, R, m, tabs), key)
            E[a_][p_] = np.take_along_axis(srt, np.argsort(np.argsort(Z, axis=1), axis=1), axis=1)
    print(f"seed {sd}:", flush=True)
    for L in (24, 48, "w"):
        r = jf.one_lag(R, E, pos, te, L, SEED + L) if L != "w" else jf.one_work(R, E, pos, te, SEED + 7)
        print(f"  regions {L}: {r['regions']} regions, {r['storms']} storms | " + " | ".join(f"{a_} cov {r['arms'][a_]['coverage90_region']:.3f}" for a_ in ARMS)
              + " | gains " + json.dumps({c: [round(100 * x, 2) for x in g] for c, g in r["gains"].items()}), flush=True)
        if L == 24:
            continue
        ids, T = storm_totals(R, E, pos, te, L, SEED + (L if L != "w" else 7), ARMS)
        g = {f"{a_}_vs_NSC": [round(100 * x, 2) for x in boot_gain(T[a_][:, 0], T["NSC"][:, 0], np.random.default_rng(SEED + 9))] for a_ in ("NSCT", "NSCD")}
        print(f"  storm totals {L}: {len(ids)} storms | coverage " + json.dumps({a_: round(float(T[a_][:, 1].mean()), 3) for a_ in ARMS}) + " | gains " + json.dumps(g), flush=True)
