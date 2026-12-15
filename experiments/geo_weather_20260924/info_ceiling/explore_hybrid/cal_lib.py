"""Library for the calendar-clock screens (TX14 cal_clock.py, TX15 cal_mix.py): the calendar-time clock kernel, NSC variants (NSCT,
NSCD; TX15: NSCTJ, NSCM, NSCMJ), terms, training and full-covariance draws. cal_clock.py's docstring follows. Exploratory, training period only (J4 split: storms 2018-22, peak origin; fold 4 plays the test, as floor_val.py). TX12/TX13:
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


CAL = ("NSCT", "NSCTJ")            # the calendar clock replaces the aligned one (amplitude s)
MIX = ("NSCM", "NSCMJ")            # aligned clock (amplitude s) + calendar clock (own amplitude sc), even split of STR's shared variance
JIT = ("NSCTJ", "NSCMJ")           # origin-time jitter: each county's clock starts at t_i + eps_i, eps_i ~ N(0, sigma^2) independent
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(9); GH_W = GH_W / GH_W.sum()


def gcal_j(model, dt):
    """gcal with the model's clock time scale; with jitter, averaged over eps_j - eps_i ~ N(0, 2 sigma^2) (Gauss-Hermite, 9 nodes)."""
    th = torch.exp(model.lth).double()
    if model.kind not in JIT:
        return gcal(dt, th)
    sg = torch.exp(model.lsig).double() * np.sqrt(2.0); d = dt.double()
    return sum(float(w_) * gcal(d + sg * float(x_), th) for x_, w_ in zip(GH_X, GH_W))


def make(kind, d, cfg, p0):
    import types
    m = js.make_nsc(d, cfg, p0); m.kind = kind
    if kind == "NSCD":
        m.ltau = torch.nn.Parameter(torch.tensor(float(np.log(24.0))))
    if kind in JIT:
        m.lsig = torch.nn.Parameter(torch.tensor(float(np.log(3.0))))
    if kind in MIX:
        with torch.no_grad():
            m.base[0] = 0.5 * float(np.log(p0["ss"] / 2.0))
        m.head_c = torch.nn.Linear(jn.HIDDEN, 1); torch.nn.init.zeros_(m.head_c.weight); torch.nn.init.zeros_(m.head_c.bias)
        m.base_c = torch.nn.Parameter(torch.tensor(0.5 * float(np.log(p0["ss"] / 2.0))))

        def sc(self, x):
            return torch.exp(self.base_c + self.head_c(self.body(x))[:, 0])

        def fwd(self, x):
            a, w, psi = type(self).forward(self, x)
            td = torch.exp(self.ltd); Lg = js.bases_t(torch.exp(self.lth), td, td + torch.exp(self.ldl))[0].float()
            return torch.cat([a, self.sc(x)[:, None, None] * Lg[None]], dim=2), w, psi
        m.sc = types.MethodType(sc, m); m.forward = types.MethodType(fwd, m)
    return m


def cross(model, a, s, sc, ia, ja, dt):
    """Cross-county covariance numerators [P, 4, 4] (before the distance kernel and the variance normalization)."""
    rest = torch.einsum("plk,pmk->plm", a[ia][:, :, 4:6], a[ja][:, :, 4:6])
    if model.kind in CAL:
        return rest + (s[ia] * s[ja])[:, None, None] * gcal_j(model, dt).float()
    clk = torch.einsum("plk,pmk->plm", a[ia][:, :, :4], a[ja][:, :, :4])
    if model.kind == "NSCD":
        clk = clk * torch.exp(-dt.abs().float() / torch.exp(model.ltau))[:, None, None]
    if model.kind in MIX:
        clk = clk + (sc[ia] * sc[ja])[:, None, None] * gcal_j(model, dt).float()
    return rest + clk


def terms_t(model, X, zt, rw, pi, pj, d, dt):
    i0, i1 = torch.as_tensor(jn.IU[0]), torch.as_tensor(jn.IU[1])
    need = np.unique(np.concatenate([rw, pi, pj])); loc = np.full(X.shape[0], -1); loc[need] = np.arange(len(need))
    xn = X[torch.as_tensor(need)]; a, w, psi = model(xn); s = model.amps(xn)[0]; V = (a ** 2).sum(-1) + (w ** 2).sum(-1) + psi
    sc = model.sc(xn) if model.kind in MIX else None
    r = torch.as_tensor(loc[rw]); aw, ww, Vw = a[r], w[r], V[r]
    Cw = (torch.einsum("nlk,nmk->nlm", aw, aw) + torch.einsum("nlk,nmk->nlm", ww, ww)) / torch.sqrt(Vw[:, :, None] * Vw[:, None, :])
    zw = zt[torch.as_tensor(rw)]; tw = jn.nll2(Cw[:, i0, i1], zw[:, i0], zw[:, i1])
    ia, ja = torch.as_tensor(loc[pi]), torch.as_tensor(loc[pj]); kap = model.kap(torch.as_tensor(d))
    Cx = cross(model, a, s, sc, ia, ja, torch.as_tensor(dt)) * kap[:, None, None] / torch.sqrt(V[ia][:, :, None] * V[ja][:, None, :])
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
        xm = X[torch.as_tensor(m)]; a, w, psi = model(xm); s = model.amps(xm)[0]; sc = model.sc(xm) if model.kind in MIX else s
        a, w, psi, s, sc = (t.double().numpy() for t in (a, w, psi, s, sc))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
        n = len(m); one = np.ones((4, 4)); Ar = a[:, :, 4:6].reshape(4 * n, -1); Wb = w.reshape(4 * n, -1)
        C = (Ar @ Ar.T) * np.kron(kap, one) + (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1))
        K = np.zeros((n, n, 4, 4))
        if model.kind not in CAL:
            Ac = a[:, :, :4]; K = np.einsum("ilk,jmk->ijlm", Ac, Ac) * kap[:, :, None, None]
            if model.kind == "NSCD":
                K = K * np.exp(-np.abs(tabs[m][None, :] - tabs[m][:, None]) / float(torch.exp(model.ltau)))[:, :, None, None]
        if model.kind in CAL + MIX:
            amp = s if model.kind in CAL else sc
            for r0 in range(0, n, 256):
                dtm = tabs[m][None, :] - tabs[m][r0:r0 + 256, None]
                K[r0:r0 + 256] += ((kap[r0:r0 + 256] * np.outer(amp[r0:r0 + 256], amp))[:, :, None, None]
                                   * gcal_j(model, torch.as_tensor(dtm.reshape(-1))).numpy().reshape(-1, n, 4, 4))
            if model.kind in JIT:                     # a county shares its own jitter: its own block stays G (eps_i - eps_i = 0)
                z = torch.zeros(1); fix = (gcal(z, torch.exp(model.lth).double()) - gcal_j(model, z)).numpy()[0]
                ii = np.arange(n); K[ii, ii] += (amp ** 2)[:, None, None] * fix[None]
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

