"""Helpers for the aggregate-structure screens (floor_val.py's functions with explicit parameters): a storm-wide floor in NSC's
distance kernel, factor-form draws with an optional storm-level scale mixture of the shared block, and storm-total scores."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from joint_decision import TPTS, WTS
from joint_field import regions
from joint_gap import EVAL, MDRAW, cover, crps


def add_floor(model, phi0):
    phi0 = float(np.clip(phi0, 1e-6, 1 - 1e-6)); model.lphi = torch.nn.Parameter(torch.tensor(float(np.log(phi0 / (1 - phi0)))), requires_grad=False)
    ell = model.lell

    def kap(dist):
        p = torch.sigmoid(model.lphi)
        return (1 - p) * torch.exp(-dist / torch.exp(ell)) + p
    model.kap = kap
    return model


def draws(model, X, R, m, key, nu):
    """Latent draws [rows, MDRAW, 4]; nu = inf: Gaussian (NSC's law); finite nu: shared block times sqrt(omega), omega ~ InvGamma(nu/2, nu/2 - 1)."""
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); kap = model.kap(torch.as_tensor(dist)).double().numpy()
    n, K = a.shape[0], a.shape[2]; rng = np.random.default_rng(key); Lk = np.linalg.cholesky(kap + 1e-9 * np.eye(n))
    xi = np.einsum("ij,jkm->ikm", Lk, rng.standard_normal((n, K, MDRAW))); eta = rng.standard_normal((n, K, MDRAW)); eps = rng.standard_normal((n, 4, MDRAW))
    shared = np.einsum("ilk,ikm->ilm", a, xi); own = np.einsum("ilk,ikm->ilm", w, eta) + np.sqrt(psi)[:, :, None] * eps
    om = np.ones(MDRAW) if not np.isfinite(nu) else (nu / 2 - 1) / np.maximum(np.random.default_rng([*key, 77]).gamma(nu / 2, 1.0, MDRAW), 1e-12)
    return (np.sqrt(om)[None, None, :] * shared + own).transpose(0, 2, 1)


def storm_totals(R, E, pos, te, L, seed, arms):
    """Per-storm CRPS / total stock and 90% coverage of the storm total over the counties of its regions (storms with >= 2 regions)."""
    if L == "w":
        J = [R["lags"].index(x) for x in TPTS]; obs = R["Y"][:, J] * R["stock"][:, None]; v = te[np.isfinite(obs[te]).all(1)]
        y = WTS[0] * R["stock"][v] + (obs[v] * np.array(WTS[1:])).sum(1); st0 = 48.0 * R["stock"][v]
    else:
        J = [R["lags"].index(L)]; obs = R["Y"][:, J[0]] * R["stock"]; v = te[np.isfinite(obs[te])]; y = obs[v]; st0 = R["stock"][v]
    members, r_storm, _, _ = regions(R, v, np.random.default_rng(seed)); out = {a: [] for a in arms}; ids = []
    for s in np.unique(r_storm):
        ks = np.flatnonzero(r_storm == s)
        if len(ks) < 2:
            continue
        rows = np.concatenate([members[k] for k in ks]); ids.append(s); pv = pos[v[rows]]; stv = R["stock"][v[rows]]
        for a in arms:
            if L == "w":
                S = WTS[0] * stv[:, None] * np.ones((1, MDRAW))
                for k, (wt, j) in enumerate(zip(WTS[1:], J)):
                    S = S + wt * np.clip(R["pred"][v[rows], j][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            else:
                k = EVAL.index(L); S = np.clip(R["pred"][v[rows], J[0]][:, None] + E[a][pv, :, k].astype(np.float64), 0, 1.5) * stv[:, None]
            T = S.sum(0)[None, :]; Y = np.array([y[rows].sum()])
            out[a].append((float(crps(T, Y)[0] / max(st0[rows].sum(), 1.0)), float(cover(T, Y)[0][0])))
    return ids, {a: np.array(v_) for a, v_ in out.items()}


def pieces(model, X, R, m):
    """Correlation pieces of the rows m: R_E (shared block with the exponential kernel), R_1 (shared block with kernel 1) and R_own
    (own + nugget), all scaled by NSC's marginal standard deviations, so R_E + R_own is NSC's correlation matrix."""
    with torch.no_grad():
        a, w, psi = (t.double().numpy() for t in model(X[torch.as_tensor(m)]))
        dist = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1); E = np.exp(-dist / float(torch.exp(model.lell)))
    n, K = a.shape[0], a.shape[2]; Ab, Wb = a.reshape(4 * n, K), w.reshape(4 * n, K); one = np.ones((4, 4))
    S0 = Ab @ Ab.T; own = (Wb @ Wb.T) * np.kron(np.eye(n), one) + np.diag(psi.reshape(-1)); d = 1.0 / np.sqrt(np.diag(S0) + np.diag(own))
    D = np.outer(d, d)
    return S0 * np.kron(E, one) * D, S0 * D, own * D


def floor_moments(model, X, R, rw, zl, evecs, grid=np.linspace(0.0, 0.5, 101)):
    """Moment estimate of the storm-wide floor phi for each weight vector in evecs (dict name -> length-4 lead weights): the mean over
    same-storm pairs of regions (storm x 2-degree cell, >= 5 counties) in different cells of u_r u_r' / sqrt(v_r v_r') equals the mean
    implied correlation; also the excess kurtosis of the standardized regional sums under phi and the mean squared shared share."""
    members, r_storm, _, _ = regions(R, rw, np.random.default_rng(0)); P = {}
    num = {k: np.zeros_like(grid) for k in evecs}; den = {k: np.zeros_like(grid) for k in evecs}; npairs = 0
    for s in np.unique(r_storm):
        ks = np.flatnonzero(r_storm == s)
        for x in range(len(ks)):
            m1 = rw[members[ks[x]]]
            for y in range(x + 1, len(ks)):
                m2 = rw[members[ks[y]]]; m = np.r_[m1, m2]; n1 = len(m1); RE, R1, RO = pieces(model, X, R, m); z = zl[m].reshape(-1); npairs += 1
                for k_, lwt in evecs.items():
                    e = np.tile(np.asarray(lwt, float), len(m)); e1, e2 = e.copy(), e.copy(); e1[4 * n1:] = 0; e2[:4 * n1] = 0
                    q = lambda A, a_, b_: float(a_ @ A @ b_)  # noqa: E731
                    v1 = (1 - grid) * q(RE, e1, e1) + grid * q(R1, e1, e1) + q(RO, e1, e1); v2 = (1 - grid) * q(RE, e2, e2) + grid * q(R1, e2, e2) + q(RO, e2, e2)
                    c = (1 - grid) * q(RE, e1, e2) + grid * q(R1, e1, e2); num[k_] += (e1 @ z) * (e2 @ z) / np.sqrt(v1 * v2); den[k_] += c / np.sqrt(v1 * v2)
    for k_, lwt in evecs.items():
        diff = num[k_] - den[k_]; phi = float(grid[np.argmin(np.abs(diff))]) if diff[0] > 0 else 0.0; kz, s2 = [], []
        for mm in members:
            m = rw[mm]; RE, R1, RO = pieces(model, X, R, m); e = np.tile(np.asarray(lwt, float), len(m))
            sh = (1 - phi) * (e @ RE @ e) + phi * (e @ R1 @ e); v = sh + e @ RO @ e; kz.append(float(e @ zl[m].reshape(-1)) / np.sqrt(v)); s2.append((sh / v) ** 2)
        kz = np.array(kz); exk = float(np.mean(kz ** 4) / np.mean(kz ** 2) ** 2 - 3.0)
        P[k_] = dict(phi=phi, obs_minus_implied_at_0=float(diff[0] / max(npairs, 1)), excess_kurtosis=exk, mean_s2=float(np.mean(s2)),
                     p_abs_gt3=float(np.mean(np.abs(kz) > 3)))
    return P, dict(region_pairs=npairs, regions=len(members))
