"""AsymODE host: two process-specific rate networks driving one outage stock.

    p_t = clip(p_{t-1} + u_t (1 - p_{t-1}) - r_t p_{t-1}, 0, 1),   t = 72..215,
    p_71 = observed.

Damage (served population): a two-hidden-layer MLP of width 32 on the damage
inputs x^U (weather and causal weather summaries only), a learned logit smoother
lbar_t = f_t lbar_{t-1} + (1 - f_t) l_t with f_t = sigmoid(w.x^U_t + b), an
occurrence gate pi_t on instantaneous hazard composites, and a small background
rate:  u_t = clip(0.5 pi_t sigmoid(lbar_t) + 0.015 sigmoid(bg(x^U_t)), 0, 0.515).

Recovery (outaged population): an independent two-hidden-layer MLP of width 16,
recomputed every hour: r_t = 0.5 sigmoid(F_R(x^R_t)).

W is this host as is. GCRK replaces the damage MLP's second linear layer with
`asymode.gcrk.GCRKLayer`, reusing the same W2/b2 parameters; nothing else
changes. Rates do not read the stock, so all hourly rates are computed in one
vectorised pass and only the two scalar recursions (logit smoother, stock) are
sequential; both have hand-written adjoints.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .gcrk import GCRKLayer

ORIGIN = 72          # first forecast hour; p_71 is the last observed value
U_CAP, R_CAP, BKG_CAP = 0.5, 0.5, 0.015


# --------------------------------------------------------------- scalar recursions
class _Inertia(torch.autograd.Function):
    """y_0 = x_0; y_s = g_s y_{s-1} + (1 - g_s) x_s   (rows independent)."""

    @staticmethod
    def forward(ctx, x, g):
        y = torch.empty_like(x)
        y[:, 0] = x[:, 0]
        for s in range(1, x.shape[1]):
            y[:, s] = g[:, s] * y[:, s - 1] + (1.0 - g[:, s]) * x[:, s]
        ctx.save_for_backward(x, g, y)
        return y

    @staticmethod
    def backward(ctx, gy):
        x, g, y = ctx.saved_tensors
        gx = torch.empty_like(x)
        gg = torch.zeros_like(g)
        acc = gy[:, -1].clone()
        for s in range(x.shape[1] - 1, 0, -1):
            gx[:, s] = acc * (1.0 - g[:, s])
            gg[:, s] = acc * (y[:, s - 1] - x[:, s])
            acc = gy[:, s - 1] + acc * g[:, s]
        gx[:, 0] = acc
        return gx, gg


class _Stock(torch.autograd.Function):
    """p_s = clip(p_{s-1} + u_s (1 - p_{s-1}) - r_s p_{s-1}, 0, 1), p_{-1} = y0."""

    @staticmethod
    def forward(ctx, u, r, y0):
        y = torch.empty_like(u)
        p = y0
        for s in range(u.shape[1]):
            p = (p + u[:, s] * (1.0 - p) - r[:, s] * p).clamp(0.0, 1.0)
            y[:, s] = p
        ctx.save_for_backward(u, r, y0, y)
        return y

    @staticmethod
    def backward(ctx, gy):
        u, r, y0, y = ctx.saved_tensors
        gu = torch.empty_like(u)
        gr = torch.empty_like(r)
        acc = torch.zeros_like(y0)
        for s in range(u.shape[1] - 1, -1, -1):
            prev = y0 if s == 0 else y[:, s - 1]
            pre = prev + u[:, s] * (1.0 - prev) - r[:, s] * prev
            acc = acc + gy[:, s]
            acc = torch.where((pre < 0.0) | (pre > 1.0), torch.zeros_like(acc), acc)
            gu[:, s] = acc * (1.0 - prev)
            gr[:, s] = -acc * prev
            acc = acc * (1.0 - u[:, s] - r[:, s])
        return gu, gr, acc


rate_inertia = _Inertia.apply
stock_path = _Stock.apply


def rate_inertia_loop(x, g):
    out = [x[:, 0]]
    for s in range(1, x.shape[1]):
        out.append(g[:, s] * out[-1] + (1.0 - g[:, s]) * x[:, s])
    return torch.stack(out, 1)


def stock_path_loop(u, r, y0):
    p, out = y0, []
    for s in range(u.shape[1]):
        p = (p + u[:, s] * (1.0 - p) - r[:, s] * p).clamp(0.0, 1.0)
        out.append(p)
    return torch.stack(out, 1)


def stock_path_capacity(u, r, y0, kl, kb):
    """Stock with capacity-limited, regionally slowed restoration (plain autograd):
    p_s = clip(p_{s-1} + u_s (1 - p_{s-1}) - r_s p_{s-1} / ((1 + kl r_s p_{s-1}) (1 + kb)), 0, 1), p_{-1} = y0.
    kl: scalar >= 0, kb: [B] >= 0 (held over the rollout) or [B, T] (time-varying burden, RKD); with both zero this is
    stock_path."""
    p, out = y0, []
    inv = 1.0 / (1.0 + kb)
    tv = inv.dim() == 2
    for s in range(u.shape[1]):
        iv = inv[:, s] if tv else inv
        p = (p + u[:, s] * (1.0 - p) - r[:, s] * p * iv / (1.0 + kl * r[:, s] * p)).clamp(0.0, 1.0)
        out.append(p)
    return torch.stack(out, 1)


SIR_GAIN = 10.0          # the infection rate may reach ten times the cap of the damage rate


def stock_path_sir(u, r, y0, kl, kb, eps):
    """Control (notes/THREE_ASYMMETRIES_SCOPE_20261223_ZH.md): SIR-type damage, both flows scale with the customers already out,
    with a learned seed eps >= 0,
        p_s = clip(p_{s-1} + 10 u_s (p_{s-1} + eps) (1 - p_{s-1}) - r_s p_{s-1} / ((1 + kl r_s p_{s-1}) (1 + kb)), 0, 1)."""
    p, out = y0, []
    inv = 1.0 / (1.0 + kb)
    for s in range(u.shape[1]):
        p = (p + SIR_GAIN * u[:, s] * (p + eps) * (1.0 - p) - r[:, s] * p * inv / (1.0 + kl * r[:, s] * p)).clamp(0.0, 1.0)
        out.append(p)
    return torch.stack(out, 1)


def stock_path_queue(u, r, y0, m0, k0, base, val, dst, src):
    """Shared repair load (QL, notes/QUEUE_LOAD_SCOPE_20261222_ZH.md), plain autograd:
        hit_s = u_s (1 - p_{s-1}),   L_s = k0 D_{s-1} + N_{s-1},
        p_s = clip(p_{s-1} + hit_s - r_s p_{s-1} / (1 + L_s), 0, 1),
        D_s = D_{s-1} + hit_s,   N_s = N_{s-1} + sum_{edges e into the unit} val_e hit_{s, src(e)}.
    The load counts the damage of the storm so far, in the unit (D, from m0 = its largest outage before the origin) and
    around it (N, from base = the rings' largest outage before the origin times the ring weights), not the outage still
    standing. k0 = 0, base = 0 and no edge weight give stock_path."""
    p, D, N, out = y0, m0, base, []
    for s in range(u.shape[1]):
        hit = u[:, s] * (1.0 - p)
        p = (p + hit - r[:, s] * p / (1.0 + k0 * D + N)).clamp(0.0, 1.0)
        out.append(p)
        D = D + hit
        N = N.index_add(0, dst, val * hit[src])
    return torch.stack(out, 1)


def stock_path_open(u, r, y0, k0, kv, base, w, ring, dst, src):
    """The equation of the paper hour by hour (QO, notes/ONE_EQUATION_SCOPE_20261224_ZH.md), plain autograd:
        p_s = clip(p_{s-1} + u_s (1 - p_{s-1}) - r_s p_{s-1} / (1 + L_s), 0, 1),   L_s = k0 p_{s-1} + sum_k kv_k b_{k,s-1},
        b_{k,s} = max(b_{k,-1} + sum_{edges e of ring k into the unit} w_e (p_{s, src(e)} - y0_{src(e)}), 0).
    The load is the outage still open, own and around. base [B, K] = the rings' recorded outage fractions at the origin; from
    there they move with the model's own forecasts of the sampled counties (w sums to one over a ring's edges). No edge and
    k0 = 0 give stock_path_capacity with kl = 0 and kb = base @ kv."""
    p, b, out = y0, base, []
    key, flat = dst * base.shape[1] + ring, base.reshape(-1)
    for s in range(u.shape[1]):
        p = (p + u[:, s] * (1.0 - p) - r[:, s] * p / (1.0 + k0 * p + b @ kv)).clamp(0.0, 1.0)
        out.append(p)
        b = flat.index_add(0, key, w * (p - y0)[src]).clamp_min(0.0).reshape(base.shape)
    return torch.stack(out, 1)


def stock_path_open_off(u, r, y0, k0, kv, base, w, ring, dst, src, eps=None, ku=None, cap=1.0):
    """Controls of stock_path_open (notes/ONE_EQUATION_SCOPE_20261224_ZH.md): the same load in the repair flow, and
      eps  no populations: damage 10 u_s (p_{s-1} + eps) (1 - p_{s-1}), as in stock_path_sir
      ku   no inputs: the load around also adds to the damage hazard, u_s <- cap - (cap - u_s) exp(-sum_k ku_k b_{k,s-1})
    eps = None and ku = 0 give stock_path_open."""
    p, b, out = y0, base, []
    key, flat = dst * base.shape[1] + ring, base.reshape(-1)
    for s in range(u.shape[1]):
        us = u[:, s] if ku is None else cap - (cap - u[:, s]) * torch.exp(-(b @ ku))
        hit = us * (1.0 - p) if eps is None else SIR_GAIN * us * (p + eps) * (1.0 - p)
        p = (p + hit - r[:, s] * p / (1.0 + k0 * p + b @ kv)).clamp(0.0, 1.0)
        out.append(p)
        b = flat.index_add(0, key, w * (p - y0)[src]).clamp_min(0.0).reshape(base.shape)
    return torch.stack(out, 1)


def stock_path_granular(u, r, y0, kl, kb, phi, rho_c, rho_f):
    """Granular out-stock (GRAN, notes/GRANULAR_RESTORATION_SCOPE_20261212_ZH.md): the stock is a coarse part c (few large
    failures) restored at rho_c >= 1 times the host's rate and a fine part f (many small failures) restored at rho_f <= 1
    times it,
        g_s = 1 / ((1 + kl r_s p_{s-1}) (1 + kb)),   a_s = u_s (1 - p_{s-1}),
        c_s = clip(c_{s-1} + (1 - phi) a_s - min(rho_c r_s g_s, 1) c_{s-1}),   f_s = clip(f_{s-1} + phi a_s - rho_f r_s g_s f_{s-1}),
        p_s = clip(c_s + f_s, 0, 1),   c_{-1} = (1 - phi) y0,   f_{-1} = phi y0.
    phi [B]; rho_c, rho_f scalars. rho_c = rho_f = 1 gives stock_path_capacity for any phi (checked in the smoke)."""
    c, f, out = (1.0 - phi) * y0, phi * y0, []
    inv = 1.0 / (1.0 + kb)
    tv = inv.dim() == 2
    for s in range(u.shape[1]):
        iv = inv[:, s] if tv else inv
        p = c + f
        g = r[:, s] * iv / (1.0 + kl * r[:, s] * p)
        a = u[:, s] * (1.0 - p)
        c = (c + (1.0 - phi) * a - (rho_c * g).clamp(max=1.0) * c).clamp(0.0, 1.0)
        f = (f + phi * a - rho_f * g * f).clamp(0.0, 1.0)
        out.append((c + f).clamp(0.0, 1.0))
    return torch.stack(out, 1)


def stock_path_weibull(u, r, y0, kl, kb, k, m0):
    """Region-shaped restoration hazard (WS, notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): the capacity path's
    restoration runs in operational time with a Weibull shape k_i. The state carries, besides the stock p, the
    cumulative operational hazard e of the out customers (e_{-1} = -ln(y0 / max(m0, y0)), m0 = the unit's maximum in the
    72 h before the origin). In hour s, with x_s = r_s / ((1 + kl r_s p_{s-1}) (1 + kb)) the capacity path's rate and
    H = (e^(1/k) + x_s)^k,
        p_s = clip(p_{s-1} + u_s (1 - p_{s-1}) - (H - e_{s-1}) p_{s-1}, 0, 1),
        e_s = H S / (S + u_s (1 - p_{s-1})),   S = max(p_{s-1} (1 - H + e_{s-1}), 0)   (new outages enter with e = 0).
    This is the host's Euler step in operational time: k = 1 gives stock_path_capacity exactly (H - e = x), and as the
    step shrinks a pure restoration converges to the Weibull curve p / p_peak = exp(-(sum x)^k) (k > 1: slow start, then
    fast; k < 1: fast start, long tail)."""
    p, out = y0, []
    e = -torch.log((y0 / torch.maximum(m0, y0).clamp(min=1e-6)).clamp(min=1e-6, max=1.0))
    inv = 1.0 / (1.0 + kb)
    tv = inv.dim() == 2
    for s in range(u.shape[1]):
        iv = inv[:, s] if tv else inv
        x = r[:, s] * iv / (1.0 + kl * r[:, s] * p)
        H = (e.clamp(min=1e-12).pow(1.0 / k) + x).pow(k)
        share = H - e
        a = u[:, s] * (1.0 - p)
        surv = (p - share * p).clamp(min=0.0)
        p = (p + a - share * p).clamp(0.0, 1.0)
        e = H * surv / (surv + a).clamp(min=1e-12)
        out.append(p)
    return torch.stack(out, 1)


def stock_path_frailty(u, r, y0, kl, kb, theta, m0, progressive=True, ratio=None):
    """Residual frailty (RF, notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): the outage present at the origin (residual q)
    and the outage that arrives after it (new n) are restored at the capacity path's rate x_s = r_s / ((1 + kl r_s p)(1 + kb)),
    the residual slowed by a gamma-frailty factor g. Under gamma frailty with variance theta, the population hazard of
    customers that have been exposed to cumulative baseline hazard e is h0 / (1 + theta e) and the surviving fraction is
    (1 + theta e)^(-1/theta); a residual at y0 / m0 of its 72-h maximum m0 therefore starts at g = (y0 / m0)^theta and, as
    e grows by x_s per hour, g_s = g_{s-1} / (1 + theta x_s g_{s-1}). In hour s (p = q + n):
        q_s = q - x_s g q,   n_s = n - x_s n + u_s (1 - p).
    theta = 0 gives g = 1 and the capacity path exactly (q + n follows its recursion).
    progressive = False (DR, notes/RESTORATION_GEOMETRY_SCOPE_20261212_ZH.md): g stays at its origin value
    (y0 / m0)^theta over the rollout, so a stock at its peak (y0 = m0) follows the capacity path exactly. ratio: the
    depletion ratio given directly (DR's permuted null); default y0 / max(m0, y0)."""
    q, n, out = y0, torch.zeros_like(y0), []
    if ratio is None:
        ratio = y0 / torch.maximum(m0, y0).clamp(min=1e-6)
    ratio = ratio.clamp(min=1e-6, max=1.0)
    g = torch.exp(theta * torch.log(ratio))
    inv = 1.0 / (1.0 + kb)
    tv = inv.dim() == 2
    for s in range(u.shape[1]):
        iv = inv[:, s] if tv else inv
        p = q + n
        x = r[:, s] * iv / (1.0 + kl * r[:, s] * p)
        a = u[:, s] * (1.0 - p)
        q = (q - x * g * q).clamp(min=0.0)
        n = (n - x * n + a).clamp(min=0.0)
        if progressive:
            g = g / (1.0 + theta * x * g)
        out.append((q + n).clamp(0.0, 1.0))
    return torch.stack(out, 1)


def stock_path_coxian(u, r, y0, kl, kb, mu, nu, pre_inc):
    """CK (notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md): age-structured restoration in operational time with an
    M-phase Coxian cohort kernel. Out customers sit in phases 1..M; new outage enters phase 1. In hour s, with the capacity
    path's restoration fraction rho_s = r_s / ((1 + kl r_s p_{s-1}) (1 + kb)), a customer in phase i is restored with
    probability 1 - (1 - rho_s)^mu_i and otherwise moves on to phase i + 1 with probability 1 - (1 - rho_s)^nu_i (nothing
    leaves phase M but restoration). The new outage of hour s, u_s (1 - p_{s-1}), enters phase 1 and is first restored in
    hour s + 1 (as in the host). The phase split of y0 at the origin is that of the pre-origin arrivals pre_inc [B, H]
    (oldest first) run through the same phases at the first hour's rate rho_0 (held over the prefix).
    mu [B or 1, M] >= 0, nu [B or 1, M - 1] >= 0. mu = 1 in every phase gives stock_path_capacity exactly, whatever nu and
    the split (every customer then loses rho_s each hour)."""
    inv = 1.0 / (1.0 + kb)
    tv = inv.dim() == 2
    M = mu.shape[-1]

    def step(x, lq):                       # lq = log(1 - rho) [B]; restoration, then progression among the survivors
        s_ = x * torch.exp(mu * lq[:, None])
        mv = s_[:, :-1] * (1.0 - torch.exp(nu * lq[:, None]))
        return s_ - torch.cat([mv, torch.zeros_like(s_[:, :1])], 1) + torch.cat([torch.zeros_like(s_[:, :1]), mv], 1)

    rho0 = (r[:, 0] * (inv[:, 0] if tv else inv) / (1.0 + kl * r[:, 0] * y0)).clamp(max=0.999)
    lq0 = torch.log1p(-rho0)
    e1 = torch.zeros(y0.shape[0], M, dtype=y0.dtype, device=y0.device); e1[:, 0] = 1.0
    x = torch.zeros_like(e1)
    for h in range(pre_inc.shape[1]):
        x = step(x, lq0) + pre_inc[:, h:h + 1] * e1
    tot = x.sum(1, keepdim=True)
    x = y0[:, None] * torch.where(tot > 1e-12, x / tot.clamp(min=1e-12), e1)
    p, out = y0, []
    for s in range(u.shape[1]):
        iv = inv[:, s] if tv else inv
        rho = (r[:, s] * iv / (1.0 + kl * r[:, s] * p)).clamp(max=0.999)
        a = u[:, s] * (1.0 - p)
        x = step(x, torch.log1p(-rho)) + a[:, None] * e1
        p = x.sum(1).clamp(0.0, 1.0)
        out.append(p)
    return torch.stack(out, 1)


class CohortKernel(nn.Module):
    """CK: deep Coxian survival kernel of an outage cohort in operational time (notes/RESTORATION_KERNEL_TIME_SCOPE_20261212_ZH.md),
        mu_i(z) = exp(clip(a_i + v_i . z, -3, 3)) (restoration hazard of phase i relative to the host's),
        nu_i(z) = exp(clip(c_i + w_i . z, -3, 3)) (progression from phase i to i + 1),   M = 3 phases.
    a = 0 (mu = 1) and v = w = 0 at the start, so the arm equals its host exactly (paired initialisation); c = 0. d_z = 0:
    stationary kernel (the same phases for every county). Phase-type kernels are dense among lifetime laws, so the
    finite state keeps the cost at M times the host without restricting the shape (pause, then fast, then tail)."""

    M = 3

    def __init__(self, d_z: int):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(self.M))
        self.c = nn.Parameter(torch.zeros(self.M - 1))
        self.v = nn.Parameter(torch.zeros(d_z, self.M)) if d_z > 0 else None
        self.w = nn.Parameter(torch.zeros(d_z, self.M - 1)) if d_z > 0 else None

    @torch.no_grad()
    def project_(self) -> None:
        self.a.clamp_(-3.0, 3.0); self.c.clamp_(-3.0, 3.0)

    def forward(self, z):
        ea, ec = self.a[None, :], self.c[None, :]
        if self.v is not None and z is not None:
            ea, ec = ea + z @ self.v, ec + z @ self.w
        return torch.exp(ea.clamp(-3.0, 3.0)), torch.exp(ec.clamp(-3.0, 3.0))


class ResidualFrailty(nn.Module):
    """RF: theta_i = F_SCALE (c + v . z_i) >= 0, z_i the regional burden at the origin (log1p(100 b), three rings, >= 0);
    c, v >= 0 (projected) start at zero, so theta = 0 and the arm equals its host at the start (paired initialisation)."""

    F_SCALE = 2.0

    def __init__(self, d_z: int):
        super().__init__()
        self.v = nn.Parameter(torch.zeros(d_z))
        self.c = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def project_(self) -> None:
        self.c.clamp_(min=0.0); self.v.clamp_(min=0.0)

    def forward(self, z: torch.Tensor):
        return self.F_SCALE * (self.c + z @ self.v)


class RestorationField(nn.Module):
    """RRF (experiments/geo_weather_20260924/notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): a latent event-level
    restoration-speed field eta ~ GP(0, K) over counties with the non-stationary deep kernel
        K(i, j) = a(z_i) a(z_j) exp(-d_ij^2 / (2 ell^2)),   a(z) = softplus(MLP(z)) > 0,   d = chordal distance,
    z = public county context joined with the regional state of the neighbourhood (burden rings at the origin): the field's
    amplitude varies with place (R2N F4) and its information with the regional load (R2N-F2), its range does not (N4/N5).
    K is positive definite for every network (a diagonal rescaling of a Gaussian kernel). Each eligible neighbour j (its outage
    peaked before the origin) observes its own field: y_j = eta_j + eps_j, eps_j ~ N(0, s^2 / w_j), w_j in (0, 1] its
    reliability (outage size and time since its peak). The field at the county is the exact Gaussian posterior
        mean_i = k_iN^T (K_NN + S)^{-1} y_N,   var_i = K_ii - k_iN^T (K_NN + S)^{-1} k_iN   (batched Cholesky),
    and its restoration logit is shifted by beta * mean_i (constant over the horizon). beta is signed and starts at zero,
    so the arm equals its RK host at step 0 (paired initialisation); the kernel is learnt through the forecasting loss."""

    LOG_ELL_MIN, LOG_ELL_MAX = 2.302585, 6.396930          # 10 km .. 600 km
    JITTER = 1e-6

    def __init__(self, d_z: int, hidden: int = 8, ell_km: float = 100.0):
        super().__init__()
        self.amp = nn.Sequential(nn.Linear(d_z, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():
            self.amp[2].weight.zero_(); self.amp[2].bias.fill_(0.5413249)   # softplus^-1(1): a = 1 at the start (stationary)
        self.log_ell = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(ell_km)))))
        self.log_s = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def project_(self) -> None:                               # beta is signed (no prior on the direction of the effect)
        self.log_ell.clamp_(self.LOG_ELL_MIN, self.LOG_ELL_MAX); self.log_s.clamp_(-3.0, 3.0)

    def amplitude(self, z: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.amp(z)).squeeze(-1) + 1e-3

    def posterior(self, fD, fy, fw, fm, zu, zn):
        """fD [B, M+1, M+1] distances in km (index 0 = the county itself); fy, fw, fm [B, M] standardised observation,
        reliability, mask; zu [B, d_z], zn [B, M, d_z] county context. Masked neighbours drop out exactly."""
        a = self.amplitude(torch.cat([zu[:, None], zn], 1)).double()                      # [B, M+1]
        R = torch.exp(-0.5 * (fD.double() / torch.exp(self.log_ell.double())) ** 2)
        K = a[:, :, None] * a[:, None, :] * R
        m = fm.double()
        noise = m * torch.exp(2.0 * self.log_s.double()) / fw.double().clamp(min=1e-3) + (1.0 - m) + self.JITTER
        KNN = K[:, 1:, 1:] * (m[:, :, None] * m[:, None, :]) + torch.diag_embed(noise)
        k = K[:, 0, 1:] * m
        L = torch.linalg.cholesky(KNN)
        mean = (k * torch.cholesky_solve((fy.double() * m)[..., None], L)[..., 0]).sum(-1)
        var = (a[:, 0] ** 2 - (k * torch.cholesky_solve(k[..., None], L)[..., 0]).sum(-1)).clamp(min=1e-9)
        return mean.float(), var.float()

    def forward(self, fD, fy, fw, fm, zu, zn):
        mean, var = self.posterior(fD, fy, fw, fm, zu, zn)
        return self.beta * mean, mean, var


class WeibullShape(nn.Module):
    """WS: k_i = exp(clip(a + w . z_i, -2.5, 2.5)), z_i the regional burden at the origin (log1p(100 b), three rings;
    the shape network of SHP's WEI_G). a and w start at zero, so k = 1 and the arm equals its host at the start
    (paired initialisation); either direction (k > 1 or k < 1) can open."""

    def __init__(self, d_z: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d_z))
        self.a = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor):
        return torch.exp((self.a + z @ self.w).clamp(-2.5, 2.5))


class GranularStock(nn.Module):
    """Granular out-stock (GRAN): phi = sigmoid(a + w . z) is the share of the out customers behind fine-grained failures,
    z the unit's outage-arrival and restoration-step features at the origin (15-min data before it, fixed transforms).
    The coarse part is restored at rho_c = exp(K_SCALE theta_c) >= 1 times the host's rate, the fine part at
    rho_f = exp(-K_SCALE theta_f) <= 1 times it (theta >= 0, projected). Both thetas are zero at the start, so the arm
    equals its host for any phi (paired initialisation); either direction can open first, so phi is not stuck when the
    host's restoration is on average too slow or too fast."""

    K_SCALE = 3.0

    def __init__(self, d_z: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d_z))
        self.a = nn.Parameter(torch.zeros(()))
        self.theta_c = nn.Parameter(torch.zeros(()))
        self.theta_f = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def project_(self) -> None:
        self.theta_c.clamp_(min=0.0); self.theta_f.clamp_(min=0.0)

    def rates(self):
        return torch.exp(self.K_SCALE * self.theta_c), torch.exp(-self.K_SCALE * self.theta_f)

    def forward(self, z: torch.Tensor):
        rho_c, rho_f = self.rates()
        return torch.sigmoid(self.a + z @ self.w), rho_c, rho_f


# ------------------------------------------------------------------------ networks
def mlp(d_in: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                         nn.ReLU(), nn.Linear(hidden, 1))


class DoseKernel(nn.Module):
    """Dose-fragility kernel (geo_weather_20260924/notes/DOSE_FRAGILITY_KERNEL_DESIGN_20261002_ZH.md).

    Reads the damage network's first hidden sequence h [B, T, d]:
        e_t = softplus(W_e h_t + b_e)                          K non-negative exposures
        D_t = rho D_{t-1} + (1 - rho) e_t,  D_{-1} = 0         ordered accumulation, rho_k = exp(-1 / tau_k)
        z_t = (D_t - c) / s                                     c, s: buffers from the fitting units only
        a_t  = softplus(z_t - theta  - Gamma  v)                damage-side fragility activation
        a'_t = softplus(z_t - theta' - Gamma' v)                recovery-side activation
        lam_U = beta . a_t,  lam_R = eta . a'_t,  beta, eta >= 0 (projected), both zero at the start
    The host applies u <- cap - (cap - u) exp(-lam_U) and r <- r exp(-lam_R): the dose can only raise the damage rate and
    slow the restoration, and with beta = eta = 0 the model equals its host. v [B, m] is the county vulnerability
    vector (standardised); with m = 0 the thresholds are shared by all counties.
    """

    TAU_MIN, TAU_MAX = 3.0, 168.0

    def __init__(self, d_hidden: int, d_vuln: int = 0, k: int = 3, tau_init=(12.0, 48.0, 120.0), damage_side: bool = True):
        super().__init__()
        self.k, self.d_vuln, self.damage_side = k, d_vuln, damage_side
        self.exposure = nn.Linear(d_hidden, k)
        t = torch.tensor(tau_init[:k])
        p = (t - self.TAU_MIN) / (self.TAU_MAX - self.TAU_MIN)
        self.omega = nn.Parameter(torch.log(p / (1 - p)))
        self.theta_u = nn.Parameter(torch.full((k,), 2.0))
        self.theta_r = nn.Parameter(torch.full((k,), 2.0))
        self.beta = nn.Parameter(torch.zeros(k))
        self.eta = nn.Parameter(torch.zeros(k))
        if d_vuln:
            self.gamma_u = nn.Parameter(torch.zeros(k, d_vuln))
            self.gamma_r = nn.Parameter(torch.zeros(k, d_vuln))
        self.register_buffer("center", torch.zeros(k))
        self.register_buffer("scale", torch.ones(k))
        self.register_buffer("calibrated", torch.tensor(0, dtype=torch.long))

    def tau(self) -> torch.Tensor:
        return self.TAU_MIN + (self.TAU_MAX - self.TAU_MIN) * torch.sigmoid(self.omega)

    def dose(self, h: torch.Tensor) -> torch.Tensor:
        e = F.softplus(self.exposure(h))                         # [B, T, K]
        rho = torch.exp(-1.0 / self.tau())
        d = torch.zeros_like(e[:, 0])
        out = []
        for t in range(e.shape[1]):
            d = rho * d + (1.0 - rho) * e[:, t]
            out.append(d)
        return torch.stack(out, 1)

    @torch.no_grad()
    def calibrate_(self, h: torch.Tensor) -> None:
        """Centre and scale of the dose over the fitting units' forecast hours (median, 99th - 50th percentile)."""
        d = self.dose(h)[:, ORIGIN:].reshape(-1, self.k)
        if d.shape[0] > 400_000:
            d = d[torch.linspace(0, d.shape[0] - 1, 400_000).long()]
        q = torch.quantile(d, torch.tensor([0.5, 0.99], dtype=d.dtype), dim=0)
        self.center.copy_(q[0]); self.scale.copy_((q[1] - q[0]).clamp_min(1e-6)); self.calibrated.fill_(1)

    @torch.no_grad()
    def project_(self) -> None:
        self.beta.clamp_(min=0.0); self.eta.clamp_(min=0.0)
        if not self.damage_side:
            self.beta.zero_()

    def forward(self, h: torch.Tensor, v: torch.Tensor | None):
        z = (self.dose(h)[:, ORIGIN:] - self.center) / self.scale        # [B, 144, K]
        su, sr = self.theta_u, self.theta_r
        if self.d_vuln:
            su = su + F.linear(v, self.gamma_u)[:, None, :]
            sr = sr + F.linear(v, self.gamma_r)[:, None, :]
        lam_u = (F.softplus(z - su) * self.beta).sum(-1)
        lam_r = (F.softplus(z - sr) * self.eta).sum(-1)
        return lam_u, lam_r, z


class RestorationKernel(nn.Module):
    """Restoration kernel (geo_weather_20260924/notes/RESTORATION_KERNEL_DESIGN_20261002_ZH.md).

    The restoration flow r_t p_{t-1} of the host becomes
        r_t p_{t-1} / ((1 + kappa_L r_t p_{t-1}) (1 + sum_k kappa_k b_k)).
    Own state: the flow saturates at 1 / kappa_L customers (fraction) per hour, so a large stock is restored at a limited
    capacity and a small one at the host's rate. Space: b_k is the outage fraction of the other counties in distance
    ring k, observed in the hour before the origin and held over the rollout; kappa_k >= 0 is a radial kernel with one
    free weight per ring. kappa_L = L_SCALE theta_L, kappa_k = B_SCALE theta_k, theta >= 0 (projected), all zero at
    the start: the arm equals its host at step 0. `open` is switched on by the trainer after the warm-up; before that
    the host's own stock recursion is used.
    """

    L_SCALE, B_SCALE = 40.0, 100.0
    U_SCALE, U_DECAY_H = 0.2, 48.0      # side = "damage": the published alternative form, an added damage hazard

    def __init__(self, n_rings: int, local: bool = True, spatial: bool = True, side: str = "restoration"):
        super().__init__()
        assert side in ("restoration", "damage", "both", "queue", "open", "open both")       # queue: the load is the accumulated damage (QL); open: the outage still open, hour by hour (QO); open both: control of QO, the load also adds to the damage
        self.n_rings, self.local, self.spatial, self.side = n_rings, local, spatial, side
        self.theta_l = nn.Parameter(torch.zeros(()))
        self.theta_b = nn.Parameter(torch.zeros(n_rings))
        if side in ("both", "open both"):     # S1 (notes/S1_CHANNEL_RECOVERY_SCOPE_20261215_ZH.md): both channels open, separate damage-side weights
            self.theta_u = nn.Parameter(torch.zeros(n_rings))
        self.open = False
        self.mod = None
        self.off_r = self.off_u = False      # counterfactuals: switch one channel's burden off at inference

    def attach_context(self, d_z: int, hidden: int = 8) -> nn.Module:
        """NSCK (notes/NONSTATIONARY_KERNEL_SCOPE_20261212_ZH.md): non-stationary congestion kernel. The ring weights become
        functions of the receiving county's public context z (R2C: the ring profile changes with county density),
            kappa_k(z) = B_SCALE theta_k exp(m_k(z)),   m = MLP(z) (d_z -> hidden -> n_rings), output layer zero at the start,
        so kappa_k(z) = kappa_k (the stationary RK kernel) at step 0 and whenever m = 0; kappa_k(z) >= 0 always."""
        assert self.mod is None and self.spatial and self.side == "restoration"
        self.mod = nn.Sequential(nn.Linear(d_z, hidden), nn.Tanh(), nn.Linear(hidden, self.n_rings))
        with torch.no_grad():
            self.mod[2].weight.zero_(); self.mod[2].bias.zero_()
        return self.mod

    @torch.no_grad()
    def project_(self) -> None:
        self.theta_l.clamp_(min=0.0); self.theta_b.clamp_(min=0.0)
        if self.side in ("both", "open both"):
            self.theta_u.clamp_(min=0.0)
        if not self.local:
            self.theta_l.zero_()
        if not self.spatial:
            self.theta_b.zero_()
            if self.side == "both":
                self.theta_u.zero_()

    def ring_weights(self, kz: torch.Tensor | None):
        """[B, n_rings] (NSCK, context-modulated) or [n_rings] (stationary) ring weights kappa_k / B_SCALE."""
        if self.mod is None or kz is None:
            return self.theta_b
        return self.theta_b * torch.exp(self.mod(kz).clamp(-3.0, 3.0))

    def forward(self, burden: torch.Tensor | None, kz: torch.Tensor | None = None):
        kl = self.L_SCALE * self.theta_l
        on = self.spatial and burden is not None and self.side in ("restoration", "both") and not self.off_r
        if not on:
            return kl, torch.zeros(())
        w = self.ring_weights(kz)
        kb = self.B_SCALE * ((burden * w).sum(-1) if w.dim() == 2 else burden @ w)
        return kl, kb

    def damage_hazard(self, burden: torch.Tensor, hours: int) -> torch.Tensor:
        """side = "damage": lam[B, hours] = U_SCALE (burden . theta_b) exp(-t / U_DECAY_H), added to the damage hazard.
        side = "both": the same form with its own weights theta_u."""
        t = torch.arange(hours, dtype=burden.dtype)
        th = self.theta_u if self.side == "both" else self.theta_b
        if self.off_u:
            th = torch.zeros_like(th)
        return self.U_SCALE * (burden @ th)[:, None] * torch.exp(-t / self.U_DECAY_H)[None, :]


class AsymODE(nn.Module):
    def __init__(self, d_u: int, d_r: int, d_occ: int, hidden_u: int = 32, hidden_r: int = 16,
                 u_bias_init: float = -2.0, occ_bias: float = 0.0, bkg_bias: float = -5.0,
                 smoother_bias: float = -3.0):
        super().__init__()
        # creation order: recovery, damage, smoother gate, occurrence gate, background
        self.recovery = mlp(d_r, hidden_r)
        self.damage = mlp(d_u, hidden_u)
        self.smoother = nn.Linear(d_u, 1)
        self.occurrence = nn.Linear(d_occ, 1)
        self.background = nn.Linear(d_u, 1)
        self.level, self.level_source, self.ctx_in = None, None, None
        self.mech, self.mech_in = None, None
        self.haz_beta, self.haz_a, self.haz_b = None, None, None
        self.haz_signed = False           # True: signed coefficients, a logit shift of the damage rate
        self.dose = None
        self.rest = None
        self.gran = None
        self.wshape = None
        self.rfrail = None
        self.rfrail_progressive = True
        self.field = None
        self.cohort = None
        self.seed_raw = None              # not None: SIR-type damage (control)
        with torch.no_grad():
            self.damage[-1].bias.fill_(u_bias_init)
            self.smoother.weight.zero_()
            self.smoother.bias.fill_(smoother_bias)
            self.occurrence.bias.fill_(occ_bias)
            self.background.bias.fill_(bkg_bias)

    def expand_damage_inputs(self, k: int):
        """Append k damage inputs with zero weights in every layer that reads x^U (first damage layer, smoother,
        background), so a model built with the base's input width keeps its initialisation and equals the base at
        step 0 (paired initialisation)."""
        for name in ("smoother", "background"):
            old = getattr(self, name)
            new = nn.Linear(old.in_features + k, old.out_features)
            with torch.no_grad():
                new.weight.zero_(); new.weight[:, :old.in_features] = old.weight; new.bias.copy_(old.bias)
            setattr(self, name, new)
        old = self.damage[0]
        new = nn.Linear(old.in_features + k, old.out_features)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, :old.in_features] = old.weight; new.bias.copy_(old.bias)
        self.damage[0] = new

    # ------------------------------------------------- county-level slot (Amendment 5)
    def attach_sir(self, start: float = 0.01):
        """Control (notes/THREE_ASYMMETRIES_SCOPE_20261223_ZH.md): SIR-type damage with a learned seed."""
        self.seed_raw = nn.Parameter(torch.log(torch.expm1(torch.tensor(start))))

    def attach_level(self, d_ctx: int, source: str = "ctx"):
        """One linear term on the damage logit, constant over the window and zero at the start.

        `source` names the batch entry it reads ('ctx' = the county context variables, 'geo' = the
        geographic descriptors). Zero weight and bias make the arm identical to W at step 0.
        """
        if getattr(self, "level", None) is not None:
            raise RuntimeError("level term already attached")
        self.level_source = source
        self.level = nn.Linear(d_ctx, 1)
        with torch.no_grad():
            self.level.weight.zero_()
            self.level.bias.zero_()
        return self.level

    # ------------------------------------------------------------------ kernel slot
    @property
    def kernel(self) -> GCRKLayer | None:
        layer = self.damage[2]
        return layer if isinstance(layer, GCRKLayer) else None

    def attach_gcrk(self, center: torch.Tensor, private_seed: int = 1729) -> GCRKLayer:
        if self.kernel is not None:
            raise RuntimeError("kernel already attached")
        self.damage[2] = GCRKLayer(self.damage[2], center, private_seed)
        return self.damage[2]

    def parameter_groups(self):
        """(host incl. kernel, recovery) -- the two Adam learning-rate groups."""
        rec = [p for n, p in self.named_parameters() if n.startswith("recovery.")]
        host = [p for n, p in self.named_parameters() if not n.startswith("recovery.")]
        return host, rec

    def attach_context_input(self, d_ctx: int):
        """County context into the first damage layer (PREREG Amendment 7): h = ReLU(W x + A c + b),
        A zero at the start, so the arm is W at step 0."""
        if getattr(self, "ctx_in", None) is not None:
            raise RuntimeError("context input already attached")
        self.ctx_in = nn.Linear(d_ctx, self.damage[0].out_features, bias=False)
        with torch.no_grad():
            self.ctx_in.weight.zero_()
        return self.ctx_in

    def attach_mechanisms(self, module: nn.Module, d_m: int):
        """Local geo-weather mechanism intensities into the first damage layer (geo_weather_20260924 DESIGN):
        h = ReLU(W x + A c + M z + b), z the standardised county intensities of `module`, M zero at the
        start, so the arm equals its base at step 0. `set_mechanism_scale` fixes the standardisation."""
        if getattr(self, "mech", None) is not None:
            raise RuntimeError("mechanisms already attached")
        self.mech = module
        self.mech_in = nn.Linear(d_m, self.damage[0].out_features, bias=False)
        with torch.no_grad():
            self.mech_in.weight.zero_()
        self.register_buffer("mech_mu", torch.zeros(d_m))
        self.register_buffer("mech_sd", torch.ones(d_m))
        return self.mech

    @torch.no_grad()
    def set_mechanism_scale(self, b: dict):
        lam = self.mech(b["nw"], b["na"], b["nr"])[:, ORIGIN:]
        self.mech_mu.copy_(lam.mean((0, 1)))
        self.mech_sd.copy_(lam.std((0, 1)) + 1e-6)

    def mechanism_inputs(self, b: dict) -> torch.Tensor:
        z = (self.mech(b["nw"], b["na"], b["nr"]) - self.mech_mu) / self.mech_sd
        z = torch.cat([torch.zeros_like(z[:, :ORIGIN]), z[:, ORIGIN:]], 1)    # only the rollout hours are read
        return z.clamp(-10.0, 10.0)

    def attach_dose(self, d_vuln: int = 0, damage_side: bool = True) -> DoseKernel:
        """Dose-fragility kernel on the first hidden sequence; beta = eta = 0, so the arm equals its base at step 0."""
        if getattr(self, "dose", None) is not None:
            raise RuntimeError("dose kernel already attached")
        self.dose = DoseKernel(self.damage[0].out_features, d_vuln, damage_side=damage_side)
        return self.dose

    def attach_restoration(self, n_rings: int, local: bool = True, spatial: bool = True, side: str = "restoration") -> RestorationKernel:
        """Capacity-limited, regionally coupled restoration; all weights zero, so the arm equals its base at step 0."""
        if getattr(self, "rest", None) is not None:
            raise RuntimeError("restoration kernel already attached")
        self.rest = RestorationKernel(n_rings, local, spatial, side)
        return self.rest

    def attach_weibull(self, d_z: int) -> "WeibullShape":
        """WS: region-shaped restoration hazard on top of the restoration kernel (k = 1 at the start)."""
        if self.wshape is not None:
            raise RuntimeError("Weibull shape already attached")
        assert self.rest is not None and self.gran is None, "attach_restoration first; WS and GS are alternatives"
        self.wshape = WeibullShape(d_z)
        return self.wshape

    def attach_frailty(self, d_z: int, progressive: bool = True) -> "ResidualFrailty":
        """RF: gamma-frailty slowing of the residual stock on top of the restoration kernel (theta = 0 at the start).
        progressive = False is DR: the residual's factor stays at its origin value (y0 / m0)^theta."""
        if self.rfrail is not None:
            raise RuntimeError("residual frailty already attached")
        assert self.rest is not None and self.gran is None and self.wshape is None, "attach_restoration first; RF, WS and GS are alternatives"
        self.rfrail = ResidualFrailty(d_z)
        self.rfrail_progressive = bool(progressive)
        return self.rfrail

    def attach_cohort(self, d_z: int) -> "CohortKernel":
        """CK: age-structured restoration with a deep Coxian survival kernel on top of the restoration kernel (mu = 1 at the
        start, so the arm equals its host); d_z = 0 gives the stationary kernel."""
        if self.cohort is not None:
            raise RuntimeError("cohort kernel already attached")
        assert self.rest is not None and self.gran is None and self.wshape is None and self.rfrail is None and self.field is None, \
            "attach_restoration first; CK is not combined with GS / WS / RF / DR / RRF"
        self.cohort = CohortKernel(d_z)
        return self.cohort

    def attach_field(self, d_z: int) -> "RestorationField":
        """RRF: latent restoration field on the restoration logit, on top of the restoration kernel (beta = 0 at the start)."""
        if self.field is not None:
            raise RuntimeError("restoration field already attached")
        assert self.rest is not None and self.gran is None and self.wshape is None and self.rfrail is None, \
            "attach_restoration first; RRF is not combined with GS / WS / RF / DR"
        self.field = RestorationField(d_z)
        return self.field

    def attach_granular(self, d_z: int) -> GranularStock:
        """Granular out-stock on top of the restoration kernel (GRAN); rho = 1 at the start, so the arm equals its base."""
        if self.gran is not None:
            raise RuntimeError("granular stock already attached")
        assert self.rest is not None, "attach_restoration first: the granular stock opens with the restoration kernel"
        self.gran = GranularStock(d_z)
        return self.gran

    def expand_recovery_inputs(self, k: int):
        """Append k recovery inputs with zero weights in the first recovery layer (paired initialisation)."""
        old = self.recovery[0]
        new = nn.Linear(old.in_features + k, old.out_features)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, :old.in_features] = old.weight; new.bias.copy_(old.bias)
        self.recovery[0] = new

    def attach_hazard(self, d_phi: int):
        """Exposure-integrated hazard features as a competing hazard (geo_weather_20260924 DESIGN v1):
        u = cap (1 - (1 - u_host / cap) exp(-beta . phi_t)), beta >= 0 (projected after every step), zero at the
        start, so the arm equals its base at step 0 and d u / d beta = (cap - u_host) phi_t there."""
        if getattr(self, "haz_beta", None) is not None:
            raise RuntimeError("hazard already attached")
        self.haz_beta = nn.Parameter(torch.zeros(d_phi))
        return self.haz_beta

    def attach_hazard_slots(self, trig_idx, load_idx, slots: int):
        """Load x trigger slots on top of the linear hazard (DESIGN v1 section 4): slot r adds
        (a_r . phi_trig)(b_r . [1, phi_load]) with a_r, b_r >= 0; a = 0 and b = (1, 0, ..., 0) at the start, so the
        arm equals its base at step 0 and d/d a_r = phi_trig there (no saddle)."""
        assert self.haz_beta is not None, "attach_hazard first"
        self.register_buffer("haz_trig", torch.as_tensor(trig_idx, dtype=torch.long))
        self.register_buffer("haz_load", torch.as_tensor(load_idx, dtype=torch.long))
        self.haz_a = nn.Parameter(torch.zeros(slots, len(trig_idx)))
        b = torch.zeros(slots, 1 + len(load_idx)); b[:, 0] = 1.0
        self.haz_b = nn.Parameter(b)
        return self.haz_a, self.haz_b

    def hazard_params(self):
        return [p for p in (self.haz_beta, self.haz_a, self.haz_b) if p is not None]

    def hazard(self, phi: torch.Tensor) -> torch.Tensor:
        lam = phi @ self.haz_beta
        if self.haz_a is not None:
            trig = phi[..., self.haz_trig] @ self.haz_a.T                                  # [B, T, R]
            load = torch.cat([torch.ones_like(phi[..., :1]), phi[..., self.haz_load]], -1) @ self.haz_b.T
            lam = lam + (trig * load).sum(-1)
        return lam

    def hidden(self, xu: torch.Tensor, ctx: torch.Tensor | None = None, mech: torch.Tensor | None = None) -> torch.Tensor:
        a1 = self.damage[0](xu)
        if self.ctx_in is not None:
            a1 = a1 + self.ctx_in(ctx)[:, None, :]
        if self.mech_in is not None:
            a1 = a1 + self.mech_in(mech)
        return torch.relu(a1)

    # --------------------------------------------------------------------- forward
    def forward(self, b: dict, exit_open: bool = True, diagnostics: bool = False) -> dict:
        """b: xu [B,216,d_u], xr [B,216,d_r], xo [B,216,d_occ], geo [B,G], y0 [B]."""
        xu = b["xu"]
        mz = self.mechanism_inputs(b) if self.mech is not None else None
        layer = self.damage[2]
        short = not isinstance(layer, GCRKLayer) and mz is None and self.dose is None and not diagnostics     # the hours before the origin feed only the kernels
        h = self.hidden(xu[:, ORIGIN:] if short else xu, b.get("ctx"), mz)
        kd = {}
        if isinstance(layer, GCRKLayer):
            ans = layer(h, b["geo"], diagnostics=diagnostics, exit_open=exit_open, space=b.get("space"))
            a2, kd = ans if diagnostics else (ans, {})
        else:
            a2 = layer(h)
        raw = self.damage[4](torch.relu(a2)).squeeze(-1)[:, 0 if short else ORIGIN:]
        if self.level is not None:
            raw = raw + self.level(b[self.level_source])
        forget = torch.sigmoid(self.smoother(xu[:, ORIGIN:])).squeeze(-1)
        logit = rate_inertia(raw.contiguous(), forget.contiguous())
        rl = self.recovery(b["xr"][:, ORIGIN:]).squeeze(-1)
        field_mean = None
        if self.field is not None and self.rest is not None and self.rest.open:
            off, field_mean, _ = self.field(b["fD"], b["fy"], b["fw"], b["fm"], b["fzu"], b["fzn"])
            rl = rl + off[:, None]
        r = R_CAP * torch.sigmoid(rl)
        gate = torch.sigmoid(self.occurrence(b["xo"][:, ORIGIN:])).squeeze(-1)
        bkg = BKG_CAP * torch.sigmoid(self.background(xu[:, ORIGIN:])).squeeze(-1)
        cond = U_CAP * torch.sigmoid(logit)
        u = torch.clamp(gate * cond + bkg, 0.0, U_CAP + BKG_CAP)
        if self.haz_beta is not None:
            cap = U_CAP + BKG_CAP
            lam = self.hazard(b["phi"])                                          # [B, 144]
            if self.haz_signed:           # no clip on the coefficients: raise or lower the damage rate in logit space
                q = (u / cap).clamp(1e-6, 1 - 1e-6)
                u = cap * torch.sigmoid(torch.logit(q) + lam)
            else:
                u = u - (cap - u) * torch.expm1(-lam)                          # = cap - (cap - u) exp(-lam), lam >= 0
        dose_z = None
        if self.dose is not None:
            lam_u, lam_r, dose_z = self.dose(h, b.get("vuln"))
            cap = U_CAP + BKG_CAP
            u = u - (cap - u) * torch.expm1(-lam_u)
            r = r * torch.exp(-lam_r)
        if self.rest is not None and self.rest.open:
            kl, kb = self.rest(b.get("burden"), b.get("kz")) if self.rest.side not in ("queue", "open", "open both") else (None, None)
            if self.rest.side in ("damage", "both") and self.rest.spatial:
                cap = U_CAP + BKG_CAP
                u = u - (cap - u) * torch.expm1(-self.rest.damage_hazard(b["burden"], u.shape[1]))
            if self.rest.side == "queue":
                q = b["queue"]; kv = self.rest.B_SCALE * self.rest.theta_b
                p = stock_path_queue(u, r, b["y0"], q["m0"], self.rest.B_SCALE * self.rest.theta_l, q["base"] @ kv,
                                     kv[q["ring"]] * q["w"], q["dst"], q["src"])
            elif self.rest.side == "open both" or (self.rest.side == "open" and self.seed_raw is not None):
                q = b["queue"]; sc = self.rest.B_SCALE
                p = stock_path_open_off(u, r, b["y0"], sc * self.rest.theta_l, sc * self.rest.theta_b, q["base"], q["w"], q["ring"], q["dst"], q["src"],
                                        eps=None if self.seed_raw is None else F.softplus(self.seed_raw),
                                        ku=self.rest.U_SCALE * self.rest.theta_u if self.rest.side == "open both" else None, cap=U_CAP + BKG_CAP)
            elif self.rest.side == "open":
                q = b["queue"]; sc = self.rest.B_SCALE
                p = stock_path_open(u, r, b["y0"], sc * self.rest.theta_l, sc * self.rest.theta_b, q["base"], q["w"], q["ring"], q["dst"], q["src"])
            elif self.gran is not None:
                phi, rho_c, rho_f = self.gran(b["onset"])
                p = stock_path_granular(u, r, b["y0"], kl, kb, phi, rho_c, rho_f)
            elif self.wshape is not None:
                kshape = self.wshape(b["wz"])
                p = stock_path_weibull(u, r, b["y0"], kl, kb, kshape, b["m0"])
            elif self.rfrail is not None:
                theta = self.rfrail(b["fz"])
                p = stock_path_frailty(u, r, b["y0"], kl, kb, theta, b["m0"], progressive=self.rfrail_progressive, ratio=b.get("fr"))
            elif self.cohort is not None:
                mu, nu = self.cohort(b.get("cz"))
                p = stock_path_coxian(u, r, b["y0"], kl, kb, mu, nu, b["pre_inc"])
            elif self.seed_raw is not None:
                p = stock_path_sir(u, r, b["y0"], kl, kb, F.softplus(self.seed_raw))
            else:
                p = stock_path_capacity(u, r, b["y0"], kl, kb)
        elif self.seed_raw is not None:
            p = stock_path_sir(u, r, b["y0"], u.new_zeros(()), torch.zeros_like(b["y0"]), F.softplus(self.seed_raw))
        else:
            p = stock_path(u.contiguous(), r.contiguous(), b["y0"].contiguous())
        out = dict(P=p, u=u, r=r, gate=gate, background=bkg, conditional=cond,
                   raw_logit=raw, logit=logit, forget=forget)
        if dose_z is not None:
            out["dose_z"] = dose_z
        if self.gran is not None and self.rest is not None and self.rest.open:
            out["phi"] = phi
        if self.wshape is not None and self.rest is not None and self.rest.open:
            out["kshape"] = kshape
        if self.rfrail is not None and self.rest is not None and self.rest.open:
            out["theta_frail"] = theta
        if field_mean is not None:
            out["field_mean"] = field_mean
        if self.haz_beta is not None:
            out["hazard"] = lam
        if self.level is not None:
            out["level"] = self.level(b[self.level_source]).squeeze(-1)
        if mz is not None:
            out["mech_z"] = mz
        if diagnostics:
            out.update(h1=h, a2=a2, **{"kernel_" + k: v for k, v in kd.items()})
        return out


def masked_se(P: torch.Tensor, y: torch.Tensor, m: torch.Tensor):
    """Per-unit (sum of squared error, number of observed cells)."""
    se = (P - y).square() * m
    return se.sum(1), m.sum(1)


def trajectory_loss(P: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Masked MSE of the outage fraction over the rollout hours 72..215."""
    s, n = masked_se(P, y, m)
    return s.sum() / n.sum().clamp_min(1.0)


def trajectory_l1(P: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Masked mean absolute error of the outage fraction over the rollout hours 72..215 (MED: the conditional median
    trajectory, notes/MEDIAN_TRAJECTORY_SCOPE_20261211_ZH.md)."""
    return ((P - y).abs() * m).sum() / m.sum().clamp_min(1.0)
