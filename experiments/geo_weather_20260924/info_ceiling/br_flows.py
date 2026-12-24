"""Forecasting two recorded flows, new faults and repairs, for the crew pools of the Brazilian dispatch records
(info_ceiling/br_load.py, br_panel.py, br_weather.py).

    python br_flows.py <year tag> fit <variant> [seed]     writes data/interim/aneel/<tag>/flows_<variant>_<seed>.npz
    python br_flows.py <year tag> boost                    gradient boosting, one model per flow and horizon
    python br_flows.py <year tag> read [out.json]

Hourly, in units of the pool's usual hourly number of new faults: open faults B' = B + new - closed. AsymODE: new = u, closed =
r B / (1 + k B), so that repairs, not faults, meet a ceiling. Both networks read the weather, the clock,
the weekday and the recent new faults. The load, that is the open faults and the recent repairs, enters the repairs only.
Variants with one asymmetry switched off:
  population  new faults need open faults: u (B + seed) instead of u
  inputs      the load enters the damage network as well
  rates       no ceiling, k = 0; the load at the start stays a plain input of the recovery network
  all         all three
Outside models with the same information: free (two flows, each a free network of everything and the open faults of the hour), gru (a
recurrent encoder of the last 72 hours and a decoder of both flows), boost (gradient boosting, one model per flow and horizon), usual
(the mean of the last 14 days for new faults, the same number of repairs).
Forecasts start at 06:00 and 18:00 and run 48 hours with the recorded weather. Days before 243 train, days after 245 test."""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]; DATA = ROOT / "data/interim/aneel"; HOURS = 48; START = 14; SPLIT = 243; LEAST = 20
VARIANTS = ("full", "population", "inputs", "rates", "all")


def roll(x, w, f=np.sum):
    """over the last w hours including this one"""
    c = np.concatenate([np.zeros(x.shape[:-1] + (w - 1,), x.dtype), x], -1); return f(np.lib.stride_tricks.sliding_window_view(c, w, -1), -1)


def load(tag):
    I = json.load(open(DATA / tag / "pools.json")); H = np.load(DATA / tag / "hour.npz"); nm = [str(x) for x in H["names"]]; X = H["x"]; N, C = X[:, nm.index("new")].astype(np.float32), X[:, nm.index("closed")].astype(np.float32); W = np.load(DATA / tag / "weather.npz")["x"].astype(np.float32); T = N.shape[1]
    last = np.array([i["last"] for i in I]); big = (N.sum(1) / (T / 24) >= LEAST) & ~np.isnan(W).any((1, 2)); end = int(np.bincount(last[big]).argmax()) + 1; T = min(T, end * 24)          # the year ends where the records of most pools end (2025: 30 November)
    ok = np.flatnonzero(big & (last >= end - 2)); N, C, W = N[ok, :T], C[ok, :T], W[ok, :, :T]; tr = slice(START * 24, SPLIT * 24); s = N[:, tr].mean(1, keepdims=True); N, C = N / s, C / s; B = np.maximum(np.cumsum(N - C, 1), 0).astype(np.float32)
    t2, rh, pr, ws, gu, ps = (W[:, j] for j in range(6)); an = lambda x: (x - x[:, tr].mean(1, keepdims=True)) / x[:, tr].std(); q = np.sqrt
    w = np.stack([gu / 20, roll(gu, 3, np.max) / 20, ws / 10, q(pr), q(roll(pr, 3)), q(roll(pr, 24)), q(roll(pr, 72)), an(t2), an(rh), an(ps)], -1).astype(np.float32); w -= w[:, tr].mean((0, 1)); w /= w[:, tr].std((0, 1))
    h = np.arange(T) % 24; hr = np.stack([g(2 * np.pi * j * h / 24) for j in (1, 2, 3) for g in (np.sin, np.cos)], 1).astype(np.float32); D = np.load(DATA / tag / "day.npz")["x"]; wd = np.repeat(D[D[:, 0] == 0][:, 2].astype(int), 24); wd = np.concatenate([np.full(6, wd[0]), wd])[:T]; cal = np.stack([wd == 5, wd == 6, wd == 7], 1).astype(np.float32)
    f = lambda *x: np.log1p(np.stack(x, -1)).astype(np.float32); past = f(*(roll(N, k) / k for k in (3, 12, 48, 336))); L = f(B, roll(B, 24) / 24, roll(C, 6) / 6, roll(C, 24) / 24, roll(C, 168) / 168); return dict(ok=ok, N=N, C=C, B=B, s=s[:, 0], w=w, hr=hr, cal=cal, L=L, past=past, T=T, utility=np.unique([I[i]["utility"] for i in ok], return_inverse=True)[1])


def grid(D):
    """test origins: end of hour 5 and of hour 17 of every test day"""
    return np.stack(np.meshgrid(np.arange(len(D["ok"])), np.arange(SPLIT + 2, D["T"] // 24 - 3), [5, 17], indexing="ij"), -1).reshape(-1, 3)


def model(kind, P, dw, dh, dc, dl, dp):
    import torch, torch.nn as nn, torch.nn.functional as F
    both, one, flat = kind in ("inputs", "all"), kind in ("population", "all"), kind in ("rates", "all"); du, dr = dh + dw + dc + dp + dl * both, dh + dw + dc + dp + dl

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.u, self.r = (nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)) for d in (du, dr)); [nn.init.zeros_(q) for m in (self.u, self.r) for q in m[-1].parameters()]
            self.a, self.b, self.k, self.e = nn.Parameter(torch.full((P,), -1.5 if one else 0.0)), nn.Parameter(torch.full((P,), -1.5)), nn.Parameter(torch.full((P,), -3.0)), nn.Parameter(torch.tensor(0.0))

        def forward(self, p, w, hr, cal, L, past, b, m=1.0, slow=1.0, given=None):
            """m: crews over the crews of the training data, under the ceiling; slow: every repair at this multiple of its speed; given: recorded new faults"""
            hist, own = (v[:, None].expand(-1, w.shape[1], -1) for v in (L, past)); x, y = [hr, w, cal, own] + [hist] * both, [hr, w, cal, own, hist]
            u, r = torch.exp((self.a[p, None] + self.u(torch.cat(x, -1))[..., 0]).clamp(-9, 4)), 1 - torch.exp(-slow * torch.exp((self.b[p, None] + self.r(torch.cat(y, -1))[..., 0]).clamp(-9, 2))); k = 0.0 if flat else F.softplus(self.k[p]) / m; e = F.softplus(self.e); U, R = [], []
            for t in range(w.shape[1]):
                new = given[:, t] if given is not None else u[:, t] * (b + e) if one else u[:, t]; out = r[:, t] * b / (1 + k * b); b = (b + new - out).clamp(max=1e4); U.append(new); R.append(out)
            return torch.stack(U, 1), torch.stack(R, 1)

    class Free(Net):
        """two flows without any of the assumptions: both networks read everything, the open faults of the hour included"""
        def __init__(self):
            super().__init__(); d = dw + dh + dc + dl + dp + 1; self.u, self.r = (nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)) for _ in range(2)); [nn.init.zeros_(q) for m in (self.u, self.r) for q in m[-1].parameters()]

        def forward(self, p, w, hr, cal, L, past, b):
            hist = torch.cat([L, past], -1)[:, None].expand(-1, w.shape[1], -1); x = torch.cat([hr, w, cal, hist], -1); U, R = [], []
            for t in range(w.shape[1]):
                z = torch.cat([x[:, t], torch.log1p(b)[:, None]], -1); new = torch.exp((self.a[p] + self.u(z)[..., 0]).clamp(-9, 4)); out = b * (1 - torch.exp(-torch.exp((self.b[p] + self.r(z)[..., 0]).clamp(-9, 2)))); b = (b + new - out).clamp(max=1e4); U.append(new); R.append(out)
            return torch.stack(U, 1), torch.stack(R, 1)

    class Recurrent(Net):
        """sequence to sequence, no law of motion"""
        def __init__(self, h=48):
            super().__init__(); self.pool = nn.Embedding(P, 8); self.enc = nn.GRU(dw + dh + 3, h, batch_first=True); self.dec = nn.GRU(dw + dh + dc + dl + dp + 8, h, batch_first=True); self.out = nn.Linear(h, 2)

        def forward(self, p, w, hr, cal, L, past, b, history):
            _, s = self.enc(history); stay = torch.cat([L, past, self.pool(p)], -1)[:, None].expand(-1, w.shape[1], -1); y = F.softplus(self.out(self.dec(torch.cat([w, hr, cal, stay], -1), s)[0])); return y[..., 0], y[..., 1]
    return dict(free=Free, gru=Recurrent).get(kind, Net)()


def fit(tag, kind, seed=0, steps=1600, batch=384, weekdays=False):
    """weekdays: train on windows of working days only and return the network"""
    import torch
    torch.set_num_threads(2); torch.manual_seed(seed); rng = np.random.default_rng(seed); D = load(tag); P = len(D["ok"]); w, hr, cal, L, past, B, N, C = (torch.from_numpy(D[k]) for k in ("w", "hr", "cal", "L", "past", "B", "N", "C")); net = model(kind, P, *(v.shape[-1] for v in (w, hr, cal, L, past)))
    wd = np.flatnonzero(~np.lib.stride_tricks.sliding_window_view(D["cal"].any(1), HOURS + 1).any(1)); wd = wd[(wd >= START * 24) & (wd < SPLIT * 24 - HOURS - 1)] if weekdays else np.arange(START * 24, SPLIT * 24 - HOURS - 1)
    pool = [net.a, net.b, net.k, net.e]; ids = {id(q) for q in pool}; opt = torch.optim.Adam([dict(params=[q for q in net.parameters() if id(q) not in ids]), dict(params=pool)]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [6e-3, 4e-2], total_steps=steps, pct_start=.2); tt = torch.arange(1, HOURS + 1); t0 = time.time()

    ago = torch.arange(-71, 1); seen = torch.log1p(torch.stack([N, C, B], -1)) if kind == "gru" else None

    def run(p, o):
        q = o[:, None] + tt; k = o[:, None] + ago; e = [torch.cat([seen[p[:, None], k], w[p[:, None], k], hr[k]], -1)] if kind == "gru" else []; return net(p, w[p[:, None], q], hr[q], cal[q], L[p, o], past[p, o], B[p, o], *e), (N[p[:, None], q], C[p[:, None], q])
    for i in range(steps):
        p, o = torch.from_numpy(rng.integers(0, P, batch)), torch.from_numpy(wd[rng.integers(0, len(wd), batch)]); (U, R), (n, c) = run(p, o); loss = sum((x.cumsum(1) - y.cumsum(1)).abs().mean() for x, y in ((U, n), (R, c))); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if i % 200 == 0 or i == steps - 1: print(kind, seed, i, "loss %.3f" % float(loss.detach()), "%.0f s" % (time.time() - t0), flush=True)
    if weekdays: return net, D
    G = grid(D); out = []
    with torch.no_grad():
        for j in range(0, len(G), 4096): g = torch.from_numpy(G[j:j + 4096]); (U, R), _ = run(g[:, 0], g[:, 1] * 24 + g[:, 2]); out.append(np.stack([U.cumsum(1)[:, [5, 11, 23, 47]].numpy(), R.cumsum(1)[:, [5, 11, 23, 47]].numpy()], 1))
    np.savez(DATA / tag / f"flows_{kind}_{seed}.npz", P=np.concatenate(out), ceiling=torch.nn.functional.softplus(net.k).detach().numpy(), seed=float(torch.nn.functional.softplus(net.e.detach())))


def truth(D, G):
    cn, cc = (np.concatenate([np.zeros((len(D["s"]), 1)), np.cumsum(D[k].astype(float), 1)], 1) for k in "NC"); p, o = G[:, 0], G[:, 1] * 24 + G[:, 2]; at = lambda c: np.stack([c[p, o + 1 + h] - c[p, o + 1] for h in (6, 12, 24, 48)], 1); return np.stack([at(cn), at(cc)], 1), D["B"][p, o]


def boost(tag, per=60):
    """gradient boosting on the same information: the state at the start, the clock and the weather of the hours ahead in blocks of six hours"""
    import lightgbm as lgb
    D = load(tag); P = len(D["ok"]); rng = np.random.default_rng(0); tr = np.stack([np.repeat(np.arange(P), per), rng.integers(START * 24, SPLIT * 24 - HOURS - 1, P * per)], 1); G = grid(D); te = np.stack([G[:, 0], G[:, 1] * 24 + G[:, 2]], 1); cw = np.concatenate([np.zeros((P, 1, D["w"].shape[-1]), np.float32), np.cumsum(D["w"], 1)], 1); mu = {k: D[k][:, START * 24:SPLIT * 24].mean(1) for k in "NCB"}

    def X(Q): p, o = Q.T; return np.concatenate([D["L"][p, o], D["past"][p, o], D["hr"][o], *[(cw[p, o + 1 + b] - cw[p, o + 1 + a]) / (b - a) for a, b in ((0, 6), (6, 12), (12, 24), (24, 36), (36, 48))], D["cal"][o + 1], D["cal"][o + 24], D["cal"][np.minimum(o + 48, D["T"] - 1)], np.stack([mu[k][p] for k in "NCB"], 1)], 1)
    fake = np.stack([tr[:, 0], tr[:, 1] // 24, tr[:, 1] % 24], 1); Y, _ = truth(D, fake); A, Z = X(tr), X(te); out = np.zeros((len(G), 2, 4))
    for i in range(2):
        for j in range(4): out[:, i, j] = np.maximum(lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=.05, num_leaves=31, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.6, n_jobs=2, verbose=-1).fit(A, Y[:, i, j]).predict(Z), 0)
    np.savez(DATA / tag / "flows_boost_0.npz", P=out)


def read(tag, out=None, B=2000):
    """errors of the numbers of new faults, of repairs and of the open faults after 24 and 48 hours, in days of usual new faults"""
    D = load(tag); G = grid(D); Y, b0 = truth(D, G); wk = np.unique(D["utility"][G[:, 0]] * 60 + G[:, 1] // 7, return_inverse=True)[1]; K = wk.max() + 1; cnt = np.random.default_rng(0).multinomial(K, np.full(K, 1 / K), B); n48 = Y[:, 0, 3] / 48; sets = {"all": np.ones(len(G), bool), "storms (new faults over twice the usual)": n48 >= 2, "backlogs (over three times the usual open)": b0 >= 3 * np.median(D["B"], 1)[G[:, 0]]}; F = {f.stem[6:]: np.load(f)["P"] for f in sorted((DATA / tag).glob("flows_*.npz"))}; u = np.expm1(D["past"][G[:, 0], G[:, 1] * 24 + G[:, 2], 3])[:, None] * np.array([6, 12, 24, 48.]); F["usual"] = np.stack([u, u], 1); R = {}
    err = lambda P: np.stack([np.abs(P[:, 0, 2:] - Y[:, 0, 2:]), np.abs(P[:, 1, 2:] - Y[:, 1, 2:]), np.abs((P[:, 0, 2:] - P[:, 1, 2:]) - (Y[:, 0, 2:] - Y[:, 1, 2:]))], 1) / 24; E = {k: err(P) for k, P in F.items()}; base = "full_0"
    for nm, z in sets.items():
        print(nm, z.sum(), "forecasts"); R[nm] = dict(n=int(z.sum())); S = {k: np.stack([[np.bincount(wk[z], e[z, i, j], K) for j in range(2)] for i in range(3)]) for k, e in E.items()}; n = np.bincount(wk[z], minlength=K)
        for k in E:
            m = S[k].sum(-1) / n.sum(); r = [[float(v) for v in (100 * (1 - S[base][i, 1].sum() / S[k][i, 1].sum()), *np.quantile(100 * (1 - (cnt @ S[base][i, 1]) / (cnt @ S[k][i, 1])), [.025, .975]))] for i in range(3)]; R[nm][k] = dict(new=m[0].tolist(), repairs=m[1].tolist(), open=m[2].tolist(), lower_by=dict(zip(("new", "repairs", "open"), r)))
            print("  %-14s new %.3f %.3f  repairs %.3f %.3f  open %.3f %.3f" % (k, *m.ravel()), "" if k == base else " | AsymODE lower at 48 h by " + "  ".join("%s %.1f%% [%.1f, %.1f]" % (q, *v) for q, v in zip(("new", "repairs", "open"), r)), flush=True)
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__":
    tag, what = sys.argv[1:3]
    if what == "fit": fit(tag, sys.argv[3], *[int(x) for x in sys.argv[4:5]])
    elif what == "boost": boost(tag)
    else: read(tag, *sys.argv[3:4])
