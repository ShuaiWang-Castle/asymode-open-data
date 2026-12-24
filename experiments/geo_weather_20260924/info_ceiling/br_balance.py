"""One count, two flows: models that are shown only the number of open faults, judged on the recorded new faults and repairs
(Brazilian dispatch records, info_ceiling/br_flows.py for the panel and the test origins).

    python br_balance.py <year tag> fit <variant> [seed]     writes data/interim/aneel/<tag>/balance_<variant>_<seed>.npz
    python br_balance.py <year tag> read [out.json]

Every model reads the weather, the clock, the weekday and the open faults up to the start, in units of the pool's mean number of open
faults, and is trained on the open faults of the next 48 hours alone (Poisson loss, which targets the mean). Recorded new faults and
repairs are used for the errors only.
  full        new = u(weather, clock);  repairs = r(weather, clock, past open faults) b / (1 + k b)
  population  new faults need open faults: u (b + seed)
  inputs      the damage network reads the open faults as well
  rates       no ceiling, k = 0
  all         all three
  free        both networks read everything, the open faults of the hour included; repairs still need open faults
  split       no model: the rises and the falls of the recorded hourly count"""
import json, sys, time
from pathlib import Path
import numpy as np
import br_flows as F

VARIANTS = ("full", "population", "inputs", "rates", "all", "free")


def data(tag):
    """the count and what is known without the two flows; the flows are kept apart for the errors"""
    D = F.load(tag); s = D["s"][:, None]; B = D["B"] * s; u = B[:, F.START * 24:F.SPLIT * 24].mean(1, keepdims=True); b = (B / u).astype(np.float32); r = F.roll
    return dict(b=b, unit=u[:, 0], w=D["w"], hr=D["hr"], cal=D["cal"], L=np.log1p(np.stack([b, r(b, 24) / 24, r(b, 72) / 72, r(b, 336) / 336], -1)).astype(np.float32), D=D)


def net(kind, P, dw, dh, dc, dl):
    import torch, torch.nn as nn, torch.nn.functional as f
    both, one, flat, free = kind in ("inputs", "all", "free"), kind in ("population", "all"), kind in ("rates", "all", "free"), kind == "free"; du, dr = dw + dh + dc + dl * both + free, dw + dh + dc + dl + free

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.u, self.r = (nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)) for d in (du, dr)); [nn.init.zeros_(q) for m in (self.u, self.r) for q in m[-1].parameters()]
            self.a, self.b, self.k, self.e = nn.Parameter(torch.full((P,), -2.0)), nn.Parameter(torch.full((P,), -2.0)), nn.Parameter(torch.full((P,), -3.0)), nn.Parameter(torch.tensor(0.0))

        def forward(self, p, w, hr, cal, L, b):
            h = L[:, None].expand(-1, w.shape[1], -1); x, y = torch.cat([hr, w, cal] + [h] * both, -1), torch.cat([hr, w, cal, h], -1); k = 0.0 if flat else f.softplus(self.k[p]); e = f.softplus(self.e); U, R, S = [], [], []
            if not free: u, r = torch.exp((self.a[p, None] + self.u(x)[..., 0]).clamp(-9, 4)), 1 - torch.exp(-torch.exp((self.b[p, None] + self.r(y)[..., 0]).clamp(-9, 2)))
            for t in range(w.shape[1]):
                if free: z = torch.cat([x[:, t], torch.log1p(b)[:, None]], -1); new, rate = torch.exp((self.a[p] + self.u(z)[..., 0]).clamp(-9, 4)), 1 - torch.exp(-torch.exp((self.b[p] + self.r(z)[..., 0]).clamp(-9, 2)))
                else: new, rate = u[:, t] * (b + e) if one else u[:, t], r[:, t]
                out = rate * b / (1 + k * b); b = (b + new - out).clamp(max=1e4); U.append(new); R.append(out); S.append(b)
            return torch.stack(U, 1), torch.stack(R, 1), torch.stack(S, 1)
    return Net()


def fit(tag, kind, seed=0, steps=1600, batch=384):
    import torch
    torch.set_num_threads(2); torch.manual_seed(seed); rng = np.random.default_rng(seed); Q = data(tag); P = len(Q["b"]); w, hr, cal, L, b = (torch.from_numpy(Q[k]) for k in ("w", "hr", "cal", "L", "b")); m = net(kind, P, *(v.shape[-1] for v in (w, hr, cal, L))); H = F.HOURS
    pool = [m.a, m.b, m.k, m.e]; ids = {id(q) for q in pool}; opt = torch.optim.Adam([dict(params=[q for q in m.parameters() if id(q) not in ids]), dict(params=pool)]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [6e-3, 4e-2], total_steps=steps, pct_start=.2); tt = torch.arange(1, H + 1); t0 = time.time()
    run = lambda p, o: m(p, w[p[:, None], o[:, None] + tt], hr[o[:, None] + tt], cal[o[:, None] + tt], L[p, o], b[p, o])
    for i in range(steps):
        p, o = torch.from_numpy(rng.integers(0, P, batch)), torch.from_numpy(rng.integers(F.START * 24, F.SPLIT * 24 - H - 1, batch)); S = run(p, o)[2].clamp(min=1e-3); y = b[p[:, None], o[:, None] + tt]; loss = (S - y * torch.log(S)).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if i % 200 == 0 or i == steps - 1: print(kind, seed, i, "loss %.4f" % float(loss.detach()), "%.0f s" % (time.time() - t0), flush=True)
    G = F.grid(Q["D"]); out = []
    with torch.no_grad():
        for j in range(0, len(G), 4096): g = torch.from_numpy(G[j:j + 4096]); U, R, _ = run(g[:, 0], g[:, 1] * 24 + g[:, 2]); out.append(np.stack([U.cumsum(1)[:, [5, 11, 23, 47]].numpy(), R.cumsum(1)[:, [5, 11, 23, 47]].numpy()], 1) * Q["unit"][G[j:j + 4096, 0]][:, None, None])
    np.savez(F.DATA / tag / f"balance_{kind}_{seed}.npz", P=np.concatenate(out), ceiling=torch.nn.functional.softplus(m.k).detach().numpy())


def read(tag, out=None, reps=2000):
    """errors of new faults and of repairs over 24 and 48 hours and of the open faults after them, in days of usual new faults"""
    D = F.load(tag); G = F.grid(D); Y, b0 = F.truth(D, G); s = D["s"][G[:, 0]][:, None, None]; n48 = Y[:, 0, 3] / 48; wk = np.unique(D["utility"][G[:, 0]] * 60 + G[:, 1] // 7, return_inverse=True)[1]; K = wk.max() + 1; cnt = np.random.default_rng(0).multinomial(K, np.full(K, 1 / K), reps)
    M = {f.stem[8:]: np.load(f)["P"] / s for f in sorted((F.DATA / tag).glob("balance_*.npz"))}; d = np.diff(np.concatenate([np.zeros((len(D["B"]), 1)), D["B"]], 1), axis=1); cu, cd = (np.concatenate([np.zeros((len(d), 1)), np.cumsum(np.maximum(q, 0), 1)], 1) for q in (d, -d)); o = G[:, 1] * 24 + G[:, 2]; M["split"] = np.stack([np.stack([c[G[:, 0], o + 1 + h] - c[G[:, 0], o + 1] for h in (6, 12, 24, 48)], 1) for c in (cu, cd)], 1)
    sets = {"all": np.ones(len(G), bool), "storms (new faults over twice the usual)": n48 >= 2, "backlogs (over three times the usual open)": b0 >= 3 * np.median(D["B"], 1)[G[:, 0]]}; R = {}
    if (F.DATA / tag / "flows_full_0.npz").exists(): M["taught both flows"] = np.load(F.DATA / tag / "flows_full_0.npz")["P"]
    for nm, z in sets.items():
        R[nm] = dict(n=int(z.sum())); print(nm, z.sum(), "forecasts"); q = np.bincount(wk[z], minlength=K); E = {}
        for k, P in M.items(): E[k] = np.stack([np.abs(P[:, 0] - Y[:, 0]), np.abs(P[:, 1] - Y[:, 1]), np.abs((P[:, 0] - P[:, 1]) - (Y[:, 0] - Y[:, 1]))], 1)[..., 2:] / 24
        S = {k: np.stack([[np.bincount(wk[z], e[z, i, j], K) for j in range(2)] for i in range(3)]) for k, e in E.items()}
        for k, P in M.items():
            lv = [float(P[z, i, 3].sum() / Y[z, i, 3].sum()) for i in range(2)]; m = S[k].sum(-1) / q.sum(); r = [[float(v) for v in (100 * (1 - S["full_0"][i, 1].sum() / S[k][i, 1].sum()), *np.quantile(100 * (1 - (cnt @ S["full_0"][i, 1]) / (cnt @ S[k][i, 1])), [.025, .975]))] for i in range(3)] if "full_0" in S else None
            R[nm][k] = dict(new=m[0].tolist(), repairs=m[1].tolist(), open=m[2].tolist(), level=lv, lower_by=r); print("  %-18s new %.3f %.3f  repairs %.3f %.3f  open %.3f %.3f | level new %.2f repairs %.2f" % (k, *m.ravel(), *lv), "" if r is None or k == "full_0" else "| full lower at 48 h by " + "  ".join("%s %.0f%% [%.0f, %.0f]" % (a, *v) for a, v in zip(("new", "repairs", "open"), r)), flush=True)
    if out: Path(out).write_text(json.dumps(R, indent=1) + "\n")


if __name__ == "__main__":
    tag, what = sys.argv[1:3]
    fit(tag, sys.argv[3], *[int(x) for x in sys.argv[4:6]]) if what == "fit" else read(tag, *sys.argv[3:4])
