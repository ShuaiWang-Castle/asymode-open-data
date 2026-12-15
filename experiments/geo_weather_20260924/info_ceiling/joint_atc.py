"""J19 (notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md): an attention-based, non-Gaussian learned copula (ATC) as an external-style
baseline for NSC, in the spirit of TACTiS-2 (re-implemented here; no external code). Rows, marginals, residual pools, regions,
pseudo-regions, metrics, random numbers and bootstrap are those of J13 / J4 / J11; NSC (J13's chosen configuration, steps and seed)
and NFC (M1's) are retrained exactly as in J13 / J15, so their scenarios and the STR / NSC / NFC gains reproduce J13.

ATC. The variables of a storm are its counties x the four lags (6, 12, 24, 48 h); each variable is embedded from the county's 17
features (NFC's, no date) and a lag one-hot. An encoder (self-attention over all variables of the storm, with a learned per-head
distance penalty) contextualizes the embeddings. The copula is autoregressive in a random order of the variables: each variable's
normal score, given the scores revealed before it, is a Gaussian mixture (4 components) whose parameters come from a decoder that
attends from the variable's embedding to a learned start token and to the revealed variables' (embedding + value) tokens, again with
the distance penalty. Trained by full negative log-likelihood with a fresh random order per storm and epoch (Adam, lr 1e-3).
Selection: D in {32, 64} trained on training folds 0-3 with early stopping on fold 4 (validation NLL with fixed orders, patience 4
epochs, at most 40 epochs); the chosen configuration is refitted on all training folds for its selected number of epochs. Scenarios:
200 autoregressive draws per test storm; every score aggregates within storm x 2-degree cells, so each cell's variables are drawn in
their own pass, revealed first in a random order (the model's exact marginal for the cell; the encoder sees the whole storm). IND's
draws are reordered lag by lag by their ranks (as for every arm).
  python joint_atc.py smoke          few storms, few epochs: shapes and the sampling / likelihood identity, no readings
  python joint_atc.py run J4 0       one split x origin -> nfc_parts/J19_J4_o0.json in the runs directory
  python joint_atc.py collect        -> results/v1/info_ceiling/joint_atc.json with the registered decisions
"""
from __future__ import annotations

import json
import sys

import numpy as np

_ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
import joint_flex as jf  # noqa: E402
import joint_holdout as jh  # noqa: E402
import joint_nfc as jn  # noqa: E402
import joint_nsc as js  # noqa: E402
from joint_endog_nfc import rows_b  # noqa: E402
from joint_field import pairs  # noqa: E402
from joint_gap import EVAL, MDRAW, SEED  # noqa: E402
from joint_struct import PAIR_CAP  # noqa: E402
from restoration_curves import RES  # noqa: E402

OUTA = RES / "joint_atc.json"
ARMS = ("IND", "STR", "NFC", "NSC", "ATC")
COMP = (("NSC", "ATC"), ("ATC", "NFC"), ("ATC", "IND"), ("ATC", "STR"), ("NSC", "NFC"), ("STR", "IND"), ("NSC", "IND"), ("NFC", "IND"),
        ("NSC", "STR"))
GRID = [dict(D=32), dict(D=64)]
HEADS, N_ENC, N_DEC, N_MIX, LR_A, EPOCHS, PAT, BUDGET = 4, 2, 2, 4, 1e-3, 40, 4, 600_000
MARGIN_L, MARGIN_W = -0.0025, -0.005
SPLITS, ORIGINS, SEEDS = ("J4", "J11"), (0, 12), (0, 1)
NL = len(EVAL)


def make_atc(d_in, cfg):
    import torch
    import torch.nn as nn
    D = cfg["D"]; dh = D // HEADS

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4)); self.alpha = nn.Parameter(torch.zeros(HEADS))

        def forward(self, xq, xk, xv, dist, allow):
            # xq [B,Tq,D]; xk, xv [B,Tk,D]; dist [B,Tq,Tk] in 100 km; allow [B,Tq,Tk] bool
            B, Tq, Tk = xq.shape[0], xq.shape[1], xk.shape[1]
            q = self.q(xq).view(B, Tq, HEADS, dh).transpose(1, 2); k = self.k(xk).view(B, Tk, HEADS, dh).transpose(1, 2)
            v = self.v(xv).view(B, Tk, HEADS, dh).transpose(1, 2)
            lg = q @ k.transpose(-1, -2) / dh ** 0.5 - nn.functional.softplus(self.alpha)[None, :, None, None] * dist[:, None]
            lg = lg.masked_fill(~allow[:, None], float("-inf"))
            return self.o((torch.softmax(lg, -1) @ v).transpose(1, 2).reshape(B, Tq, D))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.att, self.n1, self.n2 = Attn(), nn.LayerNorm(D), nn.LayerNorm(D)
            self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.SiLU(), nn.Linear(2 * D, D))

        def forward(self, x, kv, dist, allow):
            x = x + self.att(self.n1(x), kv, kv, dist, allow)
            return x + self.ff(self.n2(x))

    class ATC(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Sequential(nn.Linear(d_in + NL, D), nn.SiLU(), nn.Linear(D, D))
            self.enc = nn.ModuleList([Block() for _ in range(N_ENC)]); self.dec = nn.ModuleList([Block() for _ in range(N_DEC)])
            self.val = nn.Sequential(nn.Linear(1, D), nn.SiLU(), nn.Linear(D, D)); self.start = nn.Parameter(torch.zeros(1, 1, D))
            self.nd = nn.LayerNorm(D); self.out = nn.Linear(D, 3 * N_MIX)

        def encode(self, X, dist, valid):
            h = self.emb(X); allow = valid[:, None, :].expand(-1, X.shape[1], -1)
            for blk in self.enc:
                h = blk(h, h, dist, allow)
            return h

        def mix(self, q):
            o = self.out(self.nd(q)); lw, mu, ls = o[..., :N_MIX], o[..., N_MIX:2 * N_MIX], o[..., 2 * N_MIX:].clamp(-4.0, 2.0)
            return torch.log_softmax(lw, -1), mu, ls

        def nll(self, X, z, dist, valid, rank):
            """Mean NLL per valid variable; X [B,T,d], z [B,T], dist [B,T,T], valid [B,T] bool, rank [B,T] (order of revelation)."""
            B, T = z.shape; h = self.encode(X, dist, valid)
            tok = torch.cat([self.start.expand(B, 1, -1), h + self.val(z[..., None])], 1)
            dx = torch.cat([torch.zeros(B, T, 1), dist], 2)
            allow = torch.cat([torch.ones(B, T, 1, dtype=torch.bool), valid[:, None, :] & (rank[:, None, :] < rank[:, :, None])], 2)
            q = h
            for blk in self.dec:
                q = blk(q, tok, dx, allow)
            lw, mu, ls = self.mix(q); zz = z[..., None]
            lp = torch.logsumexp(lw - ls - 0.5 * ((zz - mu) / ls.exp()) ** 2 - 0.5 * np.log(2 * np.pi), -1)
            return -(lp * valid).sum() / valid.sum()

        @torch.no_grad()
        def sample(self, X, dist, order, M, gen, return_logp=False, h=None):
            """M autoregressive draws [M, T] for one storm (X [T,d], dist [T,T]) revealing the variables in `order` (all of them or a
            subset, which then has the model's exact marginal under that order); keys / values cached; h = precomputed encoding."""
            T = X.shape[0]
            if h is None:
                h = self.encode(X[None], dist[None], torch.ones(1, T, dtype=torch.bool))[0]
            Kc = [torch.empty(M, HEADS, T + 1, dh) for _ in self.dec]; Vc = [torch.empty(M, HEADS, T + 1, dh) for _ in self.dec]
            pen = [nn.functional.softplus(blk.att.alpha) for blk in self.dec]; st = self.start[0].expand(M, -1)
            for l_, blk in enumerate(self.dec):
                Kc[l_][:, :, 0] = blk.att.k(st).view(M, HEADS, dh); Vc[l_][:, :, 0] = blk.att.v(st).view(M, HEADS, dh)
            zs = torch.zeros(M, T); lps = torch.zeros(M); order = [int(v) for v in order]
            for k, v in enumerate(order):
                dv = torch.cat([torch.zeros(1), dist[v, order[:k]]]) if k else torch.zeros(1)
                q = h[v].expand(M, -1)
                for l_, blk in enumerate(self.dec):
                    qh = blk.att.q(blk.n1(q)).view(M, HEADS, dh)
                    lg = (qh[:, :, None, :] * Kc[l_][:, :, :k + 1]).sum(-1) / dh ** 0.5 - pen[l_][None, :, None] * dv[None, None, :]
                    att = (torch.softmax(lg, -1)[..., None] * Vc[l_][:, :, :k + 1]).sum(2).reshape(M, D)
                    q = q + blk.att.o(att); q = q + blk.ff(blk.n2(q))
                lw, mu, ls = self.mix(q)
                comp = torch.multinomial(lw.exp(), 1, generator=gen)[:, 0]
                z = mu.gather(1, comp[:, None])[:, 0] + ls.gather(1, comp[:, None])[:, 0].exp() * torch.randn(M, generator=gen)
                if return_logp:
                    lps += torch.logsumexp(lw - ls - 0.5 * ((z[:, None] - mu) / ls.exp()) ** 2 - 0.5 * np.log(2 * np.pi), -1)
                zs[:, v] = z; tok = h[v][None, :] + self.val(z[:, None])
                for l_, blk in enumerate(self.dec):
                    Kc[l_][:, :, k + 1] = blk.att.k(tok).view(M, HEADS, dh); Vc[l_][:, :, k + 1] = blk.att.v(tok).view(M, HEADS, dh)
            return (zs, lps) if return_logp else zs
    torch.manual_seed(SEED)
    return ATC()


def storm_items(R, X, zl, rows_ok):
    """Per storm: (rows, X_storm [4n, d+4], z [4n] or None, dist [4n, 4n] in 100 km); variable order is county-major."""
    g = R["g"]; items = []; eye = np.eye(NL, dtype=np.float32)
    for s in np.unique(g[rows_ok]):
        m = rows_ok[g[rows_ok] == s]; n = len(m)
        Xs = np.concatenate([np.repeat(X[m], NL, 0), np.tile(eye, (n, 1))], 1)
        d = np.linalg.norm(R["xyz"][m][:, None, :] - R["xyz"][m][None, :, :], axis=-1) / 100.0
        items.append((m, Xs, None if zl is None else zl[m].reshape(-1).astype(np.float32), np.repeat(np.repeat(d, NL, 0), NL, 1).astype(np.float32)))
    return items


def batches(items, rng, shuffle=True):
    """Groups storms of similar size so that B * T^2 stays under BUDGET."""
    idx = np.argsort([len(it[2]) for it in items], kind="stable"); groups, cur, tmax = [], [], 0
    for i in idx:
        T = len(items[i][2]); tm = max(tmax, T)
        if cur and (len(cur) + 1) * tm * tm > BUDGET:
            groups.append(cur); cur, tm = [], T
        cur.append(i); tmax = tm
    if cur:
        groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    return groups


def collate(items, grp, rng):
    import torch
    T = max(len(items[i][2]) for i in grp); B = len(grp); d = items[grp[0]][1].shape[1]
    X = np.zeros((B, T, d), np.float32); z = np.zeros((B, T), np.float32); dist = np.zeros((B, T, T), np.float32)
    valid = np.zeros((B, T), bool); rank = np.full((B, T), 10 ** 6, np.int64)
    for b, i in enumerate(grp):
        _, Xs, zs, ds = items[i]; t = len(zs)
        X[b, :t], z[b, :t], dist[b, :t, :t], valid[b, :t], rank[b, :t] = Xs, zs, ds, True, rng.permutation(t)
    return tuple(torch.as_tensor(a) for a in (X, z, dist, valid, rank))


def mean_nll_items(model, items, seed):
    import torch
    rng = np.random.default_rng([SEED, 19, seed]); tot, n = 0.0, 0
    with torch.no_grad():
        for grp in batches(items, rng, shuffle=False):
            X, z, dist, valid, rank = collate(items, grp, rng); k = int(valid.sum())
            tot += float(model.nll(X, z, dist, valid, rank)) * k; n += k
    return tot / max(n, 1)


def train_atc(model, items, epochs, val_items=None, seed=0):
    import torch
    torch.manual_seed(SEED + seed); rng = np.random.default_rng([SEED, seed, 23]); opt = torch.optim.Adam(model.parameters(), lr=LR_A)
    best, best_e, state, hist, wait = np.inf, 0, None, [], 0
    if val_items is not None:
        best = mean_nll_items(model, val_items, 0); state = {k: v.clone() for k, v in model.state_dict().items()}; hist.append((0, best))
    for e in range(1, epochs + 1):
        for grp in batches(items, rng):
            X, z, dist, valid, rank = collate(items, grp, rng); loss = model.nll(X, z, dist, valid, rank)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        if val_items is not None:
            v = mean_nll_items(model, val_items, 0); hist.append((e, v))
            if v < best - 1e-6:
                best, best_e, wait = v, e, 0; state = {k: x.clone() for k, x in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PAT:
                    break
    if val_items is not None:
        model.load_state_dict(state)
    return dict(best_val=float(best), best_epoch=int(best_e), curve=[(int(a), float(b)) for a, b in hist])


def atc_latents(model, X, R, m, key):
    """Latent scores [rows, MDRAW, lags] for the rows m of one storm. The scores only aggregate within storm x 2-degree cells (the
    scoring regions), so each cell's variables are drawn in their own pass, revealed first in a random order: that is the model's
    exact marginal for the cell. The encoder sees the whole storm."""
    import torch
    it = storm_items(R, X, None, m)[0]; n = len(it[0]); Xs, ds = torch.as_tensor(it[1]), torch.as_tensor(it[3])
    with torch.no_grad():
        h = model.encode(Xs[None], ds[None], torch.ones(1, n * NL, dtype=torch.bool))[0]
    cell = R["cx"][m].astype(np.int64) * 100_000 + R["cy"][m].astype(np.int64); out = np.empty((MDRAW, n * NL), np.float32)
    for k, c in enumerate(np.unique(cell)):
        var = (np.flatnonzero(cell == c)[:, None] * NL + np.arange(NL)[None, :]).reshape(-1)
        rg = np.random.default_rng([*key, k]); order = var[rg.permutation(len(var))]
        gen = torch.Generator().manual_seed(int(rg.integers(2 ** 62)))
        out[:, var] = model.sample(Xs, ds, order, MDRAW, gen, h=h).numpy()[:, var]
    return out.reshape(MDRAW, n, NL).transpose(1, 0, 2)


def retrain_j13(split, origin, R, X, zt, full, fits, smoke):
    """NSC (J13's chosen configuration / steps / seed) and NFC (M1's), retrained exactly as in J13."""
    out = {}
    if smoke:
        cfg_n, i_n, st_n = js.GRIDS["NSC"][0], 0, 5; cfg_f, i_f, st_f = jn.GRIDS["NFC"][0], 0, 5
    else:
        cf = json.loads((jn.PARTS / f"J13_{split}_o{origin}.json").read_text())["selection"]["NSC"]["configs"]
        i_n = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg_n, st_n = cf[i_n]["cfg"], cf[i_n]["best_step"]
        cf = json.loads((jn.PARTS / f"{split}_o{origin}.json").read_text())["selection"]["NFC"]["configs"]
        i_f = min(range(len(cf)), key=lambda i: cf[i]["best_val"]); cfg_f, st_f = cf[i_f]["cfg"], cf[i_f]["best_step"]
    m = jn.make_model(X.shape[1], cfg_f, jn.start(cfg_f, fits["STR"], i_f)); jn.train(m, X, zt, *full, cfg_f, st_f, val=None, seed=100 + i_f); out["NFC"] = m
    m = js.make_nsc(X.shape[1], cfg_n, fits["STR"]); jn.train(m, X, zt, *full, cfg_n, st_n, val=None, seed=100 + i_n); out["NSC"] = m
    return out


def run(split, origin, smoke):
    import torch
    torch.set_num_threads(2)
    R, b = rows_b(split, origin, smoke); TEST = jh.TEST; fl = R["fold"]
    elig, st, pools, zs_, zl = jh.strata_h(R); tr = (fl < TEST) & elig
    pi, pj, dd = pairs(R, tr)
    if len(pi) > PAIR_CAP:
        kk = np.sort(np.random.default_rng([SEED, 99]).choice(len(pi), PAIR_CAP, replace=False)); pi, pj, dd = pi[kk], pj[kk], dd[kk]
    fits, gains_ref = jn.stored(split, origin)
    Xn = jn.features(R, tr); X = torch.as_tensor(Xn); zt = torch.as_tensor(np.nan_to_num(zl), dtype=torch.float32)
    rw = np.flatnonzero(tr & np.isfinite(zl).all(1)); full = (rw, pi, pj, dd.astype(np.float32))
    models = retrain_j13(split, origin, R, X, zt, full, fits, smoke)
    it_tr = storm_items(R, Xn, zl, rw[fl[rw] != jn.VAL_FOLD]); it_va = storm_items(R, Xn, zl, rw[fl[rw] == jn.VAL_FOLD]); it_all = storm_items(R, Xn, zl, rw)
    sizes = np.array([len(it[0]) for it in it_all])
    sel = []
    for c, cfg in enumerate(GRID[:1] if smoke else GRID):
        h = train_atc(make_atc(Xn.shape[1], cfg), it_tr, 2 if smoke else EPOCHS, val_items=it_va, seed=c); sel.append(dict(cfg=cfg, **h))
        print(f"  {split} origin {origin} ATC {cfg}: stopped at epoch {h['best_epoch']}" + ("" if smoke else f" val {h['best_val']:.5f}"), flush=True)
    bi = min(range(len(sel)), key=lambda i: sel[i]["best_val"]); cfg = sel[bi]["cfg"]
    atc = make_atc(Xn.shape[1], cfg); train_atc(atc, it_all, 1 if smoke else max(1, sel[bi]["best_epoch"]), val_items=None, seed=100 + bi)
    atc.eval(); models["ATC"] = atc
    out = dict(split=split, origin=origin, seeds={}, selection=dict(chosen=cfg, configs=sel), atc_parameters=int(sum(p.numel() for p in atc.parameters())),
               nsc_parameters=int(sum(p.numel() for p in models["NSC"].parameters())), nfc_parameters=int(sum(p.numel() for p in models["NFC"].parameters())),
               training_storms=int(len(it_all)), training_rows=int(len(rw)), storm_size_quantiles=np.quantile(sizes, [.5, .9, .99, 1]).tolist())
    if smoke:  # sampling / likelihood identity on one multi-county training storm
        it = next(x for x in it_all if len(x[0]) >= 2); order = np.random.default_rng(5).permutation(len(it[2])); gen = torch.Generator().manual_seed(5)
        zs, lps = atc.sample(torch.as_tensor(it[1]), torch.as_tensor(it[3]), order, 3, gen, return_logp=True)
        rank = np.empty(len(order), np.int64); rank[order] = np.arange(len(order))
        with torch.no_grad():
            nl_ = [float(atc.nll(torch.as_tensor(it[1])[None], zs[k][None], torch.as_tensor(it[3])[None], torch.ones(1, len(order), dtype=torch.bool),
                                 torch.as_tensor(rank)[None])) * len(order) for k in range(3)]
        out["identity"] = float(max(abs(a + float(b)) for a, b in zip(nl_, lps)))
    params = {k: fits[k] for k in ("COP", "SEP", "STR")}; jf.ARMS, jf.COMP = ARMS, COMP
    for sd in SEEDS:
        E, te, pos = jh.generate(R, st, pools, params, sd); base = SEED + sd
        for a in models:
            E[a] = np.empty_like(E["IND"])
        for s in np.unique(R["g"][te]):
            m = np.flatnonzero(R["g"] == s); p_ = pos[m]; srt = np.sort(E["IND"][p_], axis=1); key = int(s) % (2 ** 31)
            for a, mdl in models.items():
                lat = atc_latents(mdl, Xn, R, m, [base, key, 11]) if a == "ATC" else jn.latents(mdl, X, R, m, [base, key, 7])
                E[a][p_] = np.take_along_axis(srt, np.argsort(np.argsort(lat, axis=1), axis=1), axis=1)
        if smoke:
            ok = all(np.array_equal(np.sort(E[a], axis=1), np.sort(E["IND"], axis=1)) for a in models)
            r = jf.one_lag(R, E, pos, te, 48, SEED, extra=True); w = jf.one_work(R, E, pos, te, SEED + 7)
            print(f"  smoke {split} origin {origin}: finite {all(np.isfinite(E[a]).all() for a in ARMS)} | arms keep IND's draws {ok} | sampling vs "
                  f"likelihood |diff| {out['identity']:.1e} | ATC params {out['atc_parameters']} | keys {sorted(r)} {sorted(w)}", flush=True)
            return out
        lags = {f"L{L}": jf.one_lag(R, E, pos, te, L, SEED + 100 * origin + L, extra=True) for L in EVAL}
        G = lambda L, c: lags[f"L{L}"]["gains"][c]  # noqa: E731
        rep = max(abs(x - y) for L in EVAL for x, y in zip(G(L, "STR_vs_IND"), gains_ref[str(sd)][f"L{L}"]))
        j13 = json.loads((jn.PARTS / f"J13_{split}_o{origin}.json").read_text())["seeds"][str(sd)]
        rep13 = max(abs(G(L, "NSC_vs_NFC")[0] - j13["lags"][f"L{L}"]["gains"]["NSC_vs_NFC"][0]) for L in EVAL)
        wk = jf.one_work(R, E, pos, te, SEED + 100 * origin + 7)
        rep13 = max(rep13, abs(wk["gains"]["NSC_vs_NFC"][0] - j13["workload"]["gains"]["NSC_vs_NFC"][0]))
        out["seeds"][str(sd)] = dict(lags=lags, workload=wk, reproduces_STR_vs_IND=rep, reproduces_J13_NSC_vs_NFC=rep13)
        print(f"  {split} origin {origin} seed {sd}: reproduces {rep:.1e} / J13 {rep13:.1e} | " + " | ".join(
            f"L{L} " + json.dumps({c: [round(100 * x, 2) for x in G(L, c)] for c in ("NSC_vs_ATC", "ATC_vs_NFC")}) for L in EVAL)
            + " | work " + json.dumps({c: [round(100 * x, 2) for x in wk["gains"][c]] for c in ("NSC_vs_ATC", "ATC_vs_NFC", "ATC_vs_IND")}), flush=True)
        del E
    jn.PARTS.mkdir(parents=True, exist_ok=True); (jn.PARTS / f"J19_{split}_o{origin}.json").write_text(json.dumps(out, indent=1))
    return out


def collect():
    parts = {(sp, o): json.loads((jn.PARTS / f"J19_{sp}_o{o}.json").read_text()) for sp in SPLITS for o in ORIGINS}
    lo = lambda P, sd, c, L=48: (P["seeds"][sd]["workload"] if L == "w" else P["seeds"][sd]["lags"][f"L{L}"])["gains"][c]  # noqa: E731

    def three(P, c, L):
        v = [lo(P, sd, c, L) for sd in ("0", "1")]
        return "better" if all(x[1] > 0 for x in v) else ("worse" if all(x[2] < 0 for x in v) else "tie")
    dec = {"reproduces": all(P["seeds"][sd]["reproduces_STR_vs_IND"] < 1e-9 and P["seeds"][sd]["reproduces_J13_NSC_vs_NFC"] < 1e-6
                             for P in parts.values() for sd in ("0", "1")),
           "J19a_NSC_noninferior_to_ATC_peak": {sp: all(lo(parts[(sp, 0)], sd, "NSC_vs_ATC", 48)[1] > MARGIN_L and
                                                        lo(parts[(sp, 0)], sd, "NSC_vs_ATC", "w")[1] > MARGIN_W for sd in ("0", "1")) for sp in SPLITS},
           "J19b_ATC_vs_NFC_peak": {sp: {"L48": three(parts[(sp, 0)], "ATC_vs_NFC", 48), "workload": three(parts[(sp, 0)], "ATC_vs_NFC", "w")} for sp in SPLITS},
           "J19c_NSC_vs_ATC_plus12": {sp: {"L48": three(parts[(sp, 12)], "NSC_vs_ATC", 48), "workload": three(parts[(sp, 12)], "NSC_vs_ATC", "w")} for sp in SPLITS}}
    out = {"design": "notes/JOINT_SCENARIO_SCOPE_20261213_ZH.md (J19)", "arms": ARMS, "margins": dict(lags=MARGIN_L, workload=MARGIN_W),
           **{f"{sp}_origin_{o}": P for (sp, o), P in parts.items()}, "decision": dec}
    OUTA.write_text(json.dumps(out, indent=1)); print("decision", json.dumps(dec), "->", OUTA, flush=True)


if __name__ == "__main__":
    if _ARGS and _ARGS[0] == "smoke":
        for sp in SPLITS:
            run(sp, 0, True)
    elif _ARGS and _ARGS[0] == "run":
        run(_ARGS[1], int(_ARGS[2]), False)
    elif _ARGS and _ARGS[0] == "collect":
        collect()
