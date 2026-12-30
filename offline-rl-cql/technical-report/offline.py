"""Small, fast versions of BC, TD3+BC, IQL and CQL for one CPU core. The losses, networks (two hidden layers of 256) and update order follow d3rlpy 2.8.1, the library of the project;
c1b_losses.py compares them with the library. Data: Minari files mujoco/<env>/medium-v0 (environment variable MINARI_DATASETS_PATH or ~/.minari/datasets)."""
import copy, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1); H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("MINARI_DATASETS_PATH", os.path.expanduser("~/.minari/datasets")); ENV = dict(walker2d="Walker2d-v5", hopper="Hopper-v5")


def episodes(name):
    """Every episode as stored: T+1 observations, T actions, T rewards, terminated, truncated."""
    import h5py
    with h5py.File(f"{ROOT}/mujoco/{name}/medium-v0/data/main_data.hdf5") as f:
        return [dict(o=f[k]["observations"][:], a=f[k]["actions"][:], r=f[k]["rewards"][:], term=bool(f[k]["terminations"][-1]), trunc=bool(f[k]["truncations"][-1])) for k in sorted(f, key=lambda k: int(k.split("_")[-1]))]


def pairs(E, mode):
    """Transitions (state, action, reward, next state, terminal, episode).
    right: action t with the state in which it was taken. library: as d3rlpy 2.8.1 get_minari builds them: all observations are joined, all actions are joined, and both are cut at the rows where the actions
    end; every episode has one more observation than actions, so episode e (counted from 0) gets observations that are e rows too early. shift k: action t with the state k steps earlier (k < 0: later)."""
    S, A, R, N, D, I = [], [], [], [], [], []; O = np.concatenate([e["o"] for e in E]) if mode == "library" else None; row = 0
    for i, e in enumerate(E):
        T = len(e["a"]); k = int(mode[5:]) if mode.startswith("shift") else 0; o = O[row:row + T] if mode == "library" else e["o"][:T]; row += T
        m = T if e["term"] and not e["trunc"] else T - 1                                            # the library drops the last step of an episode that was only cut off by the time limit
        if mode.startswith("shift"):
            t = np.arange(max(0, k), min(m, T + k - 1) if k < 0 else m)
            if len(t) == 0: continue                                                               # an episode shorter than the shift
            s, n = e["o"][t - k], e["o"][t - k + 1]; a, r = e["a"][t], e["r"][t]; d = np.zeros(len(t)); d[-1] = float(m == T and k >= 0)
        else: t = np.arange(m); s, a, r = o[t], e["a"][t], e["r"][t]; n = o[np.minimum(t + 1, T - 1)]; d = np.zeros(m); d[-1] = float(m == T)
        S.append(s); A.append(a); R.append(r); N.append(n); D.append(d); I.append(np.full(len(s), i))
    return [np.concatenate(x) for x in (S, A, R, N, D, I)]


def mlp(i, o): return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o))


class Data:
    def __init__(s, E, mode, held=0.05):
        S, A, R, N, D, I = pairs(E, mode); f = lambda x: torch.from_numpy(np.asarray(x, np.float32)); s.mu, s.sd = S.mean(0), S.std(0) + 1e-3; s.lo, s.hi = A.min(0), A.max(0); S, N = (S - s.mu) / s.sd, (N - s.mu) / s.sd; A = (A - s.lo) / (s.hi - s.lo) * 2 - 1
        k = I >= len(E) * (1 - held); s.train = [f(x[~k]) for x in (S, A, R, N, D)]; s.held = [f(x[k]) for x in (S, A, R, N, D)]; s.do, s.da = S.shape[1], A.shape[1]

    def batch(s, n, g): i = torch.randint(0, len(s.train[0]), (n,), generator=g); return [x[i] for x in s.train]


class Algo:
    """One update per call of step(); act() gives the deterministic action in [-1, 1]."""
    def __init__(s, D): s.do, s.da = D.do, D.da
    def q(s, Q, o, a): x = torch.cat([o, a], -1); return torch.stack([m(x)[..., 0] for m in Q])
    def soft(s, T, Q, tau=0.005):
        with torch.no_grad(): torch._foreach_lerp_(list(T.parameters()), list(Q.parameters()), tau)


class BC(Algo):
    def __init__(s, D, lr=1e-3): super().__init__(D); s.pi = mlp(D.do, D.da); s.opt = torch.optim.Adam(s.pi.parameters(), lr)
    def step(s, o, a, r, n, d): l = F.mse_loss(torch.tanh(s.pi(o)), a); s.opt.zero_grad(); l.backward(); s.opt.step(); return dict(policy=float(l))
    def act(s, o): return torch.tanh(s.pi(o))


class TD3BC(Algo):
    def __init__(s, D, lr=3e-4, alpha=2.5, critics=2):
        super().__init__(D); s.pi = mlp(D.do, D.da); s.Q = nn.ModuleList(mlp(D.do + D.da, 1) for _ in range(critics)); s.tpi, s.tQ = copy.deepcopy(s.pi), copy.deepcopy(s.Q); s.op, s.oq = torch.optim.Adam(s.pi.parameters(), lr), torch.optim.Adam(s.Q.parameters(), lr); s.alpha, s.n = alpha, 0
    def step(s, o, a, r, n, d):
        with torch.no_grad(): b = torch.tanh(s.tpi(n)); b = (b + (torch.randn_like(b) * 0.2).clamp(-0.5, 0.5)).clamp(-1, 1); y = r + 0.99 * (1 - d) * s.q(s.tQ, n, b).min(0).values
        v = s.q(s.Q, o, a); l = ((v - y) ** 2).mean(1).sum(); s.oq.zero_grad(); l.backward(); s.oq.step(); s.n += 1; M = dict(critic=float(l), q=float(v.mean()))
        if s.n % 2 == 1: p = torch.tanh(s.pi(o)); v = s.q(s.Q[:1], o, p)[0]; b = F.mse_loss(p, a); j = -s.alpha / v.abs().mean().detach() * v.mean() + b; s.op.zero_grad(); j.backward(); s.op.step(); s.soft(s.tQ, s.Q); s.soft(s.tpi, s.pi); M["policy"] = float(b)
        return M
    def act(s, o): return torch.tanh(s.pi(o))


class IQL(Algo):
    def __init__(s, D, lr=3e-4, expectile=0.7, beta=3.0, critics=2):
        super().__init__(D); s.pi = mlp(D.do, D.da); s.ls = nn.Parameter(torch.zeros(1, D.da)); s.Q = nn.ModuleList(mlp(D.do + D.da, 1) for _ in range(critics)); s.V = mlp(D.do, 1); s.tQ = copy.deepcopy(s.Q); s.op, s.oq = torch.optim.Adam([*s.pi.parameters(), s.ls], lr), torch.optim.Adam([*s.Q.parameters(), *s.V.parameters()], lr); s.e, s.b = expectile, beta
    def step(s, o, a, r, n, d):
        with torch.no_grad(): y = r + 0.99 * (1 - d) * s.V(n)[:, 0]; t = s.q(s.tQ, o, a).min(0).values
        v = s.q(s.Q, o, a); l = ((v - y) ** 2).mean(1).sum(); u = s.V(o)[:, 0]; g = t - u; w = (s.e - (g < 0).float()).abs(); lv = (w * g ** 2).mean(); s.oq.zero_grad(); (l + lv).backward(); s.oq.step()
        with torch.no_grad(): t = s.q(s.tQ, o, a).min(0).values; w = (s.b * (t - s.V(o)[:, 0])).exp().clamp(max=100.0)
        m = torch.tanh(s.pi(o)); ls = -5 + 7 * torch.sigmoid(s.ls); lp = (-0.5 * ((a - m) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(1); j = -(w * lp).mean(); s.op.zero_grad(); j.backward(); s.op.step(); s.soft(s.tQ, s.Q); return dict(critic=float(l), value=float(lv), policy=float(j), q=float(v.mean()), weight=float(w.mean()))
    def act(s, o): return torch.tanh(s.pi(o))


class CQL(Algo):
    """Settings of the project's training script, which uses n = 20 sampled actions and the penalty on all 256 states of a batch. To save time, sub = 64 computes the penalty on the first 64 states only; the batches are random, so its mean stays the same. (Fewer sampled actions would change the penalty, because the logarithm of the sum grows with n.) weight = 10 with alr = 0 is the fixed penalty of the library's own reproduction script for data of the quality medium."""
    def __init__(s, D, critics=2, n=10, thr=5.0, weight=1.0, sub=None, alr=1e-4):
        super().__init__(D); s.pi = mlp(D.do, 2 * D.da); s.Q = nn.ModuleList(mlp(D.do + D.da, 1) for _ in range(critics)); s.tQ = copy.deepcopy(s.Q); s.lt, s.la = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1)); s.op, s.oq, s.ot, s.oa = torch.optim.Adam(s.pi.parameters(), 1e-4), torch.optim.Adam(s.Q.parameters(), 3e-4), torch.optim.Adam([s.lt], 1e-4), torch.optim.Adam([s.la], alr); s.n, s.thr, s.w, s.sub = n, thr, weight, sub
    def dist(s, o): m, l = s.pi(o).chunk(2, -1); return m, l.clamp(-20, 2)
    def sample(s, o, n=None):
        m, l = s.dist(o)
        if n: m, l = m[:, None], l[:, None]
        e = torch.randn((len(o), n, s.da) if n else (len(o), s.da)); y = m + e * l.exp(); return torch.tanh(y), (-0.5 * e ** 2 - l - 0.5 * math.log(2 * math.pi) - 2 * (math.log(2) - y - F.softplus(-2 * y))).sum(-1)
    def many(s, Q, o, a):  # values of many actions per state: the state part of the first layer is computed once
        return torch.stack([m[4](F.relu(m[2](F.relu(F.linear(o, m[0].weight[:, :s.do], m[0].bias)[:, None] + F.linear(a, m[0].weight[:, s.do:])))))[..., 0] for m in Q])
    def step(s, o, a, r, n, d):
        with torch.no_grad(): y = r + 0.99 * (1 - d) * s.q(s.tQ, n, torch.tanh(s.dist(n)[0])).min(0).values; m = s.sub or len(o); a1, p1 = s.sample(o[:m], s.n); a2, p2 = s.sample(n[:m], s.n); a3 = torch.rand(m, s.n, s.da) * 2 - 1
        v = s.q(s.Q, o, a); td = ((v - y) ** 2).mean(1).sum(); z = s.many(s.Q, o[:m], torch.cat([a1, a2, a3], 1)) - torch.cat([p1, p2, torch.full_like(p1, s.da * math.log(0.5))], 1); c = s.w * ((torch.logsumexp(z, 2) - v[:, :m]).mean(1) - s.thr)
        la = -(s.la.exp().clamp(0, 1e6) * c.detach()).mean(); s.oa.zero_grad(); la.backward(); s.oa.step(); al = s.la.exp().clamp(0, 1e6); l = td + (al * c).sum(); s.oq.zero_grad(); l.backward(); s.oq.step()
        b, lp = s.sample(o); lt = -(s.lt.exp() * (lp.detach() - s.da)).mean(); s.ot.zero_grad(); lt.backward(); s.ot.step()
        for p in s.Q.parameters(): p.requires_grad_(False)
        j = (s.lt.exp().detach() * lp - s.q(s.Q, o, b).min(0).values).mean(); s.op.zero_grad(); j.backward(); s.op.step()
        for p in s.Q.parameters(): p.requires_grad_(True)
        s.soft(s.tQ, s.Q); return dict(critic=float(td), conservative=float(c.mean() / s.w + s.thr), policy=float(j), q=float(v.mean()), alpha=float(al))
    def act(s, o): return torch.tanh(s.dist(o)[0])


ALGOS = dict(bc=BC, td3bc=TD3BC, iql=IQL, cql=CQL)


def policy(algo, D):
    """The policy as plain NumPy, with the scaling of states and actions."""
    L = [(m.weight.detach().numpy().astype(np.float32), m.bias.detach().numpy().astype(np.float32)) for m in algo.pi if isinstance(m, nn.Linear)]; mu, sd, lo, hi, da = D.mu, D.sd, D.lo, D.hi, D.da
    def f(o):
        x = ((o - mu) / sd).astype(np.float32)
        for i, (w, b) in enumerate(L): x = w @ x + b; x = np.maximum(x, 0) if i < len(L) - 1 else x
        return np.clip((np.tanh(x[:da]) + 1) / 2 * (hi - lo) + lo, -1, 1)
    return f


def keep(algo, D, path): L = [m for m in algo.pi if isinstance(m, nn.Linear)]; np.savez(path, mu=D.mu, sd=D.sd, lo=D.lo, hi=D.hi, da=D.da, **{f"w{i}": m.weight.detach().numpy() for i, m in enumerate(L)}, **{f"b{i}": m.bias.detach().numpy() for i, m in enumerate(L)})


def rollout(f, name, n, seed):
    import gymnasium as gym
    e = gym.make(ENV[name]); R, L = [], []
    for k in range(n):
        o, _ = e.reset(seed=seed + k); t = 0.0; c = 0
        while True:
            o, r, d, u, _ = e.step(f(o)); t += float(r); c += 1
            if d or u: break
        R.append(t); L.append(c)
    return R, L


def run(name, algo, mode, seed, steps, every, episodes_eval=10, final=30, **kw):
    """Train once and write out/runs/<name>_<algo>_<mode>_<seed>.json"""
    tag = f"{name}_{algo}{''.join(f'-{k}{v}' for k, v in kw.items())}_{mode}_{seed}"; F_ = f"{H}/out/runs/{tag}.json"
    if os.path.exists(F_): return
    torch.manual_seed(seed); np.random.seed(seed); g = torch.Generator().manual_seed(seed); D = Data(episodes(name), mode); a = ALGOS[algo](D, **kw); T0 = time.time(); hist, cur = [], {}
    for s in range(1, steps + 1):
        for k, v in a.step(*D.batch(256, g)).items(): cur.setdefault(k, []).append(v)
        if s % 1000 == 0: hist.append(dict(step=s, **{k: float(np.mean(v)) for k, v in cur.items()})); cur = {}
        if s % every == 0:
            R, L = rollout(policy(a, D), name, final if s == steps else episodes_eval, 100000 * (seed + 1) + s // every * 100)
            if os.environ.get("POL"): os.makedirs(os.environ["POL"], exist_ok=True); keep(a, D, f"{os.environ['POL']}/{tag}_{s}.npz")               # every tested policy is kept for the second test of c5
            with torch.no_grad(): o, b = D.held[0][:20000], D.held[1][:20000]; e = float(((a.act(o) - b) ** 2).sum() / ((b - b.mean(0)) ** 2).sum())
            hist[-1].update(returns=R, lengths=L, held_unexplained=e); print(f"{tag} step {s} return {np.mean(R):.0f} (sd {np.std(R):.0f}) length {np.mean(L):.0f} | unexplained share of the held-out actions {e:.3f} | " + " ".join(f"{k} {v:.3g}" for k, v in hist[-1].items() if k in ("critic", "value", "policy", "q", "alpha", "conservative")) + f" | {time.time()-T0:.0f} s", flush=True)
            json.dump(dict(env=name, algo=algo, mode=mode, seed=seed, steps=s, options=kw, seconds=time.time() - T0, history=hist), open(F_[:-5] + ".part", "w"))  # the run so far
    json.dump(dict(env=name, algo=algo, mode=mode, seed=seed, steps=steps, options=kw, seconds=time.time() - T0, history=hist), open(F_, "w")); os.path.exists(F_[:-5] + ".part") and os.remove(F_[:-5] + ".part")


if __name__ == "__main__":
    n, al, mo, se, st, ev = sys.argv[1:7]; run(n, al, mo, int(se), int(st), int(ev), **{k: type(1.0)(v) if "." in v else int(v) for k, v in (x.split("=") for x in sys.argv[7:])})
