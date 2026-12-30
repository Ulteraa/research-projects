#!/usr/bin/env python3
"""C2b: lag scan of both tests of c2_audit.py. Action t is joined with the state k steps earlier (k < 0: later) inside the episodes as the right data and the library's data contain them. Writes out/c2b_lag.json
  action  share of the variance of the action that the state explains        effect  how much of the change of the velocities, which the state alone does not explain, the action explains"""
from offline import *
rng = np.random.default_rng(0); out = {}; K = [k for k in range(-30, 31) if abs(k) <= 6 or k % 5 == 0]


def explained(X, Y, tr, te):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = lambda i: np.c_[(X[i] - mu) / sd, ((X[i] - mu) / sd) ** 2, np.ones(len(i))]; A = Z(tr); m = Y[tr].mean(0); w = np.linalg.solve(A.T @ A + 1e-5 * len(tr) * np.eye(A.shape[1]), A.T @ (Y[tr] - m)); r = Y[te] - m - Z(te) @ w; return float(1 - (r ** 2).sum() / ((Y[te] - m) ** 2).sum())


for name, nq in (("walker2d", 8), ("hopper", 5)):
    E = episodes(name); O = np.concatenate([e["o"] for e in E]); out[name] = {}
    for mode in ("right", "library"):
        row, S, A, I = 0, [], [], []
        for i, e in enumerate(E): T = len(e["a"]); S.append(O[row:row + T] if mode == "library" else e["o"][:T]); A.append(e["a"]); row += T
        R = []
        for k in K:
            s, d, a, g = [], [], [], []
            for i, (x, y) in enumerate(zip(S, A)):
                if len(y) < 100: continue
                t = np.arange(max(0, k), min(len(y), len(y) - 1 + k)); s.append(x[t - k]); d.append((x[t - k + 1] - x[t - k])[:, nq:]); a.append(y[t]); g.append(np.full(len(t), i))
            s, d, a, g = map(np.concatenate, (s, d, a, g)); h = g >= 0.9 * len(E); tr = rng.choice(np.flatnonzero(~h), 100000, replace=False); te = rng.choice(np.flatnonzero(h), 30000, replace=False); u, v = explained(s, d, tr, te), explained(np.c_[s, a], d, tr, te); R.append((k, explained(s, a, tr, te), (v - u) / (1 - u)))
        out[name][mode] = R; print(name, mode, [(k, round(x, 3), round(y, 3)) for k, x, y in R], flush=True)
json.dump(out, open(f"{H}/out/c2b_lag.json", "w"))
