#!/usr/bin/env python3
"""C2: what do simple checks of the data say? For the right pairs, the library's pairs and pairs with a known shift. Writes out/c2_audit.json
  returns   sum of the rewards of every episode (does not use the states)
  first     share of the episodes whose first state lies in the range of the simulator's reset (the noise of a reset is at most 0.005)
  action    share of the variance of the action that a small regression explains from the state, on episodes that were not used for the fit
  effect    how much better the change of the velocities is explained from state and action than from the state alone, on the same episodes
  lag       the test "action" with the state k rows earlier, k = -30 ... 30; good pairs have their peak at 0
  replay    the simulator is set to the stored state, gets the stored action, and its answer is compared with the stored next state"""
from offline import *
import gymnasium as gym
rng = np.random.default_rng(0); out = {}


def explained(X, Y, tr, te):  # regression on the numbers and their squares, held-out share of explained variance
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = lambda i: np.c_[(X[i] - mu) / sd, ((X[i] - mu) / sd) ** 2, np.ones(len(i))]; A = Z(tr); m = Y[tr].mean(0); w = np.linalg.solve(A.T @ A + 1e-2 * len(tr) * 1e-3 * np.eye(A.shape[1]), A.T @ (Y[tr] - m)); r = Y[te] - m - Z(te) @ w; return float(1 - (r ** 2).sum() / ((Y[te] - m) ** 2).sum())


def split(I, n=150000): k = I >= 0.9 * (I.max() + 1); a, b = np.flatnonzero(~k), np.flatnonzero(k); return rng.choice(a, min(n, len(a)), replace=False), rng.choice(b, min(n // 3, len(b)), replace=False)


for name in ("walker2d", "hopper"):
    E = episodes(name); nq = {"walker2d": 8, "hopper": 5}[name]; res = {}; env = gym.make(ENV[name]); u = env.unwrapped; q0 = u.init_qpos[1:]; res["mean return"] = float(np.mean([e["r"].sum() for e in E])); res["sd return"] = float(np.std([e["r"].sum() for e in E])); res["lengths"] = [int(np.min([len(e["a"]) for e in E])), float(np.mean([len(e["a"]) for e in E]))]; res["cut by time"] = int(sum(e["trunc"] for e in E))
    ends = np.cumsum([len(e["a"]) for e in E]); O = np.concatenate([e["o"] for e in E]); A = np.concatenate([e["a"] for e in E]); res["rows"] = [len(O), len(A)]
    for mode in ("right", "library", "shift1", "shift2", "shift5", "shift10", "shift20"):
        t0 = time.time(); S, a, R, N, D, I = pairs(E, mode); f = np.r_[0, np.flatnonzero(np.diff(I)) + 1]; near = (np.abs(S[f, :nq] - q0).max(1) <= 0.0051) & (np.abs(S[f, nq:]).max(1) <= 0.0051); tr, te = split(I); dv = (N - S)[:, nq:]; x, y = explained(S, dv, tr, te), explained(np.c_[S, a], dv, tr, te)
        res[mode] = dict(first=float(near.mean()), action=explained(S, a, tr, te), change_state=x, change_both=y, effect=(y - x) / max(1 - x, 1e-9), finite=bool(np.isfinite(S).all() and np.isfinite(a).all()), rows=len(S), seconds=time.time() - t0); print(name, mode, {k: round(v, 4) if isinstance(v, float) else v for k, v in res[mode].items()}, flush=True)
    for mode in ("right", "library"):  # lag scan inside the episodes as this mode sees them
        L = []; row = 0; B = []
        for i, e in enumerate(E): T = len(e["a"]); B.append((O[row:row + T] if mode == "library" else e["o"][:T], e["a"], i)); row += T
        for k in range(-30, 31, 1):
            if abs(k) > 10 and k % 5: continue
            s, a, I = (np.concatenate(z) for z in zip(*[(b[0][max(0, -k):len(b[0]) - max(0, k)], b[1][max(0, k):len(b[1]) - max(0, -k)], np.full(len(b[1]) - abs(k), b[2])) for b in B if len(b[1]) > 100])); L.append((k, explained(s, a, *split(I, 60000))))
        res[mode]["lag"] = L; print(name, mode, "lag scan", [(k, round(v, 2)) for k, v in L], flush=True)
    t0 = time.time()
    for mode in ("right", "library", "shift1"):
        S, a, R, N, D, I = pairs(E, mode); d = []; ok = np.flatnonzero((np.abs(S[:, nq:]).max(1) < 9.99) & (np.abs(N[:, nq:]).max(1) < 9.99) & (D == 0)); env.reset(seed=0)
        for i in rng.choice(ok, 2000, replace=False): u.set_state(np.r_[0.0, S[i, :nq]], S[i, nq:]); o = u.step(a[i])[0]; d.append(np.abs(o - N[i]).max())
        d = np.array(d); res[mode]["replay"] = dict(median=float(np.median(d)), below_0001=float((d < 1e-3).mean()), below_001=float((d < 1e-2).mean()), below_01=float((d < 0.1).mean())); print(name, mode, "replay", res[mode]["replay"], round(time.time() - t0, 1), "s", flush=True)
    out[name] = res; json.dump(out, open(f"{H}/out/c2_audit.json", "w"), indent=1)
