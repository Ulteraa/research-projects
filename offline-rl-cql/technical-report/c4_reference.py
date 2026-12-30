#!/usr/bin/env python3
"""C4: reference returns in the simulator: constant mean action, no action, random actions; the returns of the data; and the score of D4RL. Writes out/c4_reference.json"""
from offline import *
import gymnasium as gym
D4RL = dict(walker2d=(1.629008, 4592.3), hopper=(-20.272305, 3234.3)); out = {}                 # reference returns of D4RL (random and expert policy)
for name in ("walker2d", "hopper"):
    E = episodes(name); A = np.concatenate([e["a"] for e in E]); m = A.mean(0); da = len(m); rng = np.random.default_rng(0); r = {}
    for k, f in (("mean action", lambda o: m), ("no action", lambda o: np.zeros(da)), ("random action", lambda o: rng.uniform(-1, 1, da))): R, L = rollout(f, name, 100, 5000); r[k] = dict(mean=float(np.mean(R)), sd=float(np.std(R)), length=float(np.mean(L)))
    G = np.array([e["r"].sum() for e in E]); T = np.array([len(e["a"]) for e in E]); lo, hi = D4RL[name]; r["data"] = dict(mean=float(G.mean()), sd=float(G.std()), median=float(np.median(G)), best=float(G.max()), length=float(T.mean()), full=int((T == 1000).sum()), episodes=len(G), score=float(100 * (G.mean() - lo) / (hi - lo)), best_score=float(100 * (G.max() - lo) / (hi - lo))); r["action sd"] = A.std(0).tolist(); r["action mean"] = m.tolist(); out[name] = r; print(name, json.dumps(r, indent=0)[:1500])
json.dump(out, open(f"{H}/out/c4_reference.json", "w"), indent=1)
