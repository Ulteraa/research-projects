#!/usr/bin/env python3
"""C6: how much of the critic loss comes from the ends of the episodes? With mixed pairs a fall comes at a state that does not announce it: the critic says V, the target is r, so the step adds about V^2 to the squared error.
Expected addition: p * V^2 for every critic, with p = share of the training rows that end with a fall and V = mean value at that time. The loss is a sum over the critics (as in the library).
Usage: c6_ends.py  -> out/c6_ends.json (compares with the IQL runs in out/runs)"""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from offline import episodes, Data
out = {}
for e in ("walker2d", "hopper"):
    E = episodes(e); p = {m: float(Data(E, m).train[4].mean()) for m in ("right", "library")}; out[e] = dict(share_of_falls=p, falls=sum(x["term"] and not x["trunc"] for x in E), episodes=len(E), runs={})
    for f in sorted(glob.glob(f"{H}/out/runs/{e}_iql*_[0-9]*.json")):
        r = json.load(open(f)); h = [x for x in r["history"] if "critic" in x]; k = os.path.basename(f)[:-5]; mode = "library" if "library" in k else "right"; n = int(r.get("critics", 8 if "8" in k else 2)) if isinstance(r, dict) else 2; q = np.array([x["q"] for x in h]); c = np.array([x["critic"] for x in h]); s = np.array([x["step"] for x in h]); g = q * n * p[mode] * q
        out[e]["runs"][k] = dict(steps=s.tolist(), critic=c.tolist(), q=q.tolist(), expected=g.tolist(), last_quarter=dict(critic=float(c[s > 0.75 * s.max()].mean()), expected=float(g[s > 0.75 * s.max()].mean()), relative_error=float((np.sqrt(c / n) / np.abs(q))[s > 0.75 * s.max()].mean()))); print(k, "falls", out[e]["falls"], "share %.2e" % p[mode], out[e]["runs"][k]["last_quarter"])
json.dump(out, open(f"{H}/out/c6_ends.json", "w"))
