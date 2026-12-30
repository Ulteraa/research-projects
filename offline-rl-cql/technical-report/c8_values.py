#!/usr/bin/env python3
"""C8: are the predicted values possible? Discounted return (discount 0.99) from every recorded state until the end of its episode, against the mean value that the critics of every run give to the recorded pairs.
Usage: c8_values.py   -> out/c8_values.json      (first the data, then all files and unfinished logs in out/runs)"""
import glob, re
from offline import *
F_ = f"{H}/out/c8_values.json"; out = json.load(open(F_)) if os.path.exists(F_) else {}
for n in ("walker2d", "hopper"):
    if n in out: continue
    G, R = [], []
    for e in episodes(n):
        r = np.asarray(e["r"], float); g, v = 0.0, np.empty(len(r))
        for t in range(len(r) - 1, -1, -1): g = r[t] + 0.99 * g; v[t] = g
        G.append(v); R.append(r)
    G, R = np.concatenate(G), np.concatenate(R); out[n] = dict(mean=float(G.mean()), median=float(np.median(G)), largest=float(G.max()), largest_reward=float(R.max()), limit=float(R.max() / 0.01))
out["runs"] = {}
for f in sorted(glob.glob(f"{H}/out/runs/*.json")):
    h = [x for x in json.load(open(f))["history"] if "q" in x]; k = os.path.basename(f)[:-5]
    if h: b = out[k.split("_")[0]]["largest"]; out["runs"][k] = dict(last=h[-1]["q"], highest=max(x["q"] for x in h), critic_last=h[-1]["critic"], first_step_above_the_data=next((x["step"] for x in h if x["q"] > b), None), q=[round(x["q"], 1) for x in h], critic=[round(x["critic"], 2) for x in h])
json.dump(out, open(F_, "w"), indent=1)
for n in ("walker2d", "hopper"): print(n, {k: round(v, 1) for k, v in out[n].items()})
for k, r in out["runs"].items(): print(f"{k:34s} last q {r['last']:8.1f} highest {r['highest']:8.1f} critic {r['critic_last']:9.2f} above the best recorded state from step {r['first_step_above_the_data']}")
