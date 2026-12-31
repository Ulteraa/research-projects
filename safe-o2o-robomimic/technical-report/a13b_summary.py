#!/usr/bin/env python3
"""A13b: summary of a13_stored.py. Usage: a13b_summary.py      -> out/a13_stored.json
Success of the stored networks with 95% intervals (Wilson for a single policy; bootstrap over the starts for differences on the same starts), step of the actor, disagreement of the critics, and the values of the recorded critic on Can against the steps that are left until success, next to the law of the report."""
import glob, json, os
from math import exp, lgamma, log, sqrt
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(0); R = {}
for f in sorted(glob.glob(f"{H}/out/a13/*_*_*_*.json")):
    if "values" in f: continue
    d = json.load(open(f)); R.setdefault((d["task"], d["policy"], d["pictures"]), []).append(d)


def wilson(k, n, z=1.959964): p, a = k / n, 1 + z * z / n; m, w = (p + z * z / (2 * n)) / a, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / a; return [max(0.0, m - w), min(1.0, m + w)]
def pull(k, q): return [x for d in sorted(R[k], key=lambda d: d["first"]) for x in d["play"][q]]
def tail(n, m, p=0.005): return 1 - sum(exp(lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) + j * log(p) + (n - j) * log(1 - p)) for j in range(m))


out = dict(levels={}, differences={}, actor={}, values={}); win = {}
for k in R:
    s, t, g = (np.array(pull(k, q)) for q in ("success", "steps", "stage")); name = " ".join(k); win[k] = s; short = (s == 1) & (t <= 150); lim = {"can": [("400", s == 1), ("150", short)], "lift": [("100", s == 1)]}[k[0]]
    out["levels"][name] = dict(starts=len(s), **{f"success{q}": int(v.sum()) for q, v in lim}, **{f"interval{q}": wilson(int(v.sum()), len(v)) for q, v in lim}, **({"grasped": int((g[:, 1] > 0).sum())} if k[0] == "can" else {}))
    m, d, r, l = (np.concatenate([np.array(x) for x in pull(k, q)]) for q in ("moved", "std", "gradient", "length")); out["actor"][name] = dict(states=len(m), step_mean=float(m.mean()), step_p99=float(np.quantile(m, .99)), step_max=float(m.max()), action_length=float(l.mean()), disagreement_mean=float(d.mean()), disagreement_max=float(d.max()), gradient_mean=float(r.mean()), over_step=float((m > .5).mean()), over_disagreement=float((d > .5).mean()))
for t, a, b in (("can", ("bc", "upright"), ("bc", "evaluator")), ("can", ("bc", "black"), ("bc", "upright")), ("can", ("actor", "upright"), ("bc", "upright")), ("can", ("actor", "evaluator"), ("bc", "evaluator")), ("lift", ("bc", "upright"), ("bc", "evaluator")), ("lift", ("bc", "black"), ("bc", "upright")), ("lift", ("actor", "evaluator"), ("bc", "evaluator")), ("lift", ("actor", "upright"), ("bc", "upright"))):
    if (t, *a) in win and (t, *b) in win: x, y = win[(t, *a)], win[(t, *b)]; n = min(len(x), len(y)); d = x[:n] - y[:n]; q = np.quantile(rng.choice(d, (20000, n)).mean(1), (.025, .975)); out["differences"][f"{t}: {' '.join(a)} - {' '.join(b)}"] = dict(starts=n, mean=float(d.mean()), low=float(q[0]), high=float(q[1]), only_a=int((d > 0).sum()), only_b=int((d < 0).sum()))
# the recorded critic on Can: 23,207 transitions in batches of 64, 10 epochs; steps until success k = 0 in the state in which the last action was played
V = {}; n = 23207 // 64 * 10; E = [e for f in glob.glob(f"{H}/out/a13/values_*.json") for e in json.load(open(f))["episodes"] if e["success"]]
for e in E:
    for k, v in enumerate(e["value"][::-1]): V.setdefault(k, []).append(v)
out["values"] = dict(critic_steps=n, front=n * 0.005, episodes=len(E), table=[dict(left=k, states=len(V[k]), critic=float(np.mean(V[k])), low=float(np.quantile(V[k], .1)), high=float(np.quantile(V[k], .9)), law=0.99 ** k * max(0.0, tail(n, k)), right=0.99 ** k) for k in range(0, 101)])
json.dump(out, open(f"{H}/out/a13_stored.json", "w"), indent=1)
if __name__ == "__main__":
    for q in ("levels", "differences", "actor"): [print(k, {a: (np.round(b, 3).tolist() if isinstance(b, (list, float)) else b) for a, b in v.items()}) for k, v in out[q].items()]
    v = out["values"]; print("critic steps", v["critic_steps"], "front %.1f" % v["front"], "episodes", v["episodes"]); [print("  left %3d  critic %.2f (%.2f to %.2f)  law %.2f  right %.2f" % tuple(r[q] for q in ("left", "critic", "low", "high", "law", "right"))) for r in v["table"][::5]]
