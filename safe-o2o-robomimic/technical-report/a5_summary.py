#!/usr/bin/env python3
"""A5: the analysis of the plan (out/plan.txt). Differences of success rates on the same starts; 95% interval from a bootstrap that draws training seeds and start states (10,000 draws). Usage: a5_summary.py   -> out/a5_summary.json and ../tables/*.tex"""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); B = 10000; T = f"{H}/../tables"; os.makedirs(T, exist_ok=True)
R = {}
for f in sorted(glob.glob(f"{H}/out/a2/*.json")): d = json.load(open(f)); R.setdefault(d["setting"], {})[d["seed"]] = d
S = lambda setting, v: [np.array(R[setting][s]["play"][v]["success"], float) for s in sorted(R[setting]) if v in R[setting][s]["play"]]


def boot(rows):
    """rows: one array per seed (values per start; a difference or a success). Mean and 95% interval over seeds and starts."""
    g = np.random.default_rng(0); k = len(rows); n = min(len(r) for r in rows); X = np.stack([r[:n] for r in rows]); a = g.integers(0, k, (B, k)); m = np.concatenate([X[a[i:i + 1000, :, None], g.integers(0, n, (len(a[i:i + 1000]), k, n))].mean((1, 2)) for i in range(0, B, 1000)])          # new seeds, and new starts for every drawn seed
    return dict(mean=float(X.mean()), low=float(np.quantile(m, .025)), high=float(np.quantile(m, .975)), seeds=k, starts=n, per_seed=[float(r.mean()) for r in X])


def diff(setting, a, b):
    A, C = S(setting, a), S(setting, b); D = [x[:min(len(x), len(y))] - y[:min(len(x), len(y))] for x, y in zip(A, C)]; r = boot(D); q = np.concatenate(D); r.update(only_a=float((q > 0).mean()), only_b=float((q < 0).mean()), sd_unpaired=float(np.sqrt(np.mean([x.var() + y.var() for x, y in zip(A, C)]))), sd_paired=float(q.std())); return r


out = dict(levels={}, differences={}, info={})
for k in R: out["levels"][k] = {v: boot(S(k, v)) for v in next(iter(R[k].values()))["play"]}
P = {"state": [("rec", "bc40"), ("rec", "rec0"), ("rec", "rec-"), ("rec-", "bc40"), ("rec0", "bc40"), ("mid", "bc40"), ("mid-", "bc40"), ("mid", "mid-"), ("far", "bc40"), ("far-", "bc40"), ("bc320", "bc40"), ("bc160", "bc40"), ("bc80", "bc40"), ("bc10", "bc40"), ("bc20", "bc40")] + [(f"{a}{l}", b) for l in ("0.1", "0.3") for a, b in (("up", "bc40"), ("down", "bc40"), ("rnd", "bc40"))] + [(f"up{l}", f"down{l}") for l in ("0.1", "0.3")] + [(f"up{l}", f"rnd{l}") for l in ("0.1", "0.3")],
     "image": [("rec", "bc40"), ("rec", "rec-"), ("bc40|upright", "bc40"), ("bc40|black", "bc40"), ("rec|upright", "rec"), ("rec|upright", "bc40|upright"), ("bc40|black", "bc40|upright")], "imgnoobj": [("bc40|upright", "bc40"), ("bc40|black", "bc40"), ("bc40|upright", "bc40|black")]}
for k, L in P.items():
    if k in R: out["differences"][k] = {f"{a} - {b}": diff(k, a, b) for a, b in L if S(k, a) and S(k, b)}
for k in R:                                                              # sizes: step, gradient, disagreement
    V = [R[k][s]["info"] for s in sorted(R[k])]
    for v in ("rec", "rec-", "rec0", "mid", "mid-", "far", "far-"):
        if V and v in V[0]: out["info"].setdefault(k, {})[v] = {q: [float(np.mean([x[v][q] for x in V])), float(np.min([x[v][q] for x in V])), float(np.max([x[v][q] for x in V]))] for q in ("moved_mean", "moved_p95", "gradient_mean", "wanted_mean", "cosine_to_wanted", "std_mean", "std_max", "over_std", "over_dist", "q_min", "q_max", "error_to_demo_bc", "error_to_demo_actor", "largest_weight_change")}
q = out["differences"]["state"]["rec - bc40"]; m, d = q["only_a"] + q["only_b"], 0.08                      # starts that show a difference of eight points with 80% power at the 5% level: pairs (Connor 1987) and separate episodes (Fisher's test without correction, 0.68 against 0.76)
out["pairs"] = dict(discordant=m, needed=float((1.95996 * m ** 0.5 + 0.84162 * (m - d * d) ** 0.5) ** 2 / d ** 2), separate=float((1.95996 * (2 * 0.72 * 0.28) ** 0.5 + 0.84162 * (0.68 * 0.32 + 0.76 * 0.24) ** 0.5) ** 2 / d ** 2)); print("pairs", out["pairs"])
C = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/a4/*.json"))]; can = {}
for e in ("40", "160", "500"):
    Q = [c["play"][e] for c in C if e in c["play"]]
    if Q: can[e] = dict(runs=len(Q), success400=boot([np.array(q["success"], float) for q in Q]), success150=boot([(np.array(q["success"]) == 1) * (np.array(q["steps"]) <= 150) * 1.0 for q in Q]), grasped=boot([(np.array(q["stage"])[:, 1] > 0) * 1.0 for q in Q]), median_steps=float(np.median(np.concatenate([np.array(q["steps"])[np.array(q["success"]) == 1] for q in Q]))) if any(sum(q["success"]) for q in Q) else None)
for a, b in (("160", "40"), ("500", "40")):                                   # longer cloning on Can, on the same starts
    Q = [(np.array(c["play"][a]["success"], float), np.array(c["play"][b]["success"], float)) for c in C if a in c["play"] and b in c["play"]]
    if Q: q = np.concatenate([x - y for x, y in Q]); can[a].update(minus=b, difference=boot([x - y for x, y in Q]), won=int((q > 0).sum()), lost=int((q < 0).sum()), pairs=len(q)); print("can", a, "-", b, can[a]["difference"], "won", can[a]["won"], "lost", can[a]["lost"], "of", len(q))
out["can"] = can; json.dump(out, open(f"{H}/out/a5_summary.json", "w"), indent=1)
pc = lambda r, s="": f"{100 * r['mean']:{s}.1f} [{100 * r['low']:{s}.1f}, {100 * r['high']:{s}.1f}]"
for k in out["levels"]:
    print("==", k, "seeds", sorted(R[k]));  [print(f"  {v:16s} {pc(r)}  per seed {[round(100 * x) for x in r['per_seed']]}") for v, r in out["levels"][k].items()]
    for v, r in out["differences"].get(k, {}).items(): print(f"  {v:28s} {pc(r, '+')}  per seed {[round(100 * x, 1) for x in r['per_seed']]} only a {100 * r['only_a']:.1f}% only b {100 * r['only_b']:.1f}%")
    for v, r in out["info"].get(k, {}).items(): print("  ", v, {q: [float(f"{y:.3g}") for y in x] for q, x in r.items()})
for e, r in can.items(): print("can", e, r["runs"], "runs | 400:", pc(r["success400"]), "| 150:", pc(r["success150"]), "| grasped:", pc(r["grasped"]), "median steps", r["median_steps"])
