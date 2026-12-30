#!/usr/bin/env python3
"""A7: summary of the two added tests (A6, plan in out/plan_after.txt). Same bootstrap as A5: 10,000 draws of training seeds and start states. All comparisons use the same start states.
Usage: a7_after_summary.py   -> out/a7_after.json"""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); B = 10000; load = lambda p: {json.load(open(f))["seed"]: json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/{p}"))}


def boot(rows):
    g = np.random.default_rng(0); k = len(rows); n = min(len(r) for r in rows); X = np.stack([r[:n] for r in rows]); a = g.integers(0, k, (B, k)); m = np.empty(B)
    for i in range(B): m[i] = X[a[i]][np.arange(k)[:, None], g.integers(0, n, (k, n))].mean()
    return dict(mean=float(X.mean()), low=float(np.quantile(m, .025)), high=float(np.quantile(m, .975)), seeds=k, starts=n, per_seed=[float(r.mean()) for r in X])


def show(n, r, s=""): print(f"  {n:26s} {100*r['mean']:{s}.1f} [{100*r['low']:{s}.1f}, {100*r['high']:{s}.1f}]  per seed {[round(100*x, 1) for x in r['per_seed']]}  ({r['starts']} starts)")


if __name__ == "__main__":
    out = {}; D, S = load("a6/direction_*.json"), load("a2/state_*.json"); K = [s for s in D if s in S]
    if K:
        print("direction, seeds", K); L = out["direction"] = dict(seeds=K, levels={}, differences={}, info={})
        get = lambda s, v: np.array((D[s]["play"].get(v) or S[s]["play"][v])["success"][:100], float)
        for v in ("bc40", "rnd0.1", "const0.1", "down0.1", "up0.1", "mean-0.1", "mean+0.1", "rnd0.3", "const0.3", "down0.3", "up0.3"): L["levels"][v] = boot([get(s, v) for s in K]); show(v, L["levels"][v])
        for a, b in (("const0.1", "rnd0.1"), ("up0.1", "const0.1"), ("mean+0.1", "up0.1"), ("mean-0.1", "mean+0.1"), ("down0.1", "up0.1"), ("rnd0.1", "bc40"), ("const0.1", "bc40"), ("up0.1", "bc40")): L["differences"][f"{a} - {b}"] = r = boot([get(s, a) - get(s, b) for s in K]); show(f"{a} - {b}", r, "+")
        for q in ("length_of_mean_unit_gradient", "cosine_next_step", "share_hand", "share_rotation", "share_gripper", "gradient_mean"): L["info"][q] = [D[s]["info"][q] for s in K]; print("  ", q, np.round(L["info"][q], 3))
        for q in ("mean_direction", "first20_mean"): L["info"][q] = [D[s]["info"][q] for s in K]; print("  ", q, "\n", np.round(L["info"][q], 2))
    for task, base, key in (("lift", S, "bc"), ("can", load("a4/can_*.json"), "")):
        I = load(f"a6/inputs_{task}_*.json"); K = [s for s in I if s in base]
        if not K: continue
        n = len(next(iter(I.values()))["play"]["40"]["success"]); print(f"fewer inputs, {task}, seeds", K); L = out[f"inputs_{task}"] = dict(seeds=K, levels={}, differences={})
        for e in ("40", "160"):
            if any(e not in I[s]["play"] or key + e not in base[s]["play"] for s in K): continue
            a, b = [np.array(I[s]["play"][e]["success"], float) for s in K], [np.array(base[s]["play"][key + e]["success"][:n], float) for s in K]
            L["levels"][f"few{e}"], L["levels"][f"all{e}"], L["differences"][e] = boot(a), boot(b), boot([x - y for x, y in zip(a, b)]); show(f"without joints, {e} ep.", L["levels"][f"few{e}"]); show(f"all inputs, {e} ep.", L["levels"][f"all{e}"]); show(f"difference, {e} ep.", L["differences"][e], "+")
            if task == "can":                                              # the same with the limit of the project (150 steps instead of 400)
                quick = lambda q: np.array([(x == 1) and (t <= 150) for x, t in zip(q["success"][:n], q["steps"][:n])], float); L["levels"][f"few{e}:150"], L["levels"][f"all{e}:150"] = boot([quick(I[s]["play"][e]) for s in K]), boot([quick(base[s]["play"][key + e]) for s in K]); [show(f"{k}, {e} ep., 150 steps", L["levels"][f"{k}{e}:150"]) for k in ("few", "all")]
    json.dump(out, open(f"{H}/out/a7_after.json", "w"), indent=1)
