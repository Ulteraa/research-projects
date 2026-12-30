#!/usr/bin/env python3
"""A5: how much of the direction can be guessed? Compares the choice between the two wordings with figure and caption, with the caption only (if that run exists) and with neither. Added after the 2B and 4B answers were known; the condition "text" itself was planned.
Usage: a5_text.py <test_set.jsonl> 2B 4B [8B]   (reads out/b1_*.jsonl, writes out/a5_text.json)"""
import collections, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from cl_lib import triplets, questions
T = [t for t in triplets(sys.argv[1]) if t["part"] != "dev"]; half = lambda a, b: 1.0 * (a > b) + 0.5 * (a == b); out = {}


def choices(m, cond):
    f = f"{H}/out/b1_{m}_{cond}.jsonl"
    if not os.path.exists(f): return None
    v = lambda r: np.exp(np.array(r["lp"])) if "lp" in r else np.maximum(np.array(r["p"], float), 5e-7); D = {(r["id"], r["fig"], r["q"]): v(r) for r in map(json.loads, open(f))}; F = "none" if cond == "text" else "own"; R = {}
    for t in T:
        s = questions(t)[1]["first_is_true"]
        for a in ("blind", "pair"):
            if (t["id"], F, a + "_12") not in D or (t["id"], F, a + "_21") not in D: continue
            x, y = D[(t["id"], F, a + "_12")], D[(t["id"], F, a + "_21")]; p1, p2 = (x[0] + y[1]) / 2, (x[1] + y[0]) / 2; R[t["id"], a] = half(p1, p2) if s else half(p2, p1)
    return R


for m in sys.argv[2:]:
    C = {c: choices(m, c) for c in ("full", "caption", "text")}; out[m] = {}
    for a in ("blind", "pair"):
        have = [c for c in C if C[c]]; ids = [t for t in T if all((t["id"], a) in C[c] for c in have)]; P = collections.defaultdict(list); [P[t["paper"]].append(i) for i, t in enumerate(ids)]; G = list(P.values()); X = {c: np.array([C[c][t["id"], a] for t in ids]) for c in have}; g = np.random.default_rng(5); draws = [np.concatenate([G[j] for j in g.integers(0, len(G), len(G))]) for _ in range(5000)]; ci = lambda x: [float(100 * x.mean()), *map(float, np.percentile([100 * x[i].mean() for i in draws], [2.5, 97.5]))]
        o = dict(pairs=len(ids), **{c: ci(X[c]) for c in have})
        for c in have[1:]: o[f"full-{c}"] = ci(X["full"] - X[c])
        if "caption" in have and "text" in have: o["caption-text"] = ci(X["caption"] - X["text"])
        if "text" in have: o["right_with_figure_given_wrong_without"] = float(100 * X["full"][X["text"] == 0].mean()); o["right_with_figure_given_right_without"] = float(100 * X["full"][X["text"] == 1].mean())
        out[m][a] = o; print(m, a, {k: ([round(x, 1) for x in v] if isinstance(v, list) else round(v, 1)) for k, v in o.items()})
json.dump(out, open(f"{H}/out/a5_text.json", "w"), indent=1)
