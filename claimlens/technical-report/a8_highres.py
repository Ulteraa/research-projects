#!/usr/bin/env python3
"""A8: larger pictures. Compares three conditions for the same pairs of claims: the own figure with at most 2,560 cells (b1d_highres.py), the same figure with at most 640 cells (the re-test) and the caption alone. Usage: a8_highres.py <test_set.jsonl> <2B|4B|8B> <cells> [answers file]   -> out/a8_highres.json
Written before the answers for the larger pictures were there. Only the direction (the right wording gets the higher probability; 50 = chance) and the share of verdicts other than NEUTRAL can be compared, because the larger pictures were shown for the own figure only. Intervals: 95% percentile bootstrap over papers, 5,000 draws."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from cl_lib import triplets, questions
half = lambda x, y: 1.0 * (x > y) + 0.5 * (x == y); lg = np.log; Q = ("single_1", "single_2", "blind_12", "blind_21", "pair_12", "pair_21"); NAME = dict(D="direct", Dc="pair known", B="blind", P="both shown"); m, cells = sys.argv[2], int(sys.argv[3])
val = lambda r: np.exp(np.array(r["lp"])) if "lp" in r else np.maximum(np.array(r["p"], float), 5e-7)


def read(files): return {(r["id"], r["q"]): val(r) for f in files if os.path.exists(f) for r in map(json.loads, open(f)) if r["fig"] == "own"}


large = sys.argv[4] if len(sys.argv) > 4 else f"{H}/out/b1d_{m}_{cells}.jsonl"
S = dict(large=read([large]), normal=read([f"{H}/out/b1_{m}_full.jsonl", f"{H}/out/b1c_{m}_full.jsonl"]), caption=read([f"{H}/out/b1_{m}_caption.jsonl"])); T = [t for t in triplets(sys.argv[1]) if t["part"] != "dev" and all((t["id"], q) in D for D in S.values() for q in Q)]


def rows(D):                                                                                       # index 0 = the true claim
    U = {k: dict(direction=[], decided=[]) for k in NAME}
    for t in T:
        s = questions(t)[1]["first_is_true"]; o = [D[t["id"], q] for q in (("single_1", "single_2") if s else ("single_2", "single_1"))]
        def two(k): x, y = D[t["id"], k + "_12"], D[t["id"], k + "_21"][[1, 0, 2]]; return np.mean((x, y) if s else (x[[1, 0, 2]], y[[1, 0, 2]]), 0)
        U["D"]["direction"].append((half(o[0][0], o[0][1]) + half(o[1][1], o[1][0])) / 2); U["D"]["decided"].append(np.argmax(o[0]) != 2)
        h = np.array([lg(o[0][0]) + lg(o[1][1]), lg(o[0][1]) + lg(o[1][0]), lg(o[0][2]) + lg(o[1][2])])
        for k, p in dict(Dc=h, B=two("blind"), P=two("pair")).items(): U[k]["direction"].append(half(p[0], p[1])); U[k]["decided"].append(np.argmax(p) != 2)
    return {k: {a: np.array(b, float) for a, b in v.items()} for k, v in U.items()}


paper = np.array([t["paper"] for t in T]); G = [np.flatnonzero(paper == p) for p in np.unique(paper)]; g = np.random.default_rng(17); DR = [np.concatenate([G[j] for j in g.integers(0, len(G), len(G))]) for _ in range(5000)]; ci = lambda x: [float(100 * x.mean()), *map(float, np.percentile([100 * x[i].mean() for i in DR], [2.5, 97.5]))]
R = {k: rows(D) for k, D in S.items()}; out = dict(model=m, cells=cells, pairs=len(T), papers=len(G), figures=len({t["own"] for t in T}), systems={}); print(out)
shown = [json.loads(l).get("cells") for l in open(large)]; out["cells shown"] = [float(x) for x in np.percentile([x for x in shown if x], [0, 25, 50, 75, 100])] if any(shown) else None; print("cells really shown (0, 25, 50, 75, 100%):", out["cells shown"])
for k in NAME:
    r = {}
    for q in ("direction", "decided"):
        r[q] = {c: ci(R[c][k][q]) for c in S} | {f"{a} - {b}": ci(R[a][k][q] - R[b][k][q]) for a, b in (("large", "normal"), ("large", "caption"), ("normal", "caption"))}
    out["systems"][k] = r; print(f"  {NAME[k]:11s}", " | ".join(f"{q}: " + ", ".join(f"{c} {v[0]:.1f}" if " - " not in c else f"{c} {v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]" for c, v in r[q].items()) for q in r))
allk = {c: np.mean([R[c][k]["direction"] for k in ("Dc", "B", "P")], 0) for c in S}; out["mean of the three systems that know the pair"] = {c: ci(allk[c]) for c in S} | {f"{a} - {b}": ci(allk[a] - allk[b]) for a, b in (("large", "normal"), ("large", "caption"), ("normal", "caption"))}; print("  mean of the three systems that know the pair:", {c: [round(x, 1) for x in v] for c, v in out["mean of the three systems that know the pair"].items()})
if len(sys.argv) <= 4: json.dump(out, open(f"{H}/out/a8_highres.json", "w"), indent=1)
