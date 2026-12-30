#!/usr/bin/env python3
"""A7: what the figure adds to its caption. Compares the re-test with figure and caption ("full") with the caption-only control, for the triplets that are complete in both. Usage: a7_caption.py <test_set.jsonl> 2B 4B [8B]   (writes out/a7_caption.json)
The caption-only runs were planned as a control (out/b_plan_frozen.txt); this comparison was written after the caption-only answers of the 4B model were known. Intervals: 95% percentile bootstrap over papers, 5,000 draws (1,500 for the areas).
direction   the right wording gets the higher probability          relevance   area under the ROC curve, own against other figure (or caption), score 1 - p(NEUTRAL)          accuracy   over the three verdicts"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from cl_lib import triplets, questions
ALL = [t for t in triplets(sys.argv[1]) if t["part"] != "dev"]; half = lambda x, y: 1.0 * (x > y) + 0.5 * (x == y); lg = np.log; NAME = dict(D="direct", Dc="pair known", B="blind", P="both shown")
val = lambda r: np.exp(np.array(r["lp"])) if "lp" in r else np.maximum(np.array(r["p"], float), 5e-7)


def answers(m, cond):
    D = {}
    for f in (f"b1_{m}_{cond}.jsonl", f"b1c_{m}_{cond}.jsonl"):
        if os.path.exists(f"{H}/out/{f}"): D.update({(r["id"], r["fig"], r["q"]): val(r) for r in map(json.loads, open(f"{H}/out/{f}"))})
    return D


def complete(D, t): return all((t["id"], f, q) in D for f in ("own", "other") for q in ("single_1", "single_2", "blind_12", "blind_21", "pair_12", "pair_21"))


def measures(D, T):          # as in b2_analyse.py and a6_checks.py; index 0 = true claim
    U = {k: dict(pol=[], acc=[], own=[], oth=[], pick=[]) for k in NAME}
    for t in T:
        s = questions(t)[1]["first_is_true"]; single = {f: [D[t["id"], f, q] for q in (("single_1", "single_2") if s else ("single_2", "single_1"))] for f in ("own", "other")}; o = single["own"]; x = single["other"][0]
        def J(x): h = np.array([lg(x[0][0]) + lg(x[1][1]), lg(x[0][1]) + lg(x[1][0]), lg(x[0][2]) + lg(x[1][2])]); h = np.exp(h - h.max()); return h / h.sum()
        def two(f, k): x, y = D[t["id"], f, k + "_12"], D[t["id"], f, k + "_21"][[1, 0, 2]]; return np.mean((x, y) if s else (x[[1, 0, 2]], y[[1, 0, 2]]), 0)
        for k, (p, q) in dict(Dc=[J(single[f]) for f in ("own", "other")], B=[two(f, "blind") for f in ("own", "other")], P=[two(f, "pair") for f in ("own", "other")]).items(): u = U[k]; u["pol"].append(half(p[0], p[1])); u["acc"].append((2 * (np.argmax(p) == 0) + (np.argmax(q) == 2)) / 3); u["own"].append(1 - p[2]); u["oth"].append(1 - q[2]); u["pick"].append(p[0] > p[1])
        u = U["D"]; u["pol"].append((half(o[0][0], o[0][1]) + half(o[1][1], o[1][0])) / 2); u["acc"].append((1.0 * (np.argmax(o[0]) == 0) + (np.argmax(o[1]) == 1) + (np.argmax(x) == 2)) / 3); u["own"].append(1 - o[0][2]); u["oth"].append(1 - x[2]); u["pick"].append(o[0][0] > o[0][1])
    return {k: {a: np.array(b, float) for a, b in v.items()} for k, v in U.items()}


auc = lambda p, q: float((np.sign(p[:, None] - q[None]) * 0.5 + 0.5).mean()); out = {}
for m in sys.argv[2:]:
    F, C = answers(m, "full"), answers(m, "caption"); T = [t for t in ALL if complete(F, t) and complete(C, t)]
    if len(T) < 40: print(m, "only", len(T), "complete triplets"); continue
    paper = np.array([t["paper"] for t in T]); G = [np.flatnonzero(paper == p) for p in np.unique(paper)]; g = np.random.default_rng(13); DR = [np.concatenate([G[j] for j in g.integers(0, len(G), len(G))]) for _ in range(5000)]; A, B = measures(F, T), measures(C, T); out[m] = dict(triplets=len(T), papers=len(G), systems={})
    ci = lambda x: [float(100 * x.mean()), *map(float, np.percentile([100 * x[i].mean() for i in DR], [2.5, 97.5]))]; print(f"== {m}: {len(T)} triplets, {len(G)} papers")
    for k in NAME:
        a, b = A[k], B[k]; r = {}
        for q, n in (("pol", "direction"), ("acc", "accuracy")): r[n] = dict(full=ci(a[q]), caption=ci(b[q]), difference=ci(a[q] - b[q]))
        R = lambda i: 100 * (auc(a["own"][i], a["oth"][i]) - auc(b["own"][i], b["oth"][i])); e = np.arange(len(T)); r["relevance"] = dict(full=100 * auc(a["own"], a["oth"]), caption=100 * auc(b["own"], b["oth"]), difference=[R(e), *map(float, np.percentile([R(i) for i in DR[:1500]], [2.5, 97.5]))]); r["other direction with the figure"] = float(100 * (a["pick"] != b["pick"]).mean()); out[m]["systems"][k] = r
        print(f"  {NAME[k]:11s}", " | ".join(f"{n} {r[n]['full'][0] if isinstance(r[n]['full'], list) else r[n]['full']:.1f} with, {r[n]['caption'][0] if isinstance(r[n]['caption'], list) else r[n]['caption']:.1f} without, {r[n]['difference'][0]:+.1f} [{r[n]['difference'][1]:.1f}, {r[n]['difference'][2]:.1f}]" for n in ("direction", "relevance", "accuracy")), f"| other choice {r['other direction with the figure']:.1f}%")
json.dump(out, open(f"{H}/out/a7_caption.json", "w"), indent=1)
