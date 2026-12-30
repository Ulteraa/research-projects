#!/usr/bin/env python3
"""A10: which part of the prompt matters (answers of b1f_prompt.py, with `word` and the recorded verdicts of b1e_form.jsonl and the direct judge of the re-test on the same 300 examples). Written before any answer of b1f_prompt.py was looked at. Writes out/a10_prompt.json. Usage: a10_prompt.py <test_set.jsonl>
2 x 2: text of the instructions (project, short) x place of the claim (before or after the caption); one word, no ABSTAIN. ABSTAIN is read as NEUTRAL where it was offered (`word`, recorded run). 95% percentile intervals over papers."""
import collections, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from cl_lib import triplets, questions
L = ("SUPPORT", "CONTRADICT", "NEUTRAL"); A = collections.defaultdict(dict); M, LP = {}, {}; soft = lambda a: "NEUTRAL" if a == "ABSTAIN" else a
for r in map(json.loads, open(f"{H}/out/b1e_form.jsonl")):
    M[r["id"]] = (r["base"], r["truth"], r["paper"]); A["recorded"][r["id"]] = soft(r["recorded"])
    if r["q"] == "word": A["word"][r["id"]] = soft(max(r["lp"], key=r["lp"].get))
for r in map(json.loads, open(f"{H}/out/b1f_prompt.jsonl")):
    if r["q"] == "short_caption_first": LP[r["id"]] = r["lp"]                       # ten questions of the re-test, asked again
    else: A[r["q"]][r["id"]] = max(L, key=lambda n: r["lp"][n])
Q = {(r["id"], r["fig"], r["q"]): r["lp"] for r in map(json.loads, open(f"{H}/out/b1_8B_full.jsonl"))}; key = {(b, t): i for i, (b, t, _) in M.items()}; again = []
for t in triplets(sys.argv[1]):
    if t["part"] != "held-out": continue
    one = questions(t)[1]["first_is_true"]
    for l, f, q in (("SUPPORT", "own", "single_1" if one else "single_2"), ("CONTRADICT", "own", "single_2" if one else "single_1"), ("NEUTRAL", "other", "single_1" if one else "single_2")):
        i, lp = key[t["id"], l], Q[t["id"], f, q]; A["short_caption_first"][i] = L[int(np.argmax(lp))]
        if i in LP: again.append((L[int(np.argmax(lp))] == max(L, key=lambda n: LP[i][n]), max(abs(np.exp(LP[i][n]) - np.exp(x)) for n, x in zip(L, lp))))
ids = sorted(i for i in M if all(i in A[k] for k in A)); print(len(ids), "examples with all answers"); papers = sorted({M[i][2] for i in ids}); G = [np.array([j for j, i in enumerate(ids) if M[i][2] == p]) for p in papers]
rng = np.random.default_rng(4); DR = [np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(10000)]; truth = np.array([M[i][1] for i in ids]); base = np.array([M[i][0] for i in ids]); own = truth != "NEUTRAL"
ci = lambda x, w=None: [round(100 * float(v), 1) for v in ((x.mean(), *np.percentile([x[i].mean() for i in DR], [2.5, 97.5])) if w is None else (x[w].mean(), *np.percentile([x[i][w[i]].mean() for i in DR], [2.5, 97.5])))]
V = {k: np.array([A[k][i] for i in ids]) for k in A}; right = {k: (v == truth).astype(float) for k, v in V.items()}; refuse = {k: (v == "NEUTRAL").astype(float) for k, v in V.items()}; out = {"examples": len(ids), "papers": len(papers)}
for k in V:
    b = collections.defaultdict(dict); [b[x].__setitem__(t, r) for x, t, r in zip(base, truth, right[k])]; full = [d for d in b.values() if len(d) == 3]; ans = own & (V[k] != "NEUTRAL")
    out[k] = dict(accuracy=ci(right[k]), recall={l: round(100 * float(right[k][truth == l].mean()), 1) for l in L}, refused_own=ci(refuse[k], own), refused_foreign=ci(refuse[k], ~own), direction_of_the_answered=round(100 * float(right[k][ans].mean()), 1), answered_own=int(ans.sum()), pairs_right=sum(d["SUPPORT"] * d["CONTRADICT"] for d in full), triplets_right=sum(d["SUPPORT"] * d["CONTRADICT"] * d["NEUTRAL"] for d in full), triplets=len(full))
    print("==", k); [print("  ", a, v) for a, v in out[k].items()]
P1, P2, S1, S2 = "project_claim_first", "project_caption_first", "short_claim_first", "short_caption_first"; out["differences"] = {}
for name, f in (("recorded: short_caption_first minus recorded", lambda x: x[S2] - x["recorded"]), ("all: short_caption_first minus word", lambda x: x[S2] - x["word"]), ("no ABSTAIN: project_claim_first minus word", lambda x: x[P1] - x["word"]), ("text, claim first: short minus project", lambda x: x[S1] - x[P1]), ("text, caption first: short minus project", lambda x: x[S2] - x[P2]),
                ("text, mean", lambda x: (x[S1] - x[P1] + x[S2] - x[P2]) / 2), ("place, project text: caption first minus claim first", lambda x: x[P2] - x[P1]), ("place, short text: caption first minus claim first", lambda x: x[S2] - x[S1]), ("place, mean", lambda x: (x[P2] - x[P1] + x[S2] - x[S1]) / 2), ("text x place", lambda x: x[S2] - x[P2] - x[S1] + x[P1])):
    out["differences"][name] = dict(accuracy=ci(f(right)), refused_own=ci(f(refuse), own), refused_foreign=ci(f(refuse), ~own)); print(name, out["differences"][name])
# added after the result was seen: what each part changes in the errors (recall on CONTRADICT, right direction among the answered claims with their own figure)
con = truth == "CONTRADICT"; share = lambda k, i: right[k][i][own[i] & (V[k][i] != "NEUTRAL")].mean(); every = np.arange(len(ids)); out["errors"] = {}
for name, a1, b1, a2, b2 in (("place (claim after minus before the caption)", P2, P1, S2, S1), ("text (short minus project)", S1, P1, S2, P2)):
    f = lambda i: np.array([share(a1, i) - share(b1, i), share(a2, i) - share(b2, i)]); d = np.array([f(i) for i in DR]); e = f(every); lo, hi = np.percentile(np.c_[d, d.mean(1)], [2.5, 97.5], axis=0); three = [[round(100 * float(v), 1) for v in t] for t in zip((*e, e.mean()), lo, hi)]
    out["errors"][name] = dict(recall_contradict=[ci(right[a1] - right[b1], con), ci(right[a2] - right[b2], con), ci((right[a1] - right[b1] + right[a2] - right[b2]) / 2, con)], recall_support=[ci(right[a1] - right[b1], truth == "SUPPORT"), ci(right[a2] - right[b2], truth == "SUPPORT")], direction_of_the_answered=three); print(name, out["errors"][name])
out["asked again"] = dict(number=len(again), same_answer=int(sum(a for a, _ in again)), largest_difference_of_a_probability=round(float(max([d for _, d in again], default=np.nan)), 4)); print(out["asked again"]); json.dump(out, open(f"{H}/out/a10_prompt.json", "w"), indent=1)
