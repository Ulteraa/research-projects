#!/usr/bin/env python3
"""A9: the form of the answer (answers of b1e_form.py, and the recorded verdicts of the direct baseline on the same 300 examples). Written before the answers were there. Writes out/a9_form.json. Usage: a9_form.py <test_set.jsonl>
For every form: accuracy with ABSTAIN counted as an error (rule of the frozen protocol) and read as NEUTRAL, recalls, right pairs and triplets; paired differences to the recorded run with 95% percentile intervals over papers;
for `replay`: how often the local model gives the recorded verdict after the recorded evidence. Also the four systems of the re-test (b1_8B_full.jsonl) on the same examples."""
import collections, json, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from cl_lib import triplets, questions
L = ("SUPPORT", "CONTRADICT", "NEUTRAL"); A = collections.defaultdict(dict); M = {}
for r in map(json.loads, open(f"{H}/out/b1e_form.jsonl")): A[r["q"]][r["id"]] = max(r["lp"], key=r["lp"].get); A["recorded"][r["id"]] = r["recorded"]; M[r["id"]] = (r["base"], r["truth"], r["paper"])
P = [json.loads(l) for l in open(f"{H}/project_results/heldout300_v4_3/predictions.jsonl")]; A["ClaimLens, recorded"] = {r["claim_id"]: r["prediction"]["label"] for r in P if r["system"] == "agent"}
Q = {(r["id"], r["fig"], r["q"]): np.array(r["lp"]) for r in map(json.loads, open(f"{H}/out/b1_8B_full.jsonl"))}; key = {(b, t): i for i, (b, t, _) in M.items()}; mean = lambda x, y: np.log((np.exp(x) + np.exp(y)) / 2)
for t in triplets(sys.argv[1]):          # the re-test: verdicts of the four systems for the three examples of every held-out triplet; index 0 = the true claim is right
    if t["part"] != "held-out": continue
    one = questions(t)[1]["first_is_true"]; S = {f: [Q[t["id"], f, q] for q in (("single_1", "single_2") if one else ("single_2", "single_1"))] for f in ("own", "other")}; two = lambda f, k: (lambda x: x if one else x[[1, 0, 2]])(mean(Q[t["id"], f, k + "_12"], Q[t["id"], f, k + "_21"][[1, 0, 2]]))
    put = lambda s, a, b, c: [A[s].__setitem__(key[t["id"], l], v) for l, v in zip(L, (a, b, c))]; put("re-test, direct", L[S["own"][0].argmax()], L[S["own"][1].argmax()], L[S["other"][0].argmax()])
    joint = {f: np.array([S[f][0][0] + S[f][1][1], S[f][0][1] + S[f][1][0], S[f][0][2] + S[f][1][2]]) for f in S}
    for s, own, other in (("re-test, pair known", joint["own"], joint["other"]), ("re-test, blind", two("own", "blind"), two("other", "blind")), ("re-test, both shown", two("own", "pair"), two("other", "pair"))): put(s, L[own.argmax()], ("CONTRADICT", "SUPPORT", "NEUTRAL")[own.argmax()], L[other.argmax()])
ids = sorted(i for i in M if all(i in A[k] for k in A)); print(len(ids), "examples with all answers"); papers = sorted({M[i][2] for i in ids}); G = [np.array([j for j, i in enumerate(ids) if M[i][2] == p]) for p in papers]
rng = np.random.default_rng(3); DR = [np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(10000)]; ci = lambda x: [round(100 * float(v), 1) for v in (x.mean(), *np.percentile([x[i].mean() for i in DR], [2.5, 97.5]))]
truth = np.array([M[i][1] for i in ids]); base = np.array([M[i][0] for i in ids]); out = {}
right = {k: np.array([A[k][i] == t for i, t in zip(ids, truth)], float) for k in A}; soft = {k: np.array([(("NEUTRAL" if A[k][i] == "ABSTAIN" else A[k][i]) == t) for i, t in zip(ids, truth)], float) for k in A}
for k in A:
    b = collections.defaultdict(dict); [b[x].__setitem__(t, r) for x, t, r in zip(base, truth, right[k])]; full = [d for d in b.values() if len(d) == 3]
    out[k] = dict(accuracy=ci(right[k]), accuracy_abstain_as_neutral=ci(soft[k]), recall={l: round(100 * float(right[k][truth == l].mean()), 1) for l in L}, answers=dict(collections.Counter(A[k][i] for i in ids)), pairs_right=sum(d["SUPPORT"] * d["CONTRADICT"] for d in full), triplets_right=sum(d["SUPPORT"] * d["CONTRADICT"] * d["NEUTRAL"] for d in full), triplets=len(full))
    for o in ("recorded", "replay", "ClaimLens, recorded"):
        if k != o and o in A: out[k][f"minus {o}"] = ci(right[k] - right[o]); out[k][f"minus {o}, abstain as neutral"] = ci(soft[k] - soft[o])
    print("==", k); [print("  ", a, v) for a, v in out[k].items()]
s = np.array([A["replay"][i] == A["recorded"][i] for i in ids]); valid = np.array([A["recorded"][i] != "ABSTAIN" for i in ids]); out["replay gives the recorded verdict"] = dict(all=round(100 * float(s.mean()), 1), number=int(s.sum()), of=len(ids), other=collections.Counter(f"{A['recorded'][i]} -> {A['replay'][i]}" for i in ids if A["replay"][i] != A["recorded"][i])); print(out["replay gives the recorded verdict"])
text = {r["claim_id"]: re.search(r'"label"\s*:\s*"([A-Z_]+)', r["prediction"]["raw_output"]).group(1) for r in P if r["system"] == "baseline"}; out["replay gives the verdict of the stored text"] = sum(A["replay"][i] == text[i] for i in ids)          # two recorded verdicts are ABSTAIN only because the parser of the project rejected the answer
own = truth != "NEUTRAL"
for k in A: v = np.array([A[k][i] in ("NEUTRAL", "ABSTAIN") for i in ids], float); a = own & (v == 0); out[k]["refused (NEUTRAL or ABSTAIN), %"] = dict(own=round(100 * float(v[own].mean()), 1), foreign=round(100 * float(v[~own].mean()), 1)); out[k]["direction of the answered, %"] = round(100 * float(right[k][a].mean()), 1); print(k, out[k]["refused (NEUTRAL or ABSTAIN), %"], out[k]["direction of the answered, %"])
LP = collections.defaultdict(dict); [LP[r["q"]].__setitem__(r["id"], r["lp"]) for r in map(json.loads, open(f"{H}/out/b1e_form.jsonl"))]; out["best of the three other answers, accuracy"] = {q: round(100 * float(np.mean([max(L, key=lambda n: LP[q][i][n]) == t for i, t in zip(ids, truth)])), 1) for q in LP}; print(out["best of the three other answers, accuracy"], out["replay gives the verdict of the stored text"])
out["re-test, direct minus blind"] = ci(right["re-test, direct"] - right["re-test, blind"]); print("re-test, direct minus blind", out["re-test, direct minus blind"])
# added after the results were known: does the better prompt also reach the two clear gains of ClaimLens in the frozen run (completely right triplets, foreign figures)?
D_, C_ = "re-test, direct", "ClaimLens, recorded"; at = {(x, t): j for j, (x, t) in enumerate(zip(base, truth))}; whole = lambda k: np.array([min(right[k][at[x, l]] for l in L) for x in base]); foreign = lambda i: (right[D_] - right[C_])[i][~own[i]].mean()
out["re-test, direct minus ClaimLens, recorded"] = dict(triplets_right=ci(whole(D_) - whole(C_)), foreign_figures_refused=[round(100 * float(v), 1) for v in (foreign(np.arange(len(ids))), *np.percentile([foreign(i) for i in DR], [2.5, 97.5]))]); print("re-test, direct minus ClaimLens, recorded", out["re-test, direct minus ClaimLens, recorded"])
out["examples"], out["papers"] = len(ids), len(papers)
json.dump(out, open(f"{H}/out/a9_form.json", "w"), indent=1)
