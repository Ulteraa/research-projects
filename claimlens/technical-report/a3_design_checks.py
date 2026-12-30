#!/usr/bin/env python3
"""A3: the statements of the theory section, checked on the stored held-out answers.

(1) which pair outcomes occur, by number of hidden spans; (2) pairs under independence; (3) the stored direct answers decoded with the knowledge
that exactly one claim of a pair is right (ties count one half; decided after the run, reported as such); (4) signal detection numbers."""
import collections, json, os
import numpy as np
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); L = ("SUPPORT", "CONTRADICT", "NEUTRAL"); z, Phi = stats.norm.ppf, stats.norm.cdf
R = [json.loads(l) for l in open(f"{H}/project_results/heldout300_v4_3/predictions.jsonl")]
Y = {s: collections.defaultdict(dict) for s in ("agent", "baseline")}; T = {}
for r in R:
    Y[r["system"]][r["base_claim_id"]][r["ground_truth"]] = r["prediction"]["label"]
    if r["system"] == "agent" and r["ground_truth"] == "SUPPORT": T[r["base_claim_id"]] = r["prediction"]["trace"]
B = sorted(Y["agent"]); n = len(B); A, D = Y["agent"], Y["baseline"]; out = {}
m = {b: len(T[b]["probe_plan"]["probes"]) for b in B}; out["spans_per_pair"] = dict(collections.Counter(m.values()))
# (1) outcomes by number of hidden spans
for name, sel in (("one_span", [b for b in B if m[b] == 1]), ("more_spans", [b for b in B if m[b] > 1])):
    o = collections.Counter((A[b]["SUPPORT"][0], A[b]["CONTRADICT"][0]) for b in sel); a = [b for b in sel if A[b]["SUPPORT"] in L[:2]]
    out[name] = dict(pairs=len(sel), outcomes={"/".join(k): v for k, v in o.most_common()}, answered=len(a), support_right=sum(A[b]["SUPPORT"] == "SUPPORT" for b in a), contradict_right=sum(A[b]["CONTRADICT"] == "CONTRADICT" for b in a))
# single measurements: is the chosen option the true one? (known for pairs, because the SUPPORT member holds the true wording)
q = collections.Counter()
for b in B:
    for p, e in zip(T[b]["probe_plan"]["probes"], T[b]["probe_evidence"]["probes"]):
        assert p["probe_id"] == e["probe_id"]; g = e["answer"]
        q["not_addressed" if g not in "AB" else ("right" if {"A": p["option_a"], "B": p["option_b"]}[g] == p["claim_value"] else "wrong")] += 1
        q["first" if g == "A" else "second" if g == "B" else "none"] += 1
out["single_probes"] = dict(q); p1 = q["right"] / (q["right"] + q["wrong"]); out["single_probe_share_right"] = p1
out["two_span_model"] = dict(support=p1 ** 2, contradict=1 - (1 - p1) ** 2)
# (2) coupling
rs, rc = (np.mean([D[b][g] == g for b in B]) for g in L[:2]); out["independent_pairs"] = dict(support=float(rs), contradict=float(rc), product=float(rs * rc), observed=float(np.mean([D[b]["SUPPORT"] == "SUPPORT" and D[b]["CONTRADICT"] == "CONTRADICT" for b in B])))
# (3) direct answers decoded as a pair: votes for "first claim true" and "second claim true"
def decode(b):
    a, c = D[b]["SUPPORT"], D[b]["CONTRADICT"]; v = (a == "SUPPORT") - (a == "CONTRADICT") + (c == "CONTRADICT") - (c == "SUPPORT")
    if a not in L[:2] and c not in L[:2]: return 0.0, "refused"
    return (1.0, "right") if v > 0 else (0.0, "wrong") if v < 0 else (0.5, "tie")
V = {b: decode(b) for b in B}; ax = np.array([V[b][0] for b in B]); ag = np.array([A[b]["SUPPORT"] == "SUPPORT" and A[b]["CONTRADICT"] == "CONTRADICT" for b in B], float); di = np.array([D[b]["SUPPORT"] == "SUPPORT" and D[b]["CONTRADICT"] == "CONTRADICT" for b in B], float)
IX = np.random.default_rng(20261229).integers(0, n, size=(20000, n)); ci = lambda x: [float(x.mean()), *map(float, np.percentile(x[IX].mean(1), [2.5, 97.5]))]
nu = {k: np.array([Y[k][b]["NEUTRAL"] == "NEUTRAL" for b in B], float) for k in Y}; po = {k: np.array([np.mean([Y[k][b][g] == g for g in L[:2]]) for b in B]) for k in Y}
out["pair_decoding"] = dict(outcomes=dict(collections.Counter(v[1] for v in V.values())), right_pairs=ci(ax), minus_agent=ci(ax - ag), minus_direct=ci(ax - di), accuracy=ci((2 * ax + nu["baseline"]) / 3), accuracy_minus_agent=ci((2 * ax + nu["baseline"]) / 3 - (2 * po["agent"] + nu["agent"]) / 3), accuracy_minus_direct=ci((2 * ax + nu["baseline"]) / 3 - (2 * po["baseline"] + nu["baseline"]) / 3))
# (4) yes/no against two-alternative choice, answered polar claims only
h = [D[b]["SUPPORT"] for b in B if D[b]["SUPPORT"] in L[:2]]; f = [D[b]["CONTRADICT"] for b in B if D[b]["CONTRADICT"] in L[:2]]; hr, fr = np.mean([x == "SUPPORT" for x in h]), np.mean([x == "SUPPORT" for x in f]); d = z(hr) - z(fr)
out["signal_detection"] = dict(hit=float(hr), false_alarm=float(fr), d_prime=float(d), best_yes_no=float(Phi(d / 2)), two_alternative=float(Phi(d / np.sqrt(2))))
k = [b for b in B if m[b] == 1 and A[b]["SUPPORT"] in L[:2]]; w = sum(A[b]["SUPPORT"] == "SUPPORT" for b in k); c = stats.binomtest(w, len(k)).proportion_ci(method="wilson"); out["signal_detection"]["agent_one_span"] = dict(answered=len(k), right=w, share=w / len(k), wilson=[c.low, c.high])
json.dump(out, open(f"{H}/out/a3_design.json", "w"), indent=1); print(json.dumps(out, indent=1))
# (5) position of the chosen option: the options are listed in lexical order, so the first place carries no label
c = collections.Counter()
for b in B:
    for p, e in zip(T[b]["probe_plan"]["probes"], T[b]["probe_evidence"]["probes"]):
        before = {q["probe_id"]: q["answer_before"] for q in T[b]["probe_evidence"].get("normalizations", [])}; tick = before.get(p["probe_id"], e["answer"])   # the model's own tick, before the word rule
        true = "A" if p["option_a"] == p["claim_value"] else "B"; c[(true, tick if tick in "AB" else "none")] += 1
        if tick in "AB": c[("chose", tick, tuple(sorted((p["option_a"].lower(), p["option_b"].lower()))))] += 1
tab = {t: {a: c[(t, a)] for a in ("A", "B", "none")} for t in "AB"}; answered = sum(tab[t][a] for t in "AB" for a in "AB"); second = tab["A"]["B"] + tab["B"]["B"]; true2 = tab["B"]["A"] + tab["B"]["B"]
out["position"] = dict(table_true_by_chosen=tab, answered=answered, chose_second=second, true_is_second=true2, right_if_true_first=tab["A"]["A"] / (tab["A"]["A"] + tab["A"]["B"]), right_if_true_second=tab["B"]["B"] / true2, binomial_p=float(stats.binomtest(second, answered, true2 / answered).pvalue))
common = collections.Counter(); 
for k, v in c.items():
    if k[0] == "chose": common[k[2]] += v
out["position"]["frequent_option_pairs"] = [dict(options=list(k), first=c[("chose", "A", k)], second=c[("chose", "B", k)]) for k, _ in common.most_common(8)]
json.dump(out, open(f"{H}/out/a3_design.json", "w"), indent=1); print(json.dumps(out["position"], indent=1))
