#!/usr/bin/env python3
"""A2: everything the report says about the frozen held-out run, recomputed from the 600 stored answers with code that does not use the project's scoring module."""
import collections, json, os
import numpy as np
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); L = ("SUPPORT", "CONTRADICT", "NEUTRAL")
R = [json.loads(l) for l in open(f"{H}/project_results/heldout300_v4_3/predictions.jsonl")]
Y = {s: collections.defaultdict(dict) for s in ("agent", "baseline")}; REC = {s: collections.defaultdict(dict) for s in Y}
for r in R: Y[r["system"]][r["base_claim_id"]][r["ground_truth"]] = r["prediction"]["label"]; REC[r["system"]][r["base_claim_id"]][r["ground_truth"]] = r
B = sorted(Y["agent"]); n = len(B); assert n == 100 and all(len(Y[s][b]) == 3 for s in Y for b in B)
IX = np.random.default_rng(20261229).integers(0, n, size=(20000, n)); out = {}


def ci(x):  # percentile interval of the mean of per-triplet values
    x = np.asarray(x, float); return [float(x.mean()), *map(float, np.percentile(x[IX].mean(1), [2.5, 97.5]))]


def relabel(s, mode):  # mode "frozen": ABSTAIN is an error;  "neutral": an ABSTAIN with a valid answer counts as NEUTRAL
    o = {}
    for b in B:
        o[b] = {g: ("NEUTRAL" if mode == "neutral" and v == "ABSTAIN" and REC[s][b][g]["prediction"]["valid_schema"] else v) for g, v in Y[s][b].items()}
    return o


def metrics(P):
    c = {g: collections.Counter(P[b][g] for b in B) for g in L}; f = []
    for g in L:
        tp = c[g][g]; pr = tp / max(1, sum(c[h][g] for h in L)); re = tp / n; f.append(0 if tp == 0 else 2 * pr * re / (pr + re))
    return dict(accuracy=sum(c[g][g] for g in L) / (3 * n), macro_f1=float(np.mean(f)), recall={g: c[g][g] / n for g in L}, exact_triplets=sum(all(P[b][g] == g for g in L) for b in B) / n,
                pairs_right=sum(P[b]["SUPPORT"] == "SUPPORT" and P[b]["CONTRADICT"] == "CONTRADICT" for b in B) / n, confusion={g: dict(c[g]) for g in L},
                pair_outcomes={f"{k[0][0]}/{k[1][0]}": v for k, v in collections.Counter((P[b]["SUPPORT"], P[b]["CONTRADICT"]) for b in B).most_common()})


for mode in ("frozen", "neutral"):
    A, D = relabel("agent", mode), relabel("baseline", mode); ma, mb = metrics(A), metrics(D)
    diff = dict(accuracy=ci([np.mean([(A[b][g] == g) - (D[b][g] == g) for g in L]) for b in B]))
    for g in L: diff["recall_" + g] = ci([(A[b][g] == g) * 1 - (D[b][g] == g) for b in B])
    diff["pairs_right"] = ci([all(A[b][g] == g for g in L[:2]) * 1 - all(D[b][g] == g for g in L[:2]) for b in B]); diff["exact_triplets"] = ci([all(A[b][g] == g for g in L) * 1 - all(D[b][g] == g for g in L) for b in B])
    diff["polar_accuracy"] = ci([np.mean([(A[b][g] == g) - (D[b][g] == g) for g in L[:2]]) for b in B])
    # relevance as a yes/no decision: "answered" (S or C) or "refused" (N, A)
    ans = lambda P, g: np.array([P[b][g] in L[:2] for b in B], float)
    gate = {k: dict(right_figure_answered=float((ans(P, "SUPPORT").mean() + ans(P, "CONTRADICT").mean()) / 2), other_figure_answered=float(ans(P, "NEUTRAL").mean())) for k, P in (("agent", A), ("baseline", D))}
    for k in gate: gate[k]["balanced_accuracy"] = 0.5 * (gate[k]["right_figure_answered"] + 1 - gate[k]["other_figure_answered"]); z = stats.norm.ppf; gate[k]["d_prime"] = float(z(gate[k]["right_figure_answered"]) - z(gate[k]["other_figure_answered"]))
    J = lambda P: 0.5 * ((ans(P, "SUPPORT") + ans(P, "CONTRADICT")) / 2 + 1 - ans(P, "NEUTRAL")); diff["relevance_balanced_accuracy"] = ci(J(A) - J(D))
    # polarity, given that the claim with its own figure was answered
    pol = {}
    for k, P in (("agent", A), ("baseline", D)):
        t = [(P[b][g], g) for b in B for g in L[:2] if P[b][g] in L[:2]]; pol[k] = dict(answered=len(t), right=sum(p == g for p, g in t), share=sum(p == g for p, g in t) / len(t), says_support=sum(p == "SUPPORT" for p, _ in t) / len(t))
    both = [(b, g) for b in B for g in L[:2] if A[b][g] in L[:2] and D[b][g] in L[:2]]; pol["same_claims"] = dict(n=len(both), agent=sum(A[b][g] == g for b, g in both) / len(both), baseline=sum(D[b][g] == g for b, g in both) / len(both))
    out[mode] = dict(agent=ma, baseline=mb, difference=diff, relevance=gate, polarity=pol)
# paired tests at the level of triplets
d = np.array([np.mean([(Y["agent"][b][g] == g) - (Y["baseline"][b][g] == g) for g in L]) for b in B]); rng = np.random.default_rng(5)
perm = (np.abs((rng.choice([-1, 1], size=(100000, n)) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean(); se = d.std(ddof=1) / np.sqrt(n)
out["primary"] = dict(difference=float(d.mean()), sd=float(d.std(ddof=1)), se=float(se), sign_flip_p=float(perm), detectable_80=float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se), triplets_for_2_points=int(np.ceil(((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * d.std(ddof=1) / 0.02) ** 2)),
                      detectable_388=float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * d.std(ddof=1) / np.sqrt(388)))
# ---- the agent's measurements: one per pair, one per other figure
probes = lambda r: r["prediction"]["trace"]["probe_evidence"] if "trace" in r["prediction"] else r["prediction"]["probe_evidence"]
json.dump(out, open(f"{H}/out/a2_scores.json", "w"), indent=1)
for m in ("frozen", "neutral"):
    print("=====", m)
    for k in ("agent", "baseline"): x = out[m][k]; print(k, {a: round(x[a], 3) for a in ("accuracy", "macro_f1", "exact_triplets", "pairs_right")}, x["recall"], "\n    pairs", x["pair_outcomes"])
    for a, v in out[m]["difference"].items(): print(f"   {a:30s} {100*v[0]:+6.1f}  [{100*v[1]:+.1f}, {100*v[2]:+.1f}]")
    print("   relevance", json.dumps(out[m]["relevance"])); print("   polarity", json.dumps(out[m]["polarity"]))
print(json.dumps(out["primary"], indent=1))
r = REC["agent"][B[0]]["SUPPORT"]["prediction"]; print(r.keys()); print(REC["agent"][B[0]]["SUPPORT"].keys()); print(json.dumps(REC["agent"][B[0]]["SUPPORT"].get("trace", {}), indent=0)[:3000])
