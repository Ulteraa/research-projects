#!/usr/bin/env python3
"""B0: the masked statements of cl_lib.py equal the plans stored in the project's held-out run. Usage: b0_check_masks.py <test_set.jsonl>"""
import json, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cl_lib import *
T = {t["id"]: t for t in triplets(sys.argv[1])}; ok = n = 0
for l in open(f"{H}/project_results/heldout300_v4_3/predictions.jsonl"):
    r = json.loads(l)
    if r["system"] != "agent" or r["ground_truth"] != "SUPPORT": continue
    p = r["prediction"]["trace"]["probe_plan"]; m, v, w = mask(T[r["base_claim_id"]]["true"], T[r["base_claim_id"]]["false"]); n += 1
    ok += m == p["masked_claim"] and [x["claim_value"] for x in p["probes"]] == v
print("equal to the stored plan:", ok, "of", n); print("clean triplets", len(T), collections.Counter(t["part"] for t in T.values())); print("masks per pair", collections.Counter(questions(t)[1]["masks"] for t in T.values()))
print("first claim in lexical order is the true one:", sum(questions(t)[1]["first_is_true"] for t in T.values()), "of", len(T)); g = {(t[k]) for t in T.values() for k in ("own", "other")}; print("figure-caption groups", len(g), "| other figure same as own:", sum(t["own"][0] == t["other"][0] for t in T.values()))
q, i = questions(list(T.values())[5]); print("\n\n".join(f"--- {k}\n{v}" for k, v in q.items()))
