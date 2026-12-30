#!/usr/bin/env python3
"""A1: repeat the input-contract audit of MuSciClaims from the public annotation file (test_set.jsonl), independent of the project's code.
Two rows conflict if claim text, figure file and caption are equal and the labels differ. Usage: a1_benchmark_audit.py <test_set.jsonl>"""
import collections, hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); raw = open(sys.argv[1], "rb").read(); rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
norm = lambda s: s.strip()
fig = lambda p: p.replace("jacs_data_", "chem_")
sig = lambda r, c=True: (norm(r["claim_text"]), fig(r["associated_figure_filepath"])) + ((norm(r.get("caption") or ""),) if c else ())
base = collections.defaultdict(dict); dup = 0
for r in rows:
    dup += r["label_3class"].upper() in base[r["base_claim_id"]]; base[r["base_claim_id"]][r["label_3class"].upper()] = r
by = collections.defaultdict(list)
for r in rows: by[sig(r)].append(r)
bad = {k: v for k, v in by.items() if len({r["label_3class"].upper() for r in v}) > 1}; touch = {r["base_claim_id"] for v in bad.values() for r in v}
pair = lambda b, x, y: x in b and y in b and sig(b[x]) == sig(b[y])
SC = {k for k, b in base.items() if pair(b, "SUPPORT", "CONTRADICT")}; SN = {k for k, b in base.items() if pair(b, "SUPPORT", "NEUTRAL")}; CN = {k for k, b in base.items() if pair(b, "CONTRADICT", "NEUTRAL")}
within = SC | SN | CN; O = lambda s: hashlib.sha256("\n".join(sorted(s)).encode()).hexdigest()
dom = collections.Counter(b["SUPPORT"]["domain"] for b in base.values()); domt = collections.Counter(base[k]["SUPPORT"]["domain"] for k in touch); doms = collections.Counter(base[k]["SUPPORT"]["domain"] for k in SC); domn = collections.Counter(base[k]["SUPPORT"]["domain"] for k in SN)
# error that cannot be avoided: in every conflicting signature only the most frequent label can be right
floor = sum(len(v) - max(collections.Counter(r["label_3class"].upper() for r in v).values()) for v in bad.values())
clean = [k for k in base if k not in touch]
# near conflicts that an exact test cannot see: the NEUTRAL figure comes from the same paper
same_paper = sum(base[k]["NEUTRAL"].get("claim_from_which_random_figure_is_taken") is not None and base[k]["NEUTRAL"]["associated_figure_filepath"].split("_images_")[0].split("_panels_")[0] == base[k]["SUPPORT"]["associated_figure_filepath"].split("_images_")[0].split("_panels_")[0] for k in clean)
d = dict(sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows), triplets=len(base), labels=dict(collections.Counter(r["label_3class"].upper() for r in rows)), papers=len({r["paper_id"] for r in rows}), figures=len({fig(r["associated_figure_filepath"]) for r in rows}),
         support_equals_contradict=len(SC), support_equals_neutral=len(SN), contradict_equals_neutral=len(CN), within_triplet=len(within), conflicting_signatures=len(bad), rows_in_conflicts=sum(map(len, bad.values())), triplets_touched=len(touch), clean=len(clean),
         unavoidable_errors=floor, best_possible_accuracy=1 - floor / len(rows), by_domain={k: [dom[k], domt[k], doms[k], domn[k]] for k in dom}, neutral_figure_from_same_paper_among_clean=same_paper, ids_sha256=O(touch), only_between_triplets=len(touch - within))
json.dump(d, open(f"{H}/out/a1_audit.json", "w"), indent=1); json.dump(sorted(touch), open(f"{H}/out/a1_conflict_ids.json", "w")); print(json.dumps(d, indent=1))
for k in sorted(SC)[:4]: print("S=C:", base[k]["SUPPORT"]["claim_text"][:150], "| panels", base[k]["SUPPORT"]["associated_figure_panels"], base[k]["CONTRADICT"]["associated_figure_panels"])
for k in sorted(SN)[:4]: print("S=N:", base[k]["SUPPORT"]["claim_text"][:120], "| panels", base[k]["SUPPORT"]["associated_figure_panels"], base[k]["NEUTRAL"]["associated_figure_panels"], "|", base[k]["NEUTRAL"].get("claim_from_which_random_figure_is_taken"))
