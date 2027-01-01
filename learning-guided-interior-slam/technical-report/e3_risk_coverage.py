#!/usr/bin/env python3
"""E3f: is wall support the right sign of a correct room? Risk over coverage on the 57 maps of E3: the 36 maps with a closed box of persistent planes are ordered by one sign, and the answers are taken from the best to the worst.
Uses only the stored results of e3_gate_runs.py and e3_keyframe_stability.py. An analysis after the fact: no limit of the gate was changed."""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); rows = [r for r in json.load(open(f"{H}/out/e3_scores.json"))["rows"] if r["kind"] != "project"]; raw = []
for f in sorted(glob.glob(f"{H}/out/e3_freiburg1_*.json") + [x for x in glob.glob(f"{H}/out/e3c_*.json") if not x.endswith("_02.json")]):                          # the same order as e3_score.py
    d = json.load(open(f)); raw += d if isinstance(d, list) else [d]
area = lambda q: (lambda x, y: float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))(*np.array(q).T); D = json.load(open(f"{H}/out/e3_scores.json"))["reference"]; REF = (D["x"][1] - D["x"][0]) * (D["y"][1] - D["y"][0])
assert len(rows) == len(raw) == 57 and all(a["seq"] == b["seq"] and a["n"] == (b.get("k") or b.get("keyframes")) for a, b in zip(rows, raw)); M = []
for a, b in zip(rows, raw):
    if a["has_box"]:
        w = b["scores"].values(); M.append(dict(seq=a["seq"], n=a["n"], iou=a["iou_box"], area_m2=area(b["box"]), wrong=bool(a["iou_box"] < .9), final=a["accepted"], strict=a["strict"], weakest_wall=min(min(x["tangent_coverage"], x["vertical_coverage"]) for x in w), floor_share=b["envelope"]["floor_support_fraction"], points=min(x["support_points"] for x in w), directions=b["manhattan"]["concentration"]))
bad = np.array([m["wrong"] for m in M]); assert len(M) == 36 and bad.sum() == 21


def curve(key):
    s = np.array([m[key] for m in M], float); o = np.argsort(-s, kind="stable"); v, e = s[o], bad[o].astype(float)
    for x in np.unique(v): e[v == x] = e[v == x].mean()                                                                            # ties count with their mean
    r = np.cumsum(e) / np.arange(1, len(e) + 1); return dict(coverage=(np.arange(1, len(e) + 1) / 57).tolist(), risk=r.tolist(), mean_risk=float(r.mean()), right_before_first_wrong=int(np.argmax(e > 0)))


C = {n: curve(k) for n, k in (("weakest wall", "weakest_wall"), ("share of the floor", "floor_share"), ("number of images", "n"), ("clear wall directions", "directions"))}; lim = []
for t in np.round(np.arange(.10, .96, .05), 2):
    k = np.array([m["weakest_wall"] >= t for m in M]); lim.append(dict(limit=float(t), answers=int(k.sum()), wrong=int(bad[k].sum()), recordings=sorted({m["seq"] for m, x in zip(M, k) if x})))
first = sorted(M, key=lambda m: -m["weakest_wall"])[:C["weakest wall"]["right_before_first_wrong"]]
rank = lambda v: np.argsort(np.argsort(v)); B = np.array([m["area_m2"] for m in M])
out = dict(maps=57, reference_m2=REF, wrong_too_small=int((bad & (B < REF)).sum()), wrong_too_large=int((bad & (B >= REF)).sum()), rank_correlation_floor_share_and_area=float(np.corrcoef(rank([m["floor_share"] for m in M]), rank(B))[0, 1]), boxes=len(M), wrong=int(bad.sum()), random_order=float(bad.mean()), curves=C, limits=lim, best_maps=dict(number=len(first), lowest_sign=first[-1]["weakest_wall"], recordings={s: sum(m["seq"] == s for m in first) for s in sorted({m["seq"] for m in first})}), strict=dict(answers=sum(m["strict"] for m in M), wrong=int(sum(m["strict"] and m["wrong"] for m in M)), upper_limit_95=float(1 - .05 ** (1 / sum(m["strict"] for m in M)))), rows=M)
json.dump(out, open(f"{H}/out/e3_risk_coverage.json", "w"), indent=1)
for n, c in C.items(): print(f"{n:24s} mean risk {c['mean_risk']:.3f}   right answers before the first wrong one: {c['right_before_first_wrong']}")
print(f"random order             mean risk {bad.mean():.3f}"); [print(f"   limit {x['limit']:.2f}: {x['answers']:2d} answers, {x['wrong']} wrong, {[s[10:] for s in x['recordings']]}") for x in lim]; print("best maps", out["best_maps"], "| strict", out["strict"]); print("wrong boxes: too small", out["wrong_too_small"], "too large", out["wrong_too_large"], "| floor share and area, rank correlation %.2f" % out["rank_correlation_floor_share_and_area"])
