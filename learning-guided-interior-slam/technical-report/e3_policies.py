#!/usr/bin/env python3
"""E3e: risk and coverage of four answer policies on the maps with true poses."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{H}/out/e3_scores.json")); R = [r for r in D["rows"] if r["kind"] != "project"]
P = {"Always answer (outermost planes)": [(r["iou_forced"] if r["iou_forced"] else 0.0) for r in R if r["area_forced"]],
     "Persistent planes, no wall test": [r["iou_box"] for r in R if r["has_box"]],
     "Wall test, one weak wall allowed": [r["iou_box"] for r in R if r["accepted"]],
     "Wall test, four strong walls": [r["iou_box"] for r in R if r["strict"]]}
out = {}
for k, v in P.items():
    v = np.array(v); out[k] = dict(answered=len(v), maps=len(R), coverage=len(v) / len(R), bad=int((v < 0.9).sum()), risk=float((v < 0.9).mean()), risk80=float((v < 0.8).mean()), median=float(np.median(v)), min=float(v.min()), values=v.tolist())
    print(f"{k:36s} answered {len(v):2d}/{len(R)} ({len(v)/len(R):.1%})  IoU<0.9: {(v<.9).sum():2d} ({(v<.9).mean():.1%})  IoU<0.8: {(v<.8).sum():2d}  median {np.median(v):.3f}  min {v.min():.3f}")
q = [r for r in R if r["has_box"] and not r["accepted"]]; print("boxes refused by the wall test:", len(q), "of which IoU>=0.9:", sum(r["iou_box"] >= .9 for r in q), sorted(round(r["iou_box"], 3) for r in q))
n = [r for r in R if not r["has_box"]]; print("no closed set of persistent planes:", len(n))
json.dump(out, open(f"{H}/out/e3_policies.json", "w"), indent=1)
