#!/usr/bin/env python3
"""E6i: how critical is the smallest height of a wall (1.50 m) in the gate? The boxes of persistent planes are formed again from the stored candidate planes with other limits: 24 maps of the first office and all maps of the two new rooms.
An analysis after the fact, not part of the plan; the gate was not changed. The wall test is not repeated, because the support of a new wall is not stored. Writes out/e6_height_limit.json"""
import glob, json, os
import numpy as np
from gatelib import area, corners, iou
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{H}/out/e3_scores.json"))["reference"]; OLD = corners(*D["x"], *D["y"], D["angle_rad"]); REFS = {r: json.load(open(f"{H}/out/e6_reference_{r}.json")) for r in ("living", "office")}; M = []
for f in sorted(glob.glob(f"{H}/out/e3c_*.json")): d = json.load(open(f)); M.append(("first office", d, OLD))
for f in sorted(glob.glob(f"{H}/out/e6_maps/*.json")):
    for d in json.load(open(f)): r = d["seq"].split("_")[1]; M.append((r, d, np.array(REFS[r]["corners"][d["seq"]])))


def box(d, h):
    """Outermost planes that pass all limits of a persistent plane (height limit h), if they are at least 2.0 m apart on both axes."""
    if "angle_rad" not in (d.get("manhattan") or {}): return None
    q = []
    for a in "xy":
        c = sorted(p["coordinate_m"] for p in d[a] or [] if p["support_points"] >= 250 and p["vertical_span_m"] >= h - 1e-9 and p["tangent_span_m"] >= 1.20 - 1e-9 and p["occupied_cells"] >= 25)
        if len(c) < 2 or c[-1] - c[0] < 2.0: return None
        q += [c[0], c[-1]]
    return corners(*q, d["manhattan"]["angle_rad"])


same = 0
for r, d, ref in M:
    b = box(d, 1.50); s = d["box"]; same += (b is None and s is None) or (b is not None and s is not None and abs(iou(b, ref) - iou(np.array(s), ref)) < 1e-6)
out = dict(maps=len(M), same_as_stored=int(same), limits=[]); print(f"with 1.50 m the boxes are the same as the stored ones in {same} of {len(M)} maps")
for h in np.round(np.arange(0.8, 2.01, .1), 2):
    R = {}
    for g in ("first office", "living", "office"):
        v = [iou(b, ref) for r, d, ref in M if r == g for b in [box(d, h)] if b is not None]; R[g] = dict(maps=sum(r == g for r, _, _ in M), boxes=len(v), wrong=sum(x < .9 for x in v))
    out["limits"].append(dict(height_m=float(h), **R)); print(f"{h:.2f} m  " + "   ".join(f"{g}: {x['boxes']:3d} boxes of {x['maps']:3d}, {x['wrong']:2d} wrong" for g, x in R.items()))
json.dump(out, open(f"{H}/out/e6_height_limit.json", "w"), indent=1, default=lambda v: v.item())
