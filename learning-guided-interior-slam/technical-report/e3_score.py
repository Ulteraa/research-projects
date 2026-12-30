#!/usr/bin/env python3
"""E3d: score every decision of the acceptance script against the reference footprint of the freiburg1 room."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gatelib import *
H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(f"{H}/out/e3_reference_gate.json"))
pick = lambda c, side: max((p for p in c if p["persistent"] and (p["coordinate_m"] < 0) == (side < 0)), key=lambda p: p["support_points"])["coordinate_m"]
X = [pick(R["x_plane_candidates"], -1), pick(R["x_plane_candidates"], 1)]; Y = [pick(R["y_plane_candidates"], -1), pick(R["y_plane_candidates"], 1)]
A = R["manhattan"]["angle_rad"]; REF = corners(X[0], X[1], Y[0], Y[1], A)
print(f"reference: x {X[0]:.2f}..{X[1]:.2f}  y {Y[0]:.2f}..{Y[1]:.2f}  size {X[1]-X[0]:.2f} x {Y[1]-Y[0]:.2f} m, area {area(REF):.2f} m2, angle {np.degrees(A):.2f} deg")
rows = []
# e3c rule 02 (0.30 m / 25 deg) is the same map as the full prefix, so it is left out
for f in sorted(glob.glob(f"{H}/out/e3_freiburg1_*.json") + [x for x in glob.glob(f"{H}/out/e3c_*.json") if not x.endswith("_02.json")]):
    d = json.load(open(f)); d = d if isinstance(d, list) else [d]
    for r in d:
        box, forced = r["box"], r.get("forced"); g = lambda b: None if b is None else np.array(b)
        env = g(box) if box is not None else None; strong = r.get("strong") or []; n = r.get("k") or r.get("keyframes")
        rows.append(dict(seq=r["seq"], kind="prefix" if "prefix" in f else ("sampling" if "e3c_" in f else "whole"), n=n, rule=r.get("rule"), accepted=r["decision"].startswith("FULL"), strong=len(strong), weak=len(r.get("weak") or []),
                         has_box=env is not None, iou_box=iou(env, REF) if env is not None else None, iou_forced=iou(g(forced), REF) if forced else 0.0, area_box=area(env) if env is not None else None,
                         area_forced=area(g(forced)) if forced else None, strict=len(strong) == 4))
for f, name in ((f"{H}/project_results/room_structure_coverage.json", "project Room"), (f"{H}/project_results/desk_structure_coverage.json", "project Desk")):
    if os.path.exists(f):
        s = json.load(open(f)); b, g = box_world(s), forced_box(s); w = s.get("decision_policy", {})
        rows.append(dict(seq=name, kind="project", n=None, rule=None, accepted=s["decision"].startswith("FULL"), strong=len(w.get("strong_walls") or []), weak=len(w.get("weak_but_supported_walls") or []), has_box=b is not None,
                         iou_box=iou(b, REF) if b is not None else None, iou_forced=iou(g, REF), area_box=area(b) if b is not None else None, area_forced=None if g is None else area(g), strict=len(w.get("strong_walls") or []) == 4))
S = json.load(open(f"{H}/project_results/structured_room.json")); C = np.array(S["room"]["corners_world"])
print(f"project structured room model: IoU with reference {iou(C, REF):.3f}, area {area(C):.2f} m2")
json.dump(dict(reference=dict(x=X, y=Y, angle_rad=A, area=area(REF)), structured_model_iou=iou(C, REF), rows=rows), open(f"{H}/out/e3_scores.json", "w"), indent=1)
f = lambda v: "  -  " if v is None else f"{v:.3f}"
for r in rows:
    print(f"{r['seq']:18s} {r['kind']:9s} n={r['n']} rule={r['rule']} {'ACCEPT' if r['accepted'] else 'abstain':8s} strong={r['strong']} weak={r['weak']} box IoU={f(r['iou_box'])} forced IoU={f(r['iou_forced'])} forced area={f(r['area_forced'])}")
def rep(name, sel):
    q = [r for r in rows if sel(r)]; a = [r for r in q if r["accepted"]]; b = [r for r in q if not r["accepted"]]
    fo = lambda s, t: sum(r["iou_forced"] >= t for r in s)
    print(f"{name}: {len(q)} maps, accepted {len(a)}, min/median IoU accepted {min([r['iou_box'] for r in a], default=float('nan')):.3f}/{np.median([r['iou_box'] for r in a]) if a else float('nan'):.3f}; abstained {len(b)}, forced answer IoU>=0.9 in {fo(b, .9)}, >=0.8 in {fo(b, .8)}, median {np.median([r['iou_forced'] for r in b]) if b else float('nan'):.3f}; no gate: IoU>=0.9 in {fo(q, .9)}/{len(q)}, IoU>=0.8 {fo(q,.8)}/{len(q)}")
rep("all freiburg1 maps (true poses)", lambda r: r["kind"] != "project"); rep("prefix", lambda r: r["kind"] == "prefix"); rep("sampling", lambda r: r["kind"] == "sampling"); rep("whole", lambda r: r["kind"] == "whole")
