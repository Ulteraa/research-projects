#!/usr/bin/env python3
"""E3c: does the decision depend on which keyframes were fused? Usage: e3_keyframe_stability.py <sequence> <rule index>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
from gatelib import *
H = os.path.dirname(os.path.abspath(__file__)); name, r = sys.argv[1], int(sys.argv[2]); S = Seq(name)
RULES = [("motion", 0.20, 15), ("motion", 0.25, 20), ("motion", 0.30, 25), ("motion", 0.35, 30), ("motion", 0.40, 35), ("motion", 0.50, 40),
         ("every", 15, 0), ("every", 20, 5), ("every", 25, 10), ("every", 30, 0), ("every", 30, 15), ("every", 40, 20)]
kind, a, b = RULES[r]; K = S.keyframes(a, b) if kind == "motion" else S.frames[int(b)::int(a)]
s = run_gate(fuse(K, [f["T"] for f in K])); w = s.get("decision_policy", {}); e = s.get("candidate_envelope")
d = dict(seq=name, rule=[kind, a, b], keyframes=len(K), decision=s["decision"], strong=w.get("strong_walls"), weak=w.get("weak_but_supported_walls"), unsupported=w.get("unsupported_walls"),
         envelope=e, scores=s.get("wall_scores"), box=None if not e else box_world(s).tolist(), forced=forced_box(s).tolist(), x=s["x_plane_candidates"], y=s["y_plane_candidates"], manhattan=s["manhattan"], floor=s["floor"], ceiling=s["ceiling"])
json.dump(d, open(f"{H}/out/e3c_{name}_{r:02d}.json", "w"), indent=1)
print(f"{name} {kind} {a}/{b} n={len(K)} {s['decision'][:30]} strong={w.get('strong_walls')} weak={w.get('weak_but_supported_walls')} unsup={w.get('unsupported_walls')} box=" + (f"{e['width_m']:.2f}x{e['length_m']:.2f}" if e else "-"))
if len(sys.argv) > 3:
    for ax in "xy":
        for c in s[ax + "_plane_candidates"]: print("   ", ax, f"{c['coordinate_m']:.2f} n={c['support_points']} h={c['vertical_span_m']:.2f} l={c['tangent_span_m']:.2f} cells={c['occupied_cells']} {'P' if c['persistent'] else ''}")
