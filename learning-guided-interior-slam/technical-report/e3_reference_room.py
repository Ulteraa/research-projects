#!/usr/bin/env python3
"""E3a: reference footprint of the freiburg1 room from all available freiburg1 recordings under motion-capture poses."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
from gatelib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); names = [n for n in sys.argv[1:]]
F = []
for n in names:
    k = Seq("freiburg1_" + n).keyframes(); F += k[:: max(1, len(k) // 60)]; print(n, len(k), flush=True)
m = fuse(F, [f["T"] for f in F]); o3d.io.write_triangle_mesh(f"{H}/out/ref_room.ply", m)
s = run_gate(m); json.dump(s, open(f"{H}/out/e3_reference_gate.json", "w"), indent=1)
print(s["decision"], s.get("reasons"), s.get("notes")); print(json.dumps(s.get("candidate_envelope")))
for ax in "xy":
    print(ax, [(round(c["coordinate_m"], 2), c["support_points"], round(c["vertical_span_m"], 2), round(c["tangent_span_m"], 2), c["persistent"]) for c in s[ax + "_plane_candidates"]])
print("floor", s["floor"], "ceiling", s["ceiling"])
