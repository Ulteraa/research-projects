#!/usr/bin/env python3
"""E4d: the votes of the opening test against the reference map, cell by cell (5 cm), and how much the 18 cm limit matters. Uses only stored results.
out/e4_wall_votes.json: recorded class of every cell, read back from the colours of the project's picture; out/e4_wall_depth.npz: first surface behind the fitted plane in the reference map (e4_opening_reference.py)."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); W = json.load(open(f"{H}/out/e4_wall_votes.json")); C = np.array(W["cells"]); N = W["names"]; Z = np.load(f"{H}/out/e4_wall_depth.npz"); t, x, z, (x0, x1, z0, z1) = Z["t"], Z["X"], Z["Z"], Z["rect"]; assert C.shape == t.shape
rec = json.load(open(f"{H}/project_results/structured_room.json"))["wall_visibility_quality"]["y_min"]["state_fractions"]; assert all(abs((C == i).mean() - v) < 1e-9 for i, v in enumerate(rec[k] for k in ("unobserved", "wall observed", "free space", "occluded", "uncertain")))      # the picture was read back without an error
free, none = C == N.index("free"), ~np.isfinite(t); deeper = lambda d: none | (t > d); box = ((z >= z0) & (z <= z1))[:, None] & ((x >= x0) & (x <= x1))[None]; solid = ((z >= z0) & (z <= z1))[:, None] & ((x >= 0.20) & (x <= 1.15))[None]; S = t[solid & ~none]
out = dict(classes={n: dict(cells=int((C == i).sum()), open_in_reference=float(deeper(.18)[C == i].mean())) for i, n in enumerate(N)}, box=dict(cells=int(box.sum()), **{n: int((C[box] == i).sum()) for i, n in enumerate(N)}, free_share=float(free[box].mean()), open_in_reference=float(deeper(.18)[box].mean())), free_cells_in_box=int(free[box].sum()),
           solid_part=dict(x_m=[0.20, 1.15], z_m=[float(z0), float(z1)], cells=int(solid.sum()), median_cm=100 * float(np.median(S)), p10_cm=100 * float(np.percentile(S, 10)), p90_cm=100 * float(np.percentile(S, 90)), free_votes=int(free[solid].sum()), deeper_8cm=float((S > .08).mean())),
           limits=[dict(limit_cm=int(d), box_open=float(deeper(d / 100)[box].mean()), solid_open=float(deeper(d / 100)[solid].mean()), rest_open=float(deeper(d / 100)[~box].mean())) for d in (12, 15, 18, 21, 25, 30, 35, 40)], box_without_surface=float(none[box].mean()))
json.dump(out, open(f"{H}/out/e4_opening_cells.json", "w"), indent=1)
for n, v in out["classes"].items(): print(f"{n:11s} {v['cells']:5d} cells, open in the reference map: {100*v['open_in_reference']:.0f}%")
print("box", out["box"]); print("solid part beside the opening", out["solid_part"]); [print(f"   limit {v['limit_cm']} cm: box open {100*v['box_open']:.0f}%, solid part {100*v['solid_open']:.0f}%, rest of the wall {100*v['rest_open']:.0f}%") for v in out["limits"]]; print("box without any surface", out["box_without_surface"])
