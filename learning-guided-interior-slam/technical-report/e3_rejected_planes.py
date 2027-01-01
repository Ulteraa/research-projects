#!/usr/bin/env python3
"""E3g: why are some boxes of the gate too small? The gate uses the outermost persistent plane on each side. A real wall that was seen only in its lower part is not persistent (less than 1.50 m high), and the gate then takes a plane further inside.
Sign: on one side, a rejected plane outside the chosen wall has more support points than the plane of the chosen wall. Repair: take this plane as the wall.
Uses the candidate planes stored by e3_keyframe_stability.py (24 maps of two recordings) and those of the recorded Room run. Found after the fact on these maps and not tested on others; the gate was not changed.
Usage: e3_rejected_planes.py <dense_reconstruction_200k.glb>   (the released Room mesh: at which heights were the two planes of the right wall seen?)"""
import glob, json, os, sys
import numpy as np
from gatelib import area, corners, iou
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{H}/out/e3_scores.json"))["reference"]; REF = corners(*D["x"], *D["y"], D["angle_rad"]); SIDES = [(a, s, w) for a in "xy" for s, w in ((-1, "min"), (1, "max"))]


def judge(x, y, env, angle):
    """Strongest rejected plane outside each chosen wall, as a multiple of the support of the chosen plane; footprints before and after the repair."""
    P, best, e, r = {"x": x, "y": y}, {}, {}, {}; U = REF @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]).T; real = {f"{a}_{w}": float(np.sort(U[:, "xy".index(a)])[:2].mean() if w == "min" else np.sort(U[:, "xy".index(a)])[2:].mean()) for a, _, w in SIDES}      # reference walls in the frame of this map
    for a, s, w in SIDES:
        c = env[f"{a}_{w}_m"]; own = min(P[a], key=lambda p: abs(p["coordinate_m"] - c)); assert abs(own["coordinate_m"] - c) < 1e-6 and own["persistent"]; out = [p for p in P[a] if s * (p["coordinate_m"] - c) > 1e-6]; assert not any(p["persistent"] for p in out)
        b = max(out, key=lambda p: p["support_points"], default=None); k = f"{a}_{w}"; e[k] = r[k] = c
        if b is not None:
            best[k] = dict(ratio=b["support_points"] / own["support_points"], further_outside_m=abs(b["coordinate_m"] - c), to_reference_wall_m=b["coordinate_m"] - real[k], chosen_to_reference_wall_m=c - real[k], support=b["support_points"], chosen_support=own["support_points"], height_seen_m=b["vertical_span_m"], length_seen_m=b["tangent_span_m"])
            if b["support_points"] > own["support_points"]: r[k] = b["coordinate_m"]
    box = lambda q: corners(q["x_min"], q["x_max"], q["y_min"], q["y_max"], angle); return dict(area_ratio=area(box(e)) / area(REF), sides=best, strongest=max([v["ratio"] for v in best.values()] or [0.0]), iou=iou(box(e), REF), iou_repaired=iou(box(r), REF), moved=[k for k in e if r[k] != e[k]])


rows = []
for f in sorted(glob.glob(f"{H}/out/e3c_*.json")):
    d = json.load(open(f)); q = judge(d["x"], d["y"], d["envelope"], d["manhattan"]["angle_rad"]); assert abs(q["iou"] - iou(np.array(d["box"]), REF)) < 1e-6; rows.append(dict(seq=d["seq"], rule=d["rule"], keyframes=d["keyframes"], decision=d["decision"], weakest_wall=min(min(v["tangent_coverage"], v["vertical_coverage"]) for v in d["scores"].values()), **q))


def seen(path, n, planes, J, floor_to_top):
    """Heights above the floor at which the surface within 8 cm of a plane was seen, and the coverage of the wall with the rules of the gate."""
    import open3d as o3d
    a = J["manhattan"]["angle_rad"]; c, s = np.cos(a), np.sin(a); Q = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]); m = o3d.io.read_triangle_mesh(path); m.compute_vertex_normals(); o3d.utility.random.seed(0); q = m.sample_points_uniformly(n); P, N = np.asarray(q.points) @ Q.T, np.asarray(q.normals) @ Q.T
    lo, hi, (z0, z1), out = J["candidate_envelope"]["y_min_m"], J["candidate_envelope"]["y_max_m"], floor_to_top, {}; sp = lambda v: np.percentile(v, 95) - np.percentile(v, 5) if len(v) > 1 else 0.0; g, e = np.arange(z0 + .1, z1 + .15, .15), np.arange(lo, hi + .15, .15)
    for name, x in planes.items():
        k = (abs(N[:, 0]) >= np.cos(np.radians(25)) * np.linalg.norm(N[:, :2], axis=1)) & (abs(N[:, 2]) < 0.35) & (abs(P[:, 0] - x) <= .08); T, Z = P[k, 1], P[k, 2]; i = (T >= lo) & (T <= hi) & (Z >= z0 + .1) & (Z <= z1); t, z = T[i], Z[i]
        col = [((b := (t >= e[j]) & (t < e[j + 1])).sum() >= 15) and sp(z[b]) >= .8 for j in range(len(e) - 1)]; row = [((b := (z >= g[j]) & (z < g[j + 1])).sum() >= 15) and sp(t[b]) >= .8 for j in range(len(g) - 1)]
        out[name] = dict(x_m=float(x), along_from_m=float(np.percentile(T, 5)), along_to_m=float(np.percentile(T, 95)), from_m=float(np.percentile(Z, 5) - z0), to_m=float(np.percentile(Z, 95) - z0), length_coverage=float(np.mean(col)), height_coverage=float(np.mean(row)), histogram_10cm=(np.histogram(Z - z0, np.arange(0, 3.01, .1))[0] / len(Z)).round(4).tolist())
    return out


J = json.load(open(f"{H}/project_results/room_structure_coverage.json")); room = judge(J["x_plane_candidates"], J["y_plane_candidates"], J["candidate_envelope"], J["manhattan"]["angle_rad"])
bad, flag = np.array([r["iou"] < .9 for r in rows]), np.array([r["strongest"] > 1 for r in rows]); ok = np.array([r["iou_repaired"] >= .9 for r in rows]); full = np.array([r["decision"].startswith("FULL") for r in rows]); S = np.array([r["strongest"] for r in rows])
t = json.load(open(f"{H}/out/e3_freiburg1_teddy.json")); t = t[0] if isinstance(t, list) else t; a = t["manhattan"]["angle_rad"]; W = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); top = lambda b: float((np.array(b) @ W.T)[:, 1].max())          # the one wrong answer of the final rule: only its outermost candidate planes are stored
ref_top = float(np.sort((REF @ W.T)[:, 1])[2:].mean()); teddy = dict(chosen_m=top(t["box"]), rejected_outside_m=top(t["forced"]), reference_m=ref_top)
p = J["x_plane_candidates"]; x0 = J["candidate_envelope"]["x_max_m"]; x1 = max((q for q in p if q["coordinate_m"] > x0 + .01), key=lambda q: q["support_points"])["coordinate_m"]; zz = (J["floor"]["z_m"], J["ceiling"]["z_m"])
heights = dict(mesh=seen(sys.argv[1], 400000, dict(chosen=x0, rejected=x1), J, zz), reference_map=seen(f"{H}/out/ref_room.ply", 400000, dict(wall=x1 + 0.10), J, zz)) if len(sys.argv) > 1 else json.load(open(f"{H}/out/e3_rejected_planes.json")).get("right_wall_of_room")
out = dict(maps=len(rows), right=int((~bad).sum()), wrong=int(bad.sum()), flagged_right=int((flag & ~bad).sum()), flagged_wrong=int((flag & bad).sum()), strongest_right=[float(S[~bad].min()), float(S[~bad].max())], strongest_flagged_wrong=[float(S[flag & bad].min()), float(S[flag & bad].max())], not_flagged_wrong=[dict(seq=r["seq"], keyframes=r["keyframes"], iou=r["iou"], area_ratio=r["area_ratio"], weakest_wall=r["weakest_wall"]) for r, b, k in zip(rows, bad, flag) if b and not k],
           repaired_right=int(ok.sum()), repaired_from_wrong=int((ok & bad).sum()), broken_by_repair=int((~ok & ~bad).sum()), accepted=int(full.sum()), accepted_flagged=int((full & flag).sum()), height_seen_m=[float(f([v["height_seen_m"] for r in rows for v in r["sides"].values() if v["ratio"] > 1])) for f in (min, max)], rejected_plane_to_real_wall_m=[float(f([abs(v["to_reference_wall_m"]) for r in rows for v in r["sides"].values() if v["ratio"] > 1])) for f in (min, max)], chosen_plane_to_real_wall_m=[float(f([abs(v["chosen_to_reference_wall_m"]) for r in rows for v in r["sides"].values() if v["ratio"] > 1])) for f in (min, max)], moved_sides=sum(len(r["moved"]) for r in rows), recorded_room=room, right_wall_of_room=heights, teddy_upper_wall=teddy, rows=rows)
json.dump(out, open(f"{H}/out/e3_rejected_planes.json", "w"), indent=1)
for r in sorted(rows, key=lambda r: r["strongest"]): print(f"{r['seq'][10:]:5s} {r['keyframes']:3d} images  strongest rejected plane outside {r['strongest']:5.2f} x  IoU {r['iou']:.3f} -> {r['iou_repaired']:.3f}  area {r['area_ratio']:.2f} of the reference  moved {r['moved']}  {r['decision'][:7]}")
print("recorded Room", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in room.items() if k != "sides"}, {k: {a: round(b, 2) for a, b in v.items()} for k, v in room["sides"].items()}); print({k: v for k, v in out.items() if k not in ("rows", "recorded_room", "right_wall_of_room")}); print({k: {a: {x: (round(y, 2) if isinstance(y, float) else None) for x, y in b.items() if x != "histogram_10cm"} for a, b in v.items()} for k, v in (heights or {}).items()})
