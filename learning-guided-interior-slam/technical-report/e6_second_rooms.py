#!/usr/bin/env python3
"""E6c: the unchanged gate in two rooms that were not used before (ICL-NUIM). The same maps as in the first test: growing parts of the standard keyframe selection and the eleven other selections of e3_keyframe_stability.py.
Usage: e6_second_rooms.py <icl_living_0 ... icl_office_3> <growing | 0 | 1 | 3 | ... | 11>   (number: index of the keyframe rule; rule 2 is the standard selection and is the last growing part)
Writes out/e6_maps/<recording>_<part>.json. The plan of the test and the check sums of the gate are in out/e6_plan.txt."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
from gatelib import *
H = os.path.dirname(os.path.abspath(__file__)); name, part = sys.argv[1], sys.argv[2]; S = Seq(name); assert abs(DEFAULT_K[0] - 481.2) < 1e-6, "set CAMERA_K=481.2,480.0,319.5,239.5"
RULES = [("motion", 0.20, 15), ("motion", 0.25, 20), ("motion", 0.30, 25), ("motion", 0.35, 30), ("motion", 0.40, 35), ("motion", 0.50, 40),
         ("every", 15, 0), ("every", 20, 5), ("every", 25, 10), ("every", 30, 0), ("every", 30, 15), ("every", 40, 20)]


def record(m, n, rule, kind):
    s = run_gate(m); w = s.get("decision_policy", {}); e = s.get("candidate_envelope"); b, g = box_world(s), forced_box(s) if "manhattan" in s else None
    print(f"{name} {kind} {rule} n={n} {s['decision'][:24]} strong={len(w.get('strong_walls') or [])} weak={len(w.get('weak_but_supported_walls') or [])} " + (f"{e['width_m']:.2f}x{e['length_m']:.2f}" if e else "-"), flush=True)
    return dict(seq=name, kind=kind, rule=rule, keyframes=n, decision=s["decision"], reasons=s.get("reasons"), strong=w.get("strong_walls"), weak=w.get("weak_but_supported_walls"), unsupported=w.get("unsupported_walls"), envelope=e, scores=s.get("wall_scores"),
                box=None if b is None else b.tolist(), forced=None if g is None else g.tolist(), x=s.get("x_plane_candidates"), y=s.get("y_plane_candidates"), manhattan=s.get("manhattan"), floor=s.get("floor"), ceiling=s.get("ceiling"))


out = []
if part == "growing":
    K = S.keyframes(); vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.02, sdf_trunc=0.06, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, volume_unit_resolution=16, depth_sampling_stride=1)
    for i, f in enumerate(K, 1):
        vol.integrate(rgbd(f), camera(), np.linalg.inv(f["T"]))
        if i % 5 and i != len(K): continue
        m = vol.extract_triangle_mesh(); m.remove_duplicated_vertices(); m.remove_duplicated_triangles(); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices(); m.compute_vertex_normals(); out.append(record(m, i, list(RULES[2]), "growing"))
else:
    k, a, b = RULES[int(part)]; K = S.keyframes(a, b) if k == "motion" else S.frames[int(b)::int(a)]; out.append(record(fuse(K, [f["T"] for f in K]), len(K), [k, a, b], "selection"))
os.makedirs(f"{H}/out/e6_maps", exist_ok=True); json.dump(out, open(f"{H}/out/e6_maps/{name}_{part}.json", "w"), indent=1)
