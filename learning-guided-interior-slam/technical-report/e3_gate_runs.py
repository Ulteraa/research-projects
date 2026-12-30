#!/usr/bin/env python3
"""E3b: the unchanged acceptance script on growing prefixes of a recording and on whole recordings.
Usage: e3_gate_runs.py <sequence> [prefix]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
from gatelib import *
H = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]; S = Seq(name); K = S.keyframes(); out = []
vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.02, sdf_trunc=0.06,
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, volume_unit_resolution=16, depth_sampling_stride=1)
steps = set(range(5, len(K), 5)) | {len(K)} if len(sys.argv) > 2 else {len(K)}
t0 = S.frames[0]["t"]
for i, f in enumerate(K, 1):
    vol.integrate(rgbd(f), camera(), np.linalg.inv(f["T"]))
    if i not in steps:
        continue
    m = vol.extract_triangle_mesh(); m.remove_duplicated_vertices(); m.remove_duplicated_triangles(); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
    s = run_gate(m); b, g = box_world(s), forced_box(s) if "manhattan" in s else None; w = s.get("decision_policy", {})
    out.append(dict(seq=name, k=i, of=len(K), t=f["t"] - t0, decision=s["decision"], reasons=s.get("reasons"), strong=w.get("strong_walls"), weak=w.get("weak_but_supported_walls"),
                    unsupported=w.get("unsupported_walls"), scores=s.get("wall_scores"), ceiling=s.get("ceiling"), floor=s.get("floor"), manhattan=s.get("manhattan"),
                    box=None if b is None else b.tolist(), forced=None if g is None else g.tolist(), envelope=s.get("candidate_envelope"),
                    persistent=[sum(c["persistent"] for c in s.get(a + "_plane_candidates") or []) for a in "xy"]))
    e = s.get("candidate_envelope"); print(f"{name} k={i:3d}/{len(K)} {s['decision'][:22]:22s} strong={len(w.get('strong_walls') or [])} weak={len(w.get('weak_but_supported_walls') or [])} ceil={s.get('ceiling') is not None} " + (f"{e['width_m']:.2f}x{e['length_m']:.2f}" if e else "-"), flush=True)
json.dump(out, open(f"{H}/out/e3_{name}{'_prefix' if len(sys.argv) > 2 else ''}.json", "w"), indent=1)
