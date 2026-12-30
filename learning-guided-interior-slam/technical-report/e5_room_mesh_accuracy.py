#!/usr/bin/env python3
"""E5: accuracy of the project's released Room mesh against the reference map fused from nine recordings with true poses.
Usage: e5_room_mesh_accuracy.py <dense_reconstruction_200k.glb>"""
import json, os, sys
import numpy as np, open3d as o3d
o3d.utility.random.seed(0); H = os.path.dirname(os.path.abspath(__file__)); m = o3d.io.read_triangle_mesh(sys.argv[1]); R = o3d.io.read_triangle_mesh(f"{H}/out/ref_room.ply")
V = np.asarray(m.vertices); print("released mesh:", len(V), "vertices", len(m.triangles), "triangles, bounds", V.min(0).round(2), V.max(0).round(2)); W = np.asarray(R.vertices); print("reference:", len(W), "vertices, bounds", W.min(0).round(2), W.max(0).round(2))
S = o3d.t.geometry.RaycastingScene(); S.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(R)); d = lambda P: S.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
cand = {"as stored": np.eye(3), "y-up to z-up": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]]), "z-up to y-up": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])}
np.random.seed(0); P = np.asarray(m.sample_points_uniformly(100000).points); best = min(cand, key=lambda k: np.median(d(P[:20000] @ cand[k].T))); P = P @ cand[best].T; e = d(P)
print("frame:", best, {k: round(float(np.median(d(P[:20000] @ cand[best] @ cand[k].T))), 3) for k in cand})
src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); ref = R.sample_points_uniformly(400000); ref.estimate_normals()
icp = o3d.pipelines.registration.registration_icp(src, ref, 0.15, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane()); T = icp.transformation; Q = P @ T[:3, :3].T + T[:3, 3]; e2 = d(Q)
rep = lambda n, e: dict(name=n, median_cm=100 * float(np.median(e)), rmse_cm=100 * float(np.sqrt((np.minimum(e, 1e9) ** 2).mean())), p90_cm=100 * float(np.percentile(e, 90)), within_2cm=float((e < .02).mean()), within_5cm=float((e < .05).mean()), within_10cm=float((e < .10).mean()), rmse_within_50cm=100 * float(np.sqrt((e[e < .5] ** 2).mean())), beyond_50cm=float((e >= .5).mean()))
out = dict(frame=best, stored=rep("stored alignment", e), icp=rep("after rigid ICP to the reference", e2), icp_rotation_deg=float(np.degrees(np.arccos((np.trace(T[:3, :3]) - 1) / 2))), icp_translation_cm=100 * float(np.linalg.norm(T[:3, 3])))
json.dump(out, open(f"{H}/out/e5_room_mesh.json", "w"), indent=1); print(json.dumps(out, indent=1))
