#!/usr/bin/env python3
"""E6e: the four aligned maps of each room of ICL-NUIM in one file, in the frame of the first recording. Only for the pictures of the report; the real walls were marked before (e6_reference_rooms.py).
Usage: e6_joint_maps.py      reads out/e6_ref_<room>_<i>.ply and out/e6_frames_<room>.json; writes out/e6_joint_<room>.ply and ../picture_data/plan_<room>.npz (vertical surfaces from above, cells of 2.5 cm, turned into the directions of the room)"""
import json, os
import numpy as np, open3d as o3d
H = os.path.dirname(os.path.abspath(__file__))
for room in ("living", "office"):
    A, R = json.load(open(f"{H}/out/e6_frames_{room}.json")), json.load(open(f"{H}/out/e6_reference_{room}.json")); m = o3d.geometry.TriangleMesh()
    for i in range(4): m += o3d.io.read_triangle_mesh(f"{H}/out/e6_ref_{room}_{i}.ply").transform(np.array(A[str(i)]["T"]))
    o3d.io.write_triangle_mesh(f"{H}/out/e6_joint_{room}.ply", m); m.compute_vertex_normals(); V, N = np.asarray(m.vertices), np.asarray(m.vertex_normals); a = R["angle_rad"]; Q = V[:, :2] @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    z = A["0"]["floor_m"]; k = (abs(N[:, 2]) < .3) & (V[:, 2] > z + .3) & (V[:, 2] < z + R["height_m"] - .15); lo, hi = Q[k].min(0) - .1, Q[k].max(0) + .1; B, _, _ = np.histogram2d(Q[k, 1], Q[k, 0], bins=[np.arange(lo[1], hi[1], .025), np.arange(lo[0], hi[0], .025)])
    np.savez_compressed(f"{H}/../picture_data/plan_{room}.npz", plan=(B >= 3), low=lo, cell=.025); print(room, len(V), "vertices, plan", B.shape, flush=True)
