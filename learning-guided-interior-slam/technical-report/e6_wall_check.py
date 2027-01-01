#!/usr/bin/env python3
"""E6f: how exact are the marked walls of the two rooms? Every recording alone: distance of its wall surface to the reference wall, and its flatness.
Usage: e6_wall_check.py      reads out/e6_ref_<room>_<i>.ply, writes out/e6_wall_check.json"""
import json, os
import numpy as np, open3d as o3d
H = os.path.dirname(os.path.abspath(__file__)); out = {}
for room in ("living", "office"):
    R, G = json.load(open(f"{H}/out/e6_reference_{room}.json")), json.load(open(f"{H}/out/e6_frames_{room}.json")); a = R["angle_rad"]; Q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); S = {}
    for i in range(4):
        m = o3d.io.read_triangle_mesh(f"{H}/out/e6_ref_{room}_{i}.ply"); m.compute_vertex_normals(); o3d.utility.random.seed(1); q = m.sample_points_uniformly(200000); t = np.array(G[str(i)]["T"]); P, N = np.asarray(q.points) @ t[:3, :3].T + t[:3, 3], np.asarray(q.normals) @ t[:3, :3].T; U, M = P[:, :2] @ Q, N[:, :2] @ Q; area = m.get_surface_area() / 200000
        for x in (0, 1):
            for side, k, n in ((1, 0, "min"), (-1, 1, "max")):
                c = R["walls"]["xy"[x]][k]; b = (M[:, x] * side > .95) & (abs(N[:, 2]) < .2) & (abs(U[:, x] - c) < .08); d = U[b][:, x] - c
                if b.sum() * area >= .5: S.setdefault(f"{'xy'[x]}_{n}", []).append(dict(recording=i, area_m2=float(b.sum() * area), offset_mm=float(1000 * np.median(d)), spread_mm=float(1000 * 1.4826 * np.median(abs(d - np.median(d))))))
    out[room] = S; print(room, {w: [(v["recording"], round(v["area_m2"], 1), round(v["offset_mm"]), round(v["spread_mm"])) for v in L] for w, L in S.items()})
o = [abs(v["offset_mm"]) for S in out.values() for L in S.values() for v in L]; s = [v["spread_mm"] for S in out.values() for L in S.values() for v in L]; out["all"] = dict(walls=len(o), median_offset_mm=float(np.median(o)), largest_offset_mm=max(o), median_spread_mm=float(np.median(s))); print(out["all"]); json.dump(out, open(f"{H}/out/e6_wall_check.json", "w"), indent=1)
