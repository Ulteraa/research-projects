#!/usr/bin/env python3
"""E5b: completeness of the project's released Room mesh. E5 asks how far the mesh is from the reference map; this script asks the other question: how much of the reference map does the mesh have?
Region: the reference footprint, 10 cm larger on every side. Distances are exact (point to triangle). The floor, the walls and the ceiling are also compared in cells of 10 cm.
Four parts that do not depend on each other: distances (out/e5_room_completeness.json), checks (out/e5_room_checks.json), cells (out/e5_room_cells.json), rays (out/e5_room_rays.json).
Usage: e5_room_completeness.py <dense_reconstruction_200k.glb> [part ...]"""
import json, os, sys
import numpy as np, open3d as o3d
from scipy import ndimage as nd
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{H}/out/e3_scores.json"))["reference"]; (X0, X1), (Y0, Y1), A = D["x"], D["y"], D["angle_rad"]; Q = np.array([[np.cos(A), -np.sin(A)], [np.sin(A), np.cos(A)]])
STEPS, CELL, GROW, PARTS = np.linspace(0, 20, 201), 0.10, 0.10, sys.argv[2:] or ["distances", "checks", "cells", "rays"]


def load(p): m = o3d.io.read_triangle_mesh(p); return np.asarray(m.vertices), np.asarray(m.triangles)


def sample(V, F, n, seed):
    """n points, uniform over the area, with the normals of their triangles."""
    g = np.random.default_rng(seed); a, b, c = (V[F[:, i]] for i in range(3)); N = np.cross(b - a, c - a); L = np.linalg.norm(N, axis=1); i = np.minimum(np.searchsorted(np.cumsum(L) / L.sum(), g.random(n)), len(F) - 1); u, v = g.random((2, n)); k = u + v > 1; u[k], v[k] = 1 - u[k], 1 - v[k]
    return a[i] + u[:, None] * (b - a)[i] + v[:, None] * (c - a)[i], N[i] / np.maximum(L[i], 1e-12)[:, None]


def scene(V, F): S = o3d.t.geometry.RaycastingScene(); S.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))); return lambda P: S.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()


def room(P): return np.column_stack([P[:, :2] @ Q, P[:, 2]])                                      # coordinates along the walls of the reference room
def inside(R, g=GROW): return (R[:, 0] > X0 - g) & (R[:, 0] < X1 + g) & (R[:, 1] > Y0 - g) & (R[:, 1] < Y1 + g)
def rep(d): return dict(n=len(d), median_cm=100 * float(np.median(d)), within_2cm=float((d < .02).mean()), within_5cm=float((d < .05).mean()), within_10cm=float((d < .10).mean()), beyond_20cm=float((d > .20).mean()))
def voxel(P, s=0.02): return P[np.unique(np.floor(P / s).astype(np.int64), axis=0, return_index=True)[1]]
def fscore(p, r): return 2 * p * r / (p + r)
def save(name, out): json.dump(out, open(f"{H}/out/{name}.json", "w"), indent=1)
def show(d): return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


V, F = load(sys.argv[1]); W, G = load(f"{H}/out/ref_room.ply"); M, N = 120000, 240000                                    # points on the mesh, points on the map

if "distances" in PARTS:
    P, R = sample(V, F, M, 0)[0], sample(W, G, N, 1)[0]; kp, kr = inside(room(P)), inside(room(R)); dp, dr = scene(W, G)(P), scene(V, F)(R); out = dict(region="reference footprint + 10 cm", accuracy_all=rep(dp), accuracy=rep(dp[kp]), completeness=rep(dr[kr]))
    for t in (2, 5, 10): out[f"fscore_{t}cm"] = fscore(out["accuracy"][f"within_{t}cm"], out["completeness"][f"within_{t}cm"])
    out["curve_cm"], out["curve_accuracy"], out["curve_completeness"] = STEPS.tolist(), [float((100 * dp[kp] <= x).mean()) for x in STEPS], [float((100 * dr[kr] <= x).mean()) for x in STEPS]; save("e5_room_completeness", out)
    for k in ("accuracy_all", "accuracy", "completeness"): print(f"{k:14s}", show(out[k]))
    print("F-score", {t: round(out[f"fscore_{t}cm"], 3) for t in (2, 5, 10)}, flush=True)

if "checks" in PARTS:                                                                            # does the result depend on the sampling or on the alignment of the two maps?
    (P, _), (R, NR) = sample(V, F, 400000, 2), sample(W, G, 800000, 3); P, kr = P[inside(room(P))], inside(room(R)); to_mesh = scene(V, F); g = np.random.default_rng(4); v = voxel(R[kr]); out = dict(one_point_per_2cm_voxel=dict(completeness=rep(to_mesh(v)), points=len(v)))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[g.permutation(len(P))[:30000]])); ref = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(R[:300000])); ref.normals = o3d.utility.Vector3dVector(NR[:300000])
    T = o3d.pipelines.registration.registration_icp(src, ref, 0.15, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane()).transformation; I = np.linalg.inv(T); Q2 = R[kr][:150000]; A2 = np.asarray(src.points)
    out["after_rigid_icp"] = dict(completeness=rep(to_mesh(Q2 @ I[:3, :3].T + I[:3, 3])), accuracy=rep(scene(W, G)(A2 @ T[:3, :3].T + T[:3, 3])), translation_cm=100 * float(np.linalg.norm(T[:3, 3])), rotation_deg=float(np.degrees(np.arccos((np.trace(T[:3, :3]) - 1) / 2)))); save("e5_room_checks", out)
    print("one point per voxel", show(out["one_point_per_2cm_voxel"]["completeness"])); print("after rigid ICP", {k: (show(v) if isinstance(v, dict) else round(v, 2)) for k, v in out["after_rigid_icp"].items()}, flush=True)

if "cells" in PARTS:                                                                             # floor, ceiling and walls in cells of 10 cm: which cells of the reference map does the mesh have?
    (P, NP), (R, NR) = sample(V, F, 600000, 5), sample(W, G, 900000, 6); p, r = room(P), room(R); kr = inside(r); np_, nr_ = np.column_stack([NP[:, :2] @ Q, NP[:, 2]]), np.column_stack([NR[:, :2] @ Q, NR[:, 2]]); E = lambda lo, hi: np.linspace(lo, hi, int(round((hi - lo) / CELL)) + 1)
    zc = float(np.median(r[kr & (abs(nr_[:, 2]) > .8) & (r[:, 2] > 2.7), 2])); zf = float(np.median(r[kr & (abs(nr_[:, 2]) > .8) & (abs(r[:, 2]) < .08), 2])); out = dict(floor_z_m=zf, ceiling_z_m=zc)

    def grid(q, n, ax, at, band, e1, e2, least):
        """Median offset from the plane (axis ax, position at) in every cell; nan: fewer than `least` points."""
        o = [i for i in range(3) if i != ax]; k = (abs(n[:, ax]) > .8) & (q[:, ax] > at + band[0]) & (q[:, ax] < at + band[1]); a, b = np.digitize(q[k, o[0]], e1) - 1, np.digitize(q[k, o[1]], e2) - 1; d = q[k, ax] - at; B = np.full((len(e1) - 1, len(e2) - 1), np.nan); s = (a >= 0) & (b >= 0) & (a < B.shape[0]) & (b < B.shape[1]); j = a[s] * B.shape[1] + b[s]; d = d[s]; i = np.argsort(j, kind="stable"); j, d = j[i], d[i]; u, st = np.unique(j, return_index=True)
        for c, x in zip(u, np.split(d, st[1:])):
            if len(x) >= least: B.flat[c] = np.median(x)
        return B

    area = lambda A, T: float(np.linalg.norm(np.cross(A[T[:, 1]] - A[T[:, 0]], A[T[:, 2]] - A[T[:, 0]]), axis=1).sum() / 2); mp, mr = len(P) * CELL ** 2 / area(V, F), len(R) * CELL ** 2 / area(W, G); out["points_per_full_cell"], out["cells"] = [mp, mr], {}
    ex, ey, ez = E(X0, X1), E(Y0, Y1), E(zf + .1, zc - .1); C = {"floor": (2, zf, (-.25, .15), (-.08, .08), ex, ey), "ceiling": (2, zc, (-.25, .25), (-.15, .15), ex, ey), "left wall": (0, X0, (-.25, .25), (-.15, .15), ey, ez), "right wall": (0, X1, (-.25, .25), (-.15, .15), ey, ez), "lower wall": (1, Y0, (-.25, .25), (-.15, .15), ex, ez), "upper wall": (1, Y1, (-.25, .25), (-.15, .15), ex, ez)}
    for name, (ax, at, band, band_r, e1, e2) in C.items():
        a, b = grid(p, np_, ax, at, band, e1, e2, .25 * mp), grid(r, nr_, ax, at, band_r, e1, e2, .25 * mr); have, seen = np.isfinite(b), np.isfinite(a) & np.isfinite(b); off = 100 * (a - b)[seen]
        out["cells"][name] = dict(cells=int(have.size), reference=int(have.sum()), mesh_too=int(seen.sum()), share=float(seen.sum() / have.sum()), reference_m2=float(have.sum() * CELL ** 2), mesh_m2=float(np.isfinite(a).sum() * CELL ** 2), offset_median_cm=float(np.median(off)), offset_abs_median_cm=float(np.median(abs(off))), offset_abs_p90_cm=float(np.percentile(abs(off), 90)))
        if name == "floor": FA, FB = a, b
        print(f"{name:11s}", show(out["cells"][name]), flush=True)
    # steps in the floor: height of the mesh floor above the reference floor; the largest connected part that is more than 5 cm too low
    O = 100 * (FA - np.where(np.isfinite(FB), FB, 0.0)); low = np.nan_to_num(O, nan=0.0) < -5.0; L, n = nd.label(low); k = 1 + int(np.argmax(nd.sum(low, L, range(1, n + 1)))); i, j = np.where(L == k); v = O[L == k]; rest = O[np.isfinite(O) & (L != k)]
    out["floor_strip"] = dict(limit_cm=-5.0, cells=int(len(v)), area_m2=float(len(v) * CELL ** 2), share_of_mesh_floor=float(len(v) / np.isfinite(O).sum()), median_cm=float(np.median(v)), p10_cm=float(np.percentile(v, 10)), p90_cm=float(np.percentile(v, 90)), x_m=[float(ex[i.min()]), float(ex[i.max() + 1])], y_m=[float(ey[j.min()]), float(ey[j.max() + 1])], rest_median_cm=float(np.median(rest)), rest_p10_cm=float(np.percentile(rest, 10)), rest_p90_cm=float(np.percentile(rest, 90)))
    out["floor_grid"] = dict(x_m=ex.tolist(), y_m=ey.tolist(), offset_cm=[[None if np.isnan(z) else round(float(z), 2) for z in row] for row in O.T], reference=np.isfinite(FB).T.astype(int).tolist())
    # would more images of the same recording fill the holes? floor area that the gate counted in the maps of freiburg1_room with motion-capture poses (e3_keyframe_stability.py)
    J = lambda f: json.load(open(f"{H}/out/{f}")); S = sorted((lambda d: (d["keyframes"], d["floor"]["support_area_m2"]))(J(f"e3c_freiburg1_room_{i:02d}.json")) for i in range(12)); out["floor_area_by_images"] = dict(keyframes=[a for a, _ in S], area_m2=[round(b, 2) for _, b in S], recorded_run=dict(keyframes=51, area_m2=json.load(open(f"{H}/project_results/room_structure_coverage.json"))["floor"]["support_area_m2"]), nine_recordings=dict(keyframes=364, area_m2=J("e3_reference_gate.json")["floor"]["support_area_m2"])); save("e5_room_cells", out)
    print("floor strip", show(out["floor_strip"])); print("floor area by images", out["floor_area_by_images"])

if "rays" in PARTS:                                                                              # position of the floor and the walls, measured a second time: the same rays from inside the room through both maps
    def caster(V, F): S = o3d.t.geometry.RaycastingScene(); S.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32))); return lambda o, d: S.cast_rays(o3d.core.Tensor(np.concatenate([np.column_stack([o[:, :2] @ Q.T, o[:, 2]]), np.tile([*(Q @ np.array(d[:2], float)), d[2]], (len(o), 1))], 1).astype(np.float32)))["t_hit"].numpy() - BACK
    BACK = 0.45; a, b = caster(V, F), caster(W, G); xs, ys, zs = (np.arange(l + .15, h - .15, .05) for l, h in ((X0, X1), (Y0, Y1), (0, 2.9))); L = lambda f, U: np.array([f(u, z) for u in U for z in zs]); near = lambda v, m: np.isfinite(v) & (abs(np.where(np.isfinite(v), v, 9)) < m)
    S = {"left wall": (L(lambda y, z: (X0 + BACK, y, z), ys), (-1, 0, 0)), "right wall": (L(lambda y, z: (X1 - BACK, y, z), ys), (1, 0, 0)), "lower wall": (L(lambda x, z: (x, Y0 + BACK, z), xs), (0, -1, 0)), "upper wall": (L(lambda x, z: (x, Y1 - BACK, z), xs), (0, 1, 0)), "floor": (np.array([(x, y, BACK) for x in xs for y in ys]), (0, 0, -1))}; T = {n: (a(*v), b(*v)) for n, v in S.items()}; out = dict(start_m=BACK, further_inside_cm={})
    for n, (p, r) in T.items(): k = near(p, .30) & near(r, .15); out["further_inside_cm"][n] = dict(rays=int(k.sum()), median=100 * float(np.median(r[k] - p[k])))
    for t, n, m in (("width_short_side", "left wall", "right wall"), ("width_long_side", "lower wall", "upper wall")): (p, r), (q, u) = T[n], T[m]; k = near(p, .30) & near(q, .30) & near(r, .30) & near(u, .30); out[t] = dict(rows=int(k.sum()), mesh_minus_map_cm=100 * float(np.median(p[k] + q[k] - r[k] - u[k])))
    save("e5_room_rays", out); print("rays", json.dumps(out), flush=True)
