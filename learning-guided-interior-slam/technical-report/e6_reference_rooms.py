#!/usr/bin/env python3
"""E6b: the real walls of the two rooms of ICL-NUIM. Every recording has its own coordinate frame (its path starts at the same numbers), so each recording is fused alone with its exact camera path,
and the four maps of a room are then aligned to each other (rotation about the vertical axis, translation, then point-to-plane ICP with all six degrees of freedom).
Usage: e6_reference_rooms.py <living | office> map <0..3>   one recording: out/e6_ref_<room>_<i>.ply
       e6_reference_rooms.py <living | office> align        frames of the recordings in the frame of the first one: out/e6_frames_<room>.json
       e6_reference_rooms.py <living | office> planes       vertical planes of the four aligned maps (a plain histogram, not the detector of the gate)
The walls are then marked by hand in e6_walls.json, before the gate is run on any map.
       e6_reference_rooms.py <living | office> walls        exact position of the marked walls and the real footprint in the frame of every recording: out/e6_reference_<room>.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
H = os.path.dirname(os.path.abspath(__file__)); room, what = sys.argv[1], sys.argv[2]; PLY = lambda i: f"{H}/out/e6_ref_{room}_{i}.ply"; reg = o3d.pipelines.registration
RZ = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def points(i, n=400000):
    m = o3d.io.read_triangle_mesh(PLY(i)); m.compute_vertex_normals(); o3d.utility.random.seed(0); q = m.sample_points_uniformly(n); return np.asarray(q.points), np.asarray(q.normals), m.get_surface_area(), np.asarray(q.colors)


def levels(P, N, side):
    """Height of the floor (side -1) or of the ceiling (+1): the strongest horizontal level in the lower or upper part of the map, seen from inside."""
    k = (N[:, 2] * -side > .9); h, e = np.histogram(P[k][:, 2], np.arange(P[:, 2].min(), P[:, 2].max() + .02, .02)); mid = (np.percentile(P[:, 2], 1) + np.percentile(P[:, 2], 99)) / 2 + side * .6; c = e[:-1] + .01; h = np.where((c - mid) * side > 0, h, 0); return float(c[np.argmax(h)])


def angle(N):
    w = N[abs(N[:, 2]) < .25]; return float(np.angle(np.mean(np.exp(4j * np.arctan2(w[:, 1], w[:, 0])))) / 4)


if what == "map":
    assert abs(DEFAULT_K[0] - 481.2) < 1e-6, "set CAMERA_K=481.2,480.0,319.5,239.5"; i = int(sys.argv[3]); F = Seq(f"icl_{room}_{i}").keyframes(0.20, 15.0); m = fuse(F, [f["T"] for f in F]); o3d.io.write_triangle_mesh(PLY(i), m); P, N, _, _ = points(i, 200000); print(room, i, len(F), "images", len(m.vertices), f"vertices, floor {levels(P, N, -1):+.2f}, ceiling {levels(P, N, 1):+.2f}, direction {np.degrees(angle(N)):.2f} degrees", flush=True)
elif what == "align":
    D = [points(i) for i in range(4)]; z = [levels(d[0], d[1], -1) for d in D]; a = [angle(d[1]) for d in D]; C = .05; g = np.arange(-12, 12 + C, C); out = {"0": dict(T=np.eye(4).tolist(), angle_deg=float(np.degrees(a[0])), floor_m=z[0])}
    grid = lambda Q: np.minimum(np.histogram2d(Q[:, 0], Q[:, 1], [g, g])[0], 20.0); up = lambda N: abs(N[:, 2]) < .3; fast, fine = reg.ICPConvergenceCriteria(1e-6, 1e-6, 25), reg.ICPConvergenceCriteria(1e-8, 1e-8, 60)
    def cloud(P, N): p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); p.normals = o3d.utility.Vector3dVector(N); return p
    def check(P, K, T):                                                    # geometry and colour of the common surfaces
        d, j = tree.query(P @ T[:3, :3].T + T[:3, 3], distance_upper_bound=.10); k = d < .03; return float(k.mean()), float(1000 * np.median(d[d < .10])), float(abs(K[k] - D[0][3][::3][j[k]]).mean())
    P0, N0 = D[0][0], D[0][1]; ref = grid(P0[up(N0)]); F0 = np.fft.rfft2(ref); dst = cloud(P0[::3], N0[::3]); tree = cKDTree(P0[::3])
    for i in range(1, 4):
        P, N, _, K = D[i]; best = []
        for k in range(4):
            r = RZ(a[0] - a[i] + k * np.pi / 2); Q = P @ r.T; c = np.fft.irfft2(F0 * np.conj(np.fft.rfft2(grid(Q[up(N)]))), ref.shape); B = None
            for _ in range(3):                                             # the three best shifts for each of the four directions
                u = np.array(np.unravel_index(np.argmax(c), c.shape)); s = np.where(u > np.array(c.shape) / 2, u - np.array(c.shape), u) * C; T = np.eye(4); T[:3, :3] = r; T[:3, 3] = (*s, z[0] - z[i]); c[max(0, u[0] - 4):u[0] + 5, max(0, u[1] - 4):u[1] + 5] = -1
                for d in (.15, .05): T = reg.registration_icp(cloud(P[::60], N[::60]), dst, d, T, reg.TransformationEstimationPointToPlane(), fast).transformation
                q = check(P[::40], K[::40], T)
                if np.degrees(np.arccos(min(1, T[2, 2]))) < 3 and (B is None or q[0] > B[0][0]): B = (q, T)
            if B: best.append((90 * k, *B))
        best.sort(key=lambda b: b[1][2]); T = best[0][2]                # the colours decide: a turned room can fit the walls nearly as well
        for d in (.05, .03): T = reg.registration_icp(cloud(P[::10], N[::10]), dst, d, T, reg.TransformationEstimationPointToPlane(), fine).transformation
        q = check(P[::10], K[::10], T); out[str(i)] = dict(T=T.tolist(), share_within_3cm=q[0], median_of_common_part_mm=q[1], colour_difference=q[2], tilt_deg=float(np.degrees(np.arccos(min(1, T[2, 2])))), angle_deg=float(np.degrees(a[i])), floor_m=z[i], other_directions=[dict(turn_deg=b[0], share_within_3cm=b[1][0], colour_difference=b[1][2]) for b in best])
        print(room, i, f"turn {np.degrees(np.arctan2(T[1, 0], T[0, 0])):.2f} deg, shift {np.round(T[:3, 3], 2)}, tilt {out[str(i)]['tilt_deg']:.2f} deg: {q[0]:.0%} within 3 cm, median {q[1]:.1f} mm, colour difference {q[2]:.3f};  all directions:", [(b[0], round(b[1][0], 2), round(b[1][2], 3)) for b in best], flush=True)
    json.dump(out, open(f"{H}/out/e6_frames_{room}.json", "w"), indent=1)
else:
    T = json.load(open(f"{H}/out/e6_frames_{room}.json")); X = [(points(i, 250000), np.array(T[str(i)]["T"])) for i in range(4)]; P = np.vstack([p @ t[:3, :3].T + t[:3, 3] for (p, _, _, _), t in X]); N = np.vstack([n @ t[:3, :3].T for (_, n, _, _), t in X]); w = np.concatenate([np.full(len(p), A / len(p)) for (p, _, A, _), _ in X]); a = angle(N); R = RZ(-a); Q, M = P @ R.T, N @ R.T; print(room, f"direction {np.degrees(a):.2f} degrees, floor {levels(P, N, -1):.2f}, ceiling {levels(P, N, 1):.2f}")
    for ax in (0, 1):
        k = (abs(M[:, ax]) > .95) & (abs(N[:, 2]) < .2); h, e = np.histogram(Q[k][:, ax], np.arange(Q[:, ax].min() - .03, Q[:, ax].max() + .06, .03), weights=w[k])
        for i in sorted(np.argsort(h)[::-1][:16]):
            if h[i] < .5 or h[i] < h[max(0, i - 2):i + 3].max(): continue
            b = k & (abs(Q[:, ax] - e[i] - .015) < .04); t, v = Q[b][:, 1 - ax], Q[b][:, 2]; print(f"  {'xy'[ax]} = {e[i] + .015:+.2f} m: {w[b].sum():5.1f} m2 (four maps together), height {np.percentile(v, 2):+.2f} to {np.percentile(v, 98):+.2f}, along {np.percentile(t, 2):+.2f} to {np.percentile(t, 98):+.2f}, seen from {'+' if np.mean(M[b][:, ax]) > 0 else '-'}{'xy'[ax]}")
    if what == "walls":
        W = json.load(open(f"{H}/e6_walls.json"))[room]; E = {}; inv = lambda t: np.linalg.inv(t)
        for ax in (0, 1):
            v = []
            for side, c in zip((1, -1), W["xy"[ax]]):                      # the wall is seen from inside the room
                b = (M[:, ax] * side > .95) & (abs(N[:, 2]) < .2) & (abs(Q[:, ax] - c) < .05); v.append(float(np.median(Q[b][:, ax]))); print(f"  {'xy'[ax]}: marked {c:+.2f}, measured {v[-1]:+.3f} m, {w[b].sum():.1f} m2 in four maps")
            E["xy"[ax]] = v
        C = np.array([[E["x"][0], E["y"][0]], [E["x"][1], E["y"][0]], [E["x"][1], E["y"][1]], [E["x"][0], E["y"][1]]]); mid = (levels(P, N, -1) + levels(P, N, 1)) / 2; C = np.column_stack([C, np.full(4, mid)]) @ R; F = {}
        for i, (_, t) in enumerate(X): u = inv(t); F[f"icl_{room}_{i}"] = (C @ u[:3, :3].T + u[:3, 3])[:, :2].tolist()          # corners in the frame of recording i
        json.dump(dict(size_m=[E["x"][1] - E["x"][0], E["y"][1] - E["y"][0]], height_m=levels(P, N, 1) - levels(P, N, -1), walls=E, angle_rad=a, corners=F), open(f"{H}/out/e6_reference_{room}.json", "w"), indent=1); print(f"  {room}: {E['x'][1] - E['x'][0]:.2f} x {E['y'][1] - E['y'][0]:.2f} m, height {levels(P, N, 1) - levels(P, N, -1):.2f} m")
