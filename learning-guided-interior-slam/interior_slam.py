#!/usr/bin/env python3
"""Metric scale and room model for the trajectory of a learned SLAM system, or a clear "NO ANSWER".

    python interior_slam.py demo                                             synthetic example, no download
    python interior_slam.py scale --sequence DIR --trajectory slam.txt       metric scale of the trajectory
    python interior_slam.py fuse  --sequence DIR --trajectory metric.txt     surface mesh from the depth images
    python interior_slam.py room  --mesh mesh.ply                            room model from the mesh

Input: an RGB-D recording in the format of the TUM RGB-D benchmark, and a trajectory file with the lines
"timestamp tx ty tz qx qy qz qw" (camera to world), which is what MASt3R-SLAM and most other systems write.

The scale rule, the acceptance gate and all their thresholds are the ones of the report. Two things are additions
for recordings of your own: the demo, and the step in `fuse` that turns the mesh upright.

`scale` and `room` end with exit code 0 if they answer and with exit code 2 if they do not.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # several image pairs at a time, one thread each: faster, and repeatable

import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

NO_ANSWER = 2


# ---------------------------------------------------------------------------------------------------------------------
# Input: recordings and trajectories
# ---------------------------------------------------------------------------------------------------------------------

def read_table(path, columns):
    """Lines "time value value ..." of a TUM text file, sorted by time."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= columns and not fields[0].startswith("#"):
                rows.append((float(fields[0]), fields[1:columns]))
    if not rows:
        raise SystemExit(f"{path}: no line with {columns} columns found")
    return sorted(rows, key=lambda row: row[0])


def read_trajectory(path):
    """Times and 4 x 4 camera-to-world matrices."""
    rows = read_table(path, 8)
    values = np.array([[float(x) for x in fields] for _, fields in rows])
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(values[:, 3:]).as_matrix()
    poses[:, :3, 3] = values[:, :3]
    return np.array([time for time, _ in rows]), poses


def write_trajectory(path, times, poses, note):
    quaternions = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"# {note}\n# timestamp tx ty tz qx qy qz qw\n")
        for time, pose, q in zip(times, poses, quaternions):
            handle.write(f"{time:.6f} " + " ".join(f"{x:.7f}" for x in (*pose[:3, 3], *q)) + "\n")


def nearest(times, time, limit):
    """Index of the entry nearest in time, or None if it is further away than the limit (seconds)."""
    i = int(np.searchsorted(times, time))
    candidates = [k for k in (i - 1, i) if 0 <= k < len(times)]
    best = min(candidates, key=lambda k: abs(times[k] - time))
    return best if abs(times[best] - time) <= limit else None


class Recording:
    """Colour and depth images of one folder in the TUM format."""

    def __init__(self, folder, intrinsics, depth_factor=5000.0, max_depth=5.0):
        self.folder = Path(folder)
        for name in ("rgb.txt", "depth.txt"):
            if not (self.folder / name).is_file():
                raise SystemExit(f"{self.folder / name} not found: see data/README.md for the expected folder")
        self.colour, self.depth = (read_table(self.folder / name, 2) for name in ("rgb.txt", "depth.txt"))
        self.depth_times = np.array([time for time, _ in self.depth])
        self.depth_factor, self.max_depth = depth_factor, max_depth
        height, width = np.asarray(o3d.io.read_image(str(self.folder / self.colour[0][1][0]))).shape[:2]
        self.camera = o3d.camera.PinholeCameraIntrinsic(width, height, *intrinsics)

    def frames(self, times, poses):
        """Every colour image with a depth image within 30 ms and a pose within 20 ms; one image for each pose."""
        best = {}
        for time, (colour,) in self.colour:
            d, p = nearest(self.depth_times, time, 0.030), nearest(times, time, 0.020)
            if d is None or p is None:
                continue
            distance = abs(times[p] - time)
            if p not in best or distance < best[p][0]:
                best[p] = (distance, dict(time=time, colour=colour, depth=self.depth[d][1][0], pose=poses[p]))
        frames = [frame for _, frame in best.values()]
        if len(frames) < 3:
            raise SystemExit("fewer than 3 poses belong to an image: are the time stamps of the trajectory those of "
                             "rgb.txt?")
        return frames

    def image(self, frame):
        return o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.io.read_image(str(self.folder / frame["colour"])), o3d.io.read_image(str(self.folder / frame["depth"])),
            depth_scale=self.depth_factor, depth_trunc=self.max_depth, convert_rgb_to_intensity=False)


def keyframes(frames, metres=0.30, degrees=25.0):
    """A new keyframe after 0.30 m or 25 degrees: the motion rule of the controlled tests."""
    chosen = [frames[0]]
    for frame in frames[1:]:
        last = chosen[-1]["pose"]
        turn = Rotation.from_matrix(last[:3, :3].T @ frame["pose"][:3, :3]).magnitude()
        if np.linalg.norm(frame["pose"][:3, 3] - last[:3, 3]) >= metres or np.degrees(turn) >= degrees:
            chosen.append(frame)
    return chosen


# ---------------------------------------------------------------------------------------------------------------------
# Metric scale (Section 5 of the report)
# ---------------------------------------------------------------------------------------------------------------------

LOW_START, HIGH_START = 0.90, 1.035     # the two starts of the second pass, as multiples of the first estimate
MAX_FOLLOW = 1 / 3                      # a pair may follow at most this share of the difference between its starts
MIN_BASELINE = 0.20                     # metres; shorter motions disappear in the noise of the depth odometry
MIN_PAIRS, MIN_SHARE = 6, 1 / 3         # pairs that must remain


def pair_motion(source, target, camera, start):
    """Metric translation between two RGB-D images, with the SLAM motion as the start value.

    Returns (scale factor, translation), or None if the odometry fails or disagrees with the SLAM motion."""
    baseline = float(np.linalg.norm(start[:3, 3]))
    if not 0.04 <= baseline <= 1.50:
        return None
    success, motion, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
        source, target, camera, start, o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
        o3d.pipelines.odometry.OdometryOption())
    motion = np.asarray(motion)
    if not success or not np.isfinite(motion).all():
        return None
    a, m = start[:3, 3], motion[:3, 3]
    measured = float(np.linalg.norm(m))
    turn = np.degrees(Rotation.from_matrix(motion[:3, :3] @ start[:3, :3].T).magnitude())
    cosine, factor = float(a @ m / (baseline * max(measured, 1e-12))), float(a @ m / (a @ a))
    agrees = 0.04 <= measured <= 2.0 and turn <= 15.0 and cosine >= 0.75 and 0.5 <= factor <= 2.0
    return (factor, m) if agrees else None


def robust_median(values):
    """Median, then a cut at max(0.08, 3 x 1.4826 x MAD), then the median again."""
    values = np.asarray(values, float)
    if len(values) < 3:
        return float("nan")
    middle = np.median(values)
    keep = np.abs(values - middle) <= max(0.08, 3 * 1.4826 * np.median(np.abs(values - middle)))
    return float(np.median(values[keep])) if keep.sum() >= 3 else float("nan")


def slam_pairs(poses):
    """Motions from each keyframe to the next one and to the one after it, as (i, j, 4 x 4 motion)."""
    return [(i, i + gap, np.linalg.inv(poses[i + gap]) @ poses[i])
            for gap in (1, 2) for i in range(len(poses) - gap)]


def metric_scale(images, camera, pairs):
    """Factor that turns the SLAM trajectory into metres, or a refusal.

    First pass: every pair once, started at the SLAM motion. Second pass: every pair twice, from two starts around the
    first estimate. A pair counts only if both runs pass the checks, if they end at nearly the same translation, and
    if the camera moved at least 20 cm. The scale is refused if too few pairs count."""
    def measure(i, j, motion, factor):
        start = motion.copy()
        start[:3, 3] = motion[:3, 3] * factor
        result = pair_motion(images[i], images[j], camera, start)
        return None if result is None else (result[0] * factor, result[1], start[:3, 3])

    def run(factor):
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as workers:
            results = list(workers.map(lambda pair: measure(*pair, factor), pairs))
        return {n: result for n, result in enumerate(results) if result is not None}

    first = robust_median([value[0] for value in run(1.0).values()])
    centre = first if np.isfinite(first) else 1.0
    low, high = run(LOW_START * centre), run(HIGH_START * centre)
    rows = []
    for n in sorted(set(low) & set(high)):
        (q1, m1, a1), (q2, m2, a2) = low[n], high[n]
        rows.append(dict(i=pairs[n][0], j=pairs[n][1], factor=0.5 * (q1 + q2),
                         follow=float(np.linalg.norm(m1 - m2) / np.linalg.norm(a1 - a2)),
                         baseline_m=0.5 * float(np.linalg.norm(m1) + np.linalg.norm(m2))))
    for row in rows:
        row["counts"] = bool(row["follow"] <= MAX_FOLLOW and row["baseline_m"] >= MIN_BASELINE)
    good = [row["factor"] for row in rows if row["counts"]]
    factor, needed = robust_median(good), max(MIN_PAIRS, MIN_SHARE * len(pairs))
    result = dict(answer=bool(len(good) >= needed and np.isfinite(factor)), factor=factor, first_pass=first,
                  pairs=len(pairs), pairs_that_count=len(good), pairs_needed=int(math.ceil(needed)),
                  pairs_not_measured=len(pairs) - len(rows),
                  pairs_too_short=sum(row["baseline_m"] < MIN_BASELINE for row in rows),
                  pairs_that_follow_their_start=sum(row["follow"] > MAX_FOLLOW for row in rows), rows=rows)
    if good:
        result["middle_half"] = [float(x) for x in np.percentile(good, [25, 75])]
    return result


def align(source, target, scale=True):
    """Similarity transform (Umeyama) that lays the source points onto the target points: scale, rotation, shift."""
    ms, mt = source.mean(0), target.mean(0)
    s, t = source - ms, target - mt
    u, w, vt = np.linalg.svd(t.T @ s / len(s))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ d @ vt
    factor = float((w * np.diag(d)).sum() / (s ** 2).sum(1).mean()) if scale else 1.0
    return factor, rotation, mt - factor * rotation @ ms


# ---------------------------------------------------------------------------------------------------------------------
# Surface (Section 6 of the report)
# ---------------------------------------------------------------------------------------------------------------------

def fuse(recording, frames, voxel=0.02, truncation=0.06):
    """Truncated signed distance fusion of the depth images: 2 cm voxels, 6 cm truncation."""
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=truncation, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        volume_unit_resolution=16, depth_sampling_stride=1)
    for frame in frames:
        volume.integrate(recording.image(frame), recording.camera, np.linalg.inv(frame["pose"]))
    mesh = volume.extract_triangle_mesh()
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def upright(mesh, poses):
    """Rotation that makes the floor horizontal and lets z point up. Not part of the report.

    A SLAM system starts in the frame of its first camera, but the room gate needs to know what is up. The most common
    direction of the surface normals near the mean upward direction of the camera is the one of floor, tables, ceiling."""
    up = -poses[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    normals = np.asarray(mesh.vertex_normals)
    normals = normals[np.isfinite(normals).all(1) & (np.linalg.norm(normals, axis=1) > 0.5)]
    normals = normals * np.where(normals @ up < 0, -1.0, 1.0)[:, None]
    normals = normals[normals @ up > math.cos(math.radians(50))]
    if len(normals) < 1000:
        raise SystemExit("too few horizontal surfaces to turn the mesh upright: use --keep-axes")
    rng = np.random.default_rng(0)
    some = normals[rng.choice(len(normals), min(len(normals), 20000), replace=False)]
    best = some[np.argmax((some[:1500] @ some.T > math.cos(math.radians(5))).sum(1))]
    for _ in range(20):
        best = normals[normals @ best > math.cos(math.radians(5))].mean(0)
        best /= np.linalg.norm(best)
    v = np.cross(best, [0.0, 0.0, 1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + best[2])


# ---------------------------------------------------------------------------------------------------------------------
# Room model and acceptance gate (Section 7 of the report, thresholds of its Table 4)
# ---------------------------------------------------------------------------------------------------------------------

DENSITY_2CM = 2500                      # vertices per square metre: the least that a mesh from 2 cm voxels can have


def span(values):
    """Distance between the 5th and the 95th percentile."""
    return float(np.subtract(*np.percentile(values, [95.0, 5.0]))) if len(values) > 1 else 0.0


def floor_area(points, cell=0.10):
    return float(len(np.unique(np.floor(points[:, :2] / cell).astype(np.int64), axis=0)) * cell * cell)


def histogram_peaks(values, bin_width, smoothing, prominence, share, distance):
    """Centres of the peaks in a smoothed histogram; peaks at the two ends count as well."""
    low, high = float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5))
    counts, edges = np.histogram(values, bins=np.arange(low, high + bin_width, bin_width))
    smooth = gaussian_filter1d(counts.astype(float), sigma=smoothing)
    peaks, _ = find_peaks(np.pad(smooth, 1), prominence=max(prominence, share * float(smooth.max())),
                          distance=distance)
    peaks = peaks[(peaks >= 1) & (peaks <= len(smooth))] - 1
    return [float(0.5 * (edges[p] + edges[p + 1])) for p in peaks]


def wall_planes(points, normals, axis):
    """Vertical planes across one axis of the room. "Persistent" planes are high and wide enough to be a wall."""
    mine = points[np.abs(normals[:, axis]) >= math.cos(math.radians(25.0))]
    planes = []
    if len(mine) < 100:
        return planes, mine
    for coordinate in histogram_peaks(mine[:, axis], 0.05, 1.2, 10.0, 0.025, 4):
        near = mine[np.abs(mine[:, axis] - coordinate) <= 0.08]
        if len(near) == 0:
            continue
        along, height = near[:, 1 - axis], near[:, 2]
        cells = len(np.unique(np.floor(np.column_stack([along / 0.15, height / 0.15])).astype(np.int64), axis=0))
        planes.append(dict(coordinate_m=coordinate, points=len(near), height_m=span(height), width_m=span(along),
                           persistent=bool(len(near) >= 250 and span(height) >= 1.50 and span(along) >= 1.20
                                           and cells >= 25)))
    return sorted(planes, key=lambda plane: plane["coordinate_m"]), mine


def outer_pair(planes):
    """The two outermost persistent planes, at least 2 m apart."""
    walls = [plane["coordinate_m"] for plane in planes if plane["persistent"]]
    return (walls[0], walls[-1]) if len(walls) >= 2 and walls[-1] - walls[0] >= 2.0 else None


def wall_evidence(points, axis, coordinate, low, high, floor, top):
    """How much of one side of the room was seen, and the class of this wall: strong, weak or unsupported."""
    near = points[np.abs(points[:, axis] - coordinate) <= 0.08]
    along, height = near[:, 1 - axis], near[:, 2]
    inside = (along >= low) & (along <= high) & (height >= floor + 0.10) & (height <= top)
    along, height = along[inside], height[inside]

    def seen(values, other, start, stop):
        """Share of 15 cm strips with at least 15 points that spread over at least 0.80 m in the other direction."""
        edges = np.arange(start, stop + 0.15, 0.15)
        strips = [other[(values >= a) & (values < b)] for a, b in zip(edges[:-1], edges[1:])]
        return float(np.mean([len(strip) >= 15 and span(strip) >= 0.80 for strip in strips])) if strips else 0.0

    if len(near) == 0:
        columns = rows = 0.0
    else:
        columns, rows = seen(along, height, low, high), seen(height, along, floor + 0.10, top)
    width, tall, side = span(along), span(height), high - low
    strong = len(along) >= 400 and tall >= 1.60 and columns >= 0.35 and rows >= 0.35 and width >= 0.50 * side
    weak = len(along) >= 1000 and tall >= 1.50 and columns >= 0.15 and rows >= 0.50 and width >= 0.30 * side
    return dict(evidence="strong" if strong else "weak" if weak else "unsupported", points=int(len(along)),
                columns_seen=columns, rows_seen=rows, width_m=width, height_m=tall)


def room_model(mesh, strict=False, any_density=False):
    """Room box with its evidence, or a refusal with the reasons. The mesh must be in metres, with z up.

    Answer: both pairs of opposite walls, floor seen on at least 15% of the box, one common wall direction, at least
    three strong walls and no unsupported one (strict: four strong walls). Without a ceiling only a floor plan is given.

    The evidence thresholds count vertices and were set for meshes from 2 cm voxels. A simplified mesh is therefore
    refused (an addition to the gate of the report): on such a mesh a wall can disappear and the box becomes too small."""
    mesh.compute_vertex_normals()
    points, normals = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    lengths = np.linalg.norm(normals, axis=1)
    keep = np.isfinite(points).all(1) & np.isfinite(normals).all(1) & (lengths > 1e-8)
    points, normals = points[keep], normals[keep] / lengths[keep, None]
    density = len(mesh.vertices) / max(mesh.get_surface_area(), 1e-9)
    result = dict(answer=False, kind=None, strict=strict, reasons=[], room=None, walls={}, floor_z_m=None, ceiling_z_m=None,
                  vertices_per_m2=density)
    if density < 0.95 * DENSITY_2CM and not any_density:
        result["reasons"].append(f"the mesh is too coarse, {density:.0f} vertices per m2; the thresholds were set for 2 cm voxels, "
                                 f"at least {DENSITY_2CM} per m2: use the mesh before it was simplified")
        return result, None

    # floor and ceiling
    flat = points[np.abs(normals[:, 2]) >= 0.85]
    if len(flat) < 100:
        result["reasons"].append("almost no horizontal surface was seen")
        return result, None
    levels = []
    for z in histogram_peaks(flat[:, 2], 0.03, 1.0, 5.0, 0.02, 3):
        near = flat[np.abs(flat[:, 2] - z) <= 0.05]
        if len(near):
            levels.append((float(np.median(near[:, 2])), len(near), floor_area(near)))
    levels.sort()
    floors = [level for level in levels if level[1] >= 300 and level[2] >= 1.0]
    if not floors:
        result["reasons"].append("no floor was seen")
        return result, None
    floor, _, seen_floor = floors[0]
    ceilings = [z for z, n, area in levels if 2.0 <= z - floor <= 3.5 and n >= 40 and area >= 0.20]
    ceiling = max(ceilings) if ceilings else None
    top = ceiling if ceiling is not None else floor + 2.50
    result.update(floor_z_m=floor, ceiling_z_m=ceiling)

    # common direction of the walls
    upright_part = (np.abs(normals[:, 2]) <= 0.35) & (points[:, 2] >= floor + 0.10) & (points[:, 2] <= top + 0.20)
    walls, directions = points[upright_part], normals[upright_part, :2]
    if len(walls) < 500:
        result["reasons"].append("almost no vertical surface was seen")
        return result, None
    size = np.linalg.norm(directions, axis=1)
    walls, directions = walls[size > 1e-8], directions[size > 1e-8] / size[size > 1e-8, None]
    angles = 4.0 * np.arctan2(directions[:, 1], directions[:, 0])
    cosine, sine = float(np.mean(np.cos(angles))), float(np.mean(np.sin(angles)))
    concentration, angle = math.hypot(cosine, sine), 0.25 * math.atan2(sine, cosine)
    turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    walls = np.column_stack([walls[:, :2] @ turn.T, walls[:, 2]])
    directions = directions @ turn.T
    result.update(wall_direction_deg=math.degrees(angle), wall_direction_concentration=concentration)

    # opposite walls
    (x_planes, x_points), (y_planes, y_points) = (wall_planes(walls, directions, axis) for axis in (0, 1))
    x, y = outer_pair(x_planes), outer_pair(y_planes)
    result.update(x_planes=x_planes, y_planes=y_planes)
    if x is None:
        result["reasons"].append("no pair of opposite walls across x")
    if y is None:
        result["reasons"].append("no pair of opposite walls across y")
    if x is None or y is None:
        return result, walls

    # evidence for each of the four walls
    result["walls"] = {
        "x_min": wall_evidence(x_points, 0, x[0], *y, floor, top), "x_max": wall_evidence(x_points, 0, x[1], *y, floor, top),
        "y_min": wall_evidence(y_points, 1, y[0], *x, floor, top), "y_max": wall_evidence(y_points, 1, y[1], *x, floor, top)}
    width, length = x[1] - x[0], y[1] - y[0]
    corners = np.array([[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]]) @ turn
    result["room"] = dict(x_min_m=x[0], x_max_m=x[1], y_min_m=y[0], y_max_m=y[1], width_m=width, length_m=length,
                          height_m=None if ceiling is None else ceiling - floor, area_m2=width * length,
                          floor_seen=float(seen_floor / max(width * length, 1e-12)), corners_in_mesh_frame=corners.tolist())
    classes = {name: wall["evidence"] for name, wall in result["walls"].items()}
    strong = sum(value == "strong" for value in classes.values())
    if concentration < 0.20:
        result["reasons"].append("the walls have no common direction")
    if result["room"]["floor_seen"] < 0.15:
        result["reasons"].append("the floor was seen on less than 15% of the box")
    if strong < 3:
        result["reasons"].append(f"only {strong} of 4 walls have strong evidence")
    for name, value in classes.items():
        if value == "unsupported":
            result["reasons"].append(f"wall {name} has no sufficient evidence")
        elif value == "weak" and strict:
            result["reasons"].append(f"wall {name} has only weak evidence")
    if not result["reasons"]:
        result.update(answer=True, kind="room" if ceiling is not None else "floor plan only, no ceiling was seen")
    return result, walls


def draw_room(result, walls, path):
    """Floor plan: grey = vertical surfaces seen from above, coloured lines = the four walls of the box."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = dict(strong="#0A9A6C", weak="#E07B1A", unsupported="#D6374A")
    low, high = walls[:, :2].min(0) - 0.3, walls[:, :2].max(0) + 0.3
    counts, _, _ = np.histogram2d(walls[:, 0], walls[:, 1], range=[[low[0], high[0]], [low[1], high[1]]],
                                  bins=np.ceil((high - low) / 0.02).astype(int))
    figure, ax = plt.subplots(figsize=(5.6, 5.0 * (high[1] - low[1]) / (high[0] - low[0]) + 1.1), dpi=160)
    ax.imshow(np.log1p(counts.T), origin="lower", extent=[low[0], high[0], low[1], high[1]], cmap="Greys")
    if result["room"]:
        r = result["room"]
        sides = dict(x_min=([r["x_min_m"]] * 2, [r["y_min_m"], r["y_max_m"]]), x_max=([r["x_max_m"]] * 2, [r["y_min_m"], r["y_max_m"]]),
                     y_min=([r["x_min_m"], r["x_max_m"]], [r["y_min_m"]] * 2), y_max=([r["x_min_m"], r["x_max_m"]], [r["y_max_m"]] * 2))
        used = set()
        for name, (xs, ys) in sides.items():
            kind = result["walls"][name]["evidence"]
            ax.plot(xs, ys, color=colours[kind], lw=3.5, alpha=0.85, solid_capstyle="round",
                    label=None if kind in used else f"{kind} evidence")
            used.add(kind)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
        title = f"{r['width_m']:.2f} x {r['length_m']:.2f} m" + (f", height {r['height_m']:.2f} m" if r["height_m"] else "")
        title = f"Room {title}" if result["answer"] else f"NO ANSWER (best candidate {title})"
    else:
        title = "NO ANSWER"
    ax.set_title(title, fontsize=12, fontweight="bold", pad=26 if result["room"] else 8)
    ax.set_xlabel("x along the walls (m)")
    ax.set_ylabel("y along the walls (m)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def room_box(result):
    """The accepted room as a closed box, in the frame of the mesh."""
    r = result["room"]
    top = result["ceiling_z_m"] if result["ceiling_z_m"] is not None else result["floor_z_m"] + 2.50
    corners = np.array(r["corners_in_mesh_frame"])
    vertices = np.vstack([np.column_stack([corners, np.full(4, z)]) for z in (result["floor_z_m"], top)])
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for k in range(4):
        n = (k + 1) % 4
        faces += [[k, n, n + 4], [k, n + 4, k + 4]]
    box = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    box.compute_vertex_normals()
    return box


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic recording for the demo (not part of the report)
# ---------------------------------------------------------------------------------------------------------------------

DEMO_ROOM, DEMO_SHRINK, DEMO_FRAMES = (5.0, 4.0, 2.7), 1.15, 36


def write_demo(folder):
    """A furnished room of 5.0 x 4.0 x 2.7 m, seen by a camera that walks round twice, as a folder in the TUM format.

    slam.txt imitates a SLAM system: it starts at the first camera, has small pose errors, and is 1.15 times too small."""
    rng = np.random.default_rng(7)
    folder = Path(folder)
    for name in ("rgb", "depth"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    width, length, height = DEMO_ROOM
    objects = [((0, 0, 0), DEMO_ROOM, (222, 214, 196)), ((0.0, 0.5, 0.0), (0.7, 2.1, 0.74), (150, 104, 66)),
               ((3.9, 0.0, 0.0), (5.0, 0.55, 1.9), (92, 122, 150)), ((1.4, 3.4, 0.0), (3.2, 4.0, 0.8), (140, 70, 70)),
               ((4.55, 2.2, 0.0), (5.0, 3.5, 1.1), (88, 130, 96)), ((0.15, 0.9, 0.74), (0.45, 1.5, 1.15), (40, 44, 52))]
    scene = o3d.t.geometry.RaycastingScene()
    for low, high, _ in objects:
        box = o3d.geometry.TriangleMesh.create_box(*np.subtract(high, low)).translate(low)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(box))
    colours = np.array([colour for _, _, colour in objects], float)
    patches, waves = rng.uniform(0.62, 1.0, (len(objects), 3, 64, 64)), rng.uniform(-9, 9, (6, 2))
    fx, fy, cx, cy = 525.0, 525.0, 319.5, 239.5
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3)
    times, poses = 1000.0 + np.arange(DEMO_FRAMES) / 2.0, []
    index = {name: open(folder / f"{name}.txt", "w", encoding="utf-8") for name in ("rgb", "depth")}
    for k, time in enumerate(times):
        yaw, loop = 4 * math.pi * k / DEMO_FRAMES, k >= DEMO_FRAMES / 2
        pitch = math.radians(16 if loop else -20)
        forward = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
        pose[:3, 3] = [width / 2 - 1.25 * math.cos(yaw), length / 2 - 0.95 * math.sin(yaw), 1.45 + 0.10 * math.sin(3 * yaw)]
        poses.append(pose)
        world = rays @ pose[:3, :3].T
        hit = scene.cast_rays(o3d.core.Tensor(np.column_stack([np.broadcast_to(pose[:3, 3], world.shape), world]), o3d.core.float32))
        z, which = hit["t_hit"].numpy().astype(float), hit["geometry_ids"].numpy().astype(int)
        normal = np.abs(hit["primitive_normals"].numpy())
        point, axis = pose[:3, 3] + z[:, None] * world, normal.argmax(1)
        flat = np.take_along_axis(point, np.array([[1, 2], [0, 2], [0, 1]])[axis], 1)
        cell = np.floor(flat / 0.35).astype(int) % 64
        shade = patches[which, axis, cell[:, 0], cell[:, 1]] * (1 + 0.05 * np.sin(2 * math.pi * flat @ waves.T).sum(1))
        colour = colours[which] * (shade * np.array([0.92, 0.84, 1.0])[axis])[:, None] + rng.normal(0, 2.0, (len(z), 3))
        depth = z + rng.normal(size=len(z)) * (0.0012 + 0.0019 * (z - 0.4) ** 2)          # noise of a first Kinect
        depth[(z < 0.4) | (z > 5.0)] = 0.0
        o3d.io.write_image(str(folder / f"rgb/{k:03d}.png"), o3d.geometry.Image(np.clip(colour, 0, 255).astype(np.uint8).reshape(480, 640, 3)))
        o3d.io.write_image(str(folder / f"depth/{k:03d}.png"), o3d.geometry.Image(np.round(depth * 5000).astype(np.uint16).reshape(480, 640)))
        for name, handle in index.items():
            handle.write(f"{time:.6f} {name}/{k:03d}.png\n")
    for handle in index.values():
        handle.close()
    poses = np.array(poses)
    write_trajectory(folder / "groundtruth.txt", times, poses, "true path of the synthetic camera, in metres")
    slam = np.linalg.inv(poses[0]) @ poses
    slam[:, :3, :3] = Rotation.from_rotvec(np.radians(0.2) * rng.normal(size=(len(slam), 3))).as_matrix() @ slam[:, :3, :3]
    slam[:, :3, 3] = (slam[:, :3, 3] + 0.005 * rng.normal(size=(len(slam), 3))) / DEMO_SHRINK
    write_trajectory(folder / "slam.txt", times, slam, f"imitated SLAM path: first camera is the origin, {DEMO_SHRINK} times too small")


# ---------------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------------

def command_scale(o):
    recording = Recording(o.sequence, o.intrinsics, o.depth_factor, o.max_depth)
    times, poses = read_trajectory(o.trajectory)
    frames = recording.frames(times, poses)
    dense = (len(frames) - 1) / max(frames[-1]["time"] - frames[0]["time"], 1e-9) > 3.5
    chosen = keyframes(frames) if dense else frames
    if o.max_keyframes:
        chosen = chosen[:o.max_keyframes]
    print(f"{len(times)} poses, {len(frames)} with a colour and a depth image, {len(chosen)} keyframes")
    if len(chosen) < 4:
        print("NO ANSWER: the camera hardly moves")
        return NO_ANSWER
    path = np.array([frame["pose"] for frame in chosen])
    path[:, :3, 3] /= o.shrink
    result = metric_scale([recording.image(frame) for frame in chosen], recording.camera, slam_pairs(path))
    result.update(sequence=str(o.sequence), trajectory=str(o.trajectory), shrink=o.shrink, keyframes=len(chosen))
    counts = f"{result['pairs_that_count']} of {result['pairs']} image pairs count, {result['pairs_needed']} are needed"
    if result["answer"]:
        low, high = result["middle_half"]
        print(f"ANSWER: multiply the trajectory by {result['factor']:.4f}")
        print(f"{counts}; the middle half of them lies between {low:.3f} and {high:.3f}")
    else:
        print(f"NO ANSWER: {counts}")
        print(f"not measured: {result['pairs_not_measured']}, moved less than 20 cm: {result['pairs_too_short']}, "
              f"only repeat their start value: {result['pairs_that_follow_their_start']}")
    if o.reference:
        reference_times, reference = read_trajectory(o.reference)
        match = [(pose, nearest(reference_times, frame["time"], 0.020)) for pose, frame in zip(path, chosen)]
        match = [(pose[:3, 3], reference[k][:3, 3]) for pose, k in match if k is not None]
        true = align(*(np.array(side) for side in zip(*match)))[0]
        result["reference_factor"] = true
        print(f"reference trajectory: {true:.4f}" + (f", error of the answer {100 * (result['factor'] / true - 1):+.2f}%" if result["answer"] else ""))
    if o.json:
        Path(o.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    if not result["answer"]:
        return NO_ANSWER
    metric = poses.copy()
    metric[:, :3, 3] *= result["factor"] / o.shrink
    write_trajectory(o.out, times, metric, f"metric trajectory: {Path(o.trajectory).name} multiplied by {result['factor'] / o.shrink:.6f}")
    print(f"saved: {o.out}")
    return 0


def command_fuse(o):
    recording = Recording(o.sequence, o.intrinsics, o.depth_factor, o.max_depth)
    times, poses = read_trajectory(o.trajectory)
    frames = recording.frames(times, poses)
    if o.keyframes:
        frames = keyframes(frames)
    frames = frames[:o.first] if o.first else frames
    mesh = fuse(recording, frames, o.voxel, 3 * o.voxel)
    text = "axes kept"
    if not o.keep_axes:
        turn = upright(mesh, np.array([frame["pose"] for frame in frames]))
        mesh.rotate(turn, center=(0, 0, 0))
        text = f"turned upright by {np.degrees(Rotation.from_matrix(turn).magnitude()):.1f} degrees"
    Path(o.out).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(o.out), mesh)
    print(f"{len(frames)} depth images fused: {len(mesh.vertices)} vertices, {text}\nsaved: {o.out}")
    return 0


def command_room(o):
    mesh = o3d.io.read_triangle_mesh(str(o.mesh))
    if mesh.is_empty():
        raise SystemExit(f"{o.mesh}: no mesh found")
    result, walls = room_model(mesh, o.strict, o.any_density)
    if result["vertices_per_m2"] > 2 * DENSITY_2CM:
        print(f"note: the mesh has {result['vertices_per_m2']:.0f} vertices per m2; the thresholds were set for 2 cm voxels and are easier to pass here")
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "room.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    saved = ["room.json"]
    if walls is not None:
        draw_room(result, walls, out / "room.png")
        saved.append("room.png")
    evidence = ", ".join(f"{name} {wall['evidence']}" for name, wall in result["walls"].items())
    if result["answer"]:
        r = result["room"]
        tall = f", height {r['height_m']:.2f} m" if r["height_m"] is not None else ""
        print(f"ANSWER ({result['kind']}): {r['width_m']:.2f} x {r['length_m']:.2f} m{tall}, floor {r['area_m2']:.2f} m2\nwalls: {evidence}")
        o3d.io.write_triangle_mesh(str(out / "room_box.ply"), room_box(result))
        saved.append("room_box.ply")
    else:
        print("NO ANSWER: " + "; ".join(result["reasons"]) + (f"\nwalls: {evidence}" if evidence else ""))
    print("saved: " + ", ".join(str(out / name) for name in saved))
    return 0 if result["answer"] else NO_ANSWER


def command_demo(o):
    out = Path(o.out)
    print(f"Synthetic recording: a room of {' x '.join(map(str, DEMO_ROOM))} m, {DEMO_FRAMES} images, SLAM path {DEMO_SHRINK} times too small\n")
    write_demo(out)
    codes = []
    for text, line in (
            ("1. Metric scale", f"scale --sequence {out} --trajectory {out}/slam.txt --reference {out}/groundtruth.txt --out {out}/metric.txt"),
            ("2. Surface", f"fuse --sequence {out} --trajectory {out}/metric.txt --out {out}/mesh.ply"),
            ("3. Room model, whole walk", f"room --mesh {out}/mesh.ply --out {out}/room"),
            ("4. The same after the first 6 images only: too little was seen", f"fuse --sequence {out} --trajectory {out}/metric.txt --first 6 --out {out}/mesh_6.ply"),
            ("", f"room --mesh {out}/mesh_6.ply --out {out}/room_6")):
        print((f"{text}\n" if text else "") + f"$ python interior_slam.py {line}", flush=True)
        codes.append(main(line.split()))
        print(flush=True)
    expected = codes == [0, 0, 0, 0, NO_ANSWER]
    print("The demo ran as expected." if expected else f"Unexpected result, exit codes {codes}: please check the installed versions.")
    return 0 if expected else 1


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, function, text):
        command = commands.add_parser(name, help=text, description=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        command.set_defaults(function=function)
        return command

    c = add("demo", command_demo, "make a synthetic recording and run the three steps on it")
    c.add_argument("--out", default="demo", help="folder for the recording and the results (about 70 MB)")
    scale = add("scale", command_scale, "metric scale of a SLAM trajectory, or NO ANSWER")
    fusion = add("fuse", command_fuse, "surface mesh from the depth images and a metric trajectory")
    for c in (scale, fusion):
        c.add_argument("--sequence", required=True, help="folder with rgb.txt, depth.txt and the images")
        c.add_argument("--trajectory", required=True, help="camera path, TUM format, camera to world")
        c.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"), default=[525.0, 525.0, 319.5, 239.5], help="camera matrix in pixels")
        c.add_argument("--depth-factor", type=float, default=5000.0, help="depth image value of one metre")
        c.add_argument("--max-depth", type=float, default=5.0, help="ignore depth beyond this distance in metres")
    scale.add_argument("--out", default="metric.txt", help="file for the metric trajectory")
    scale.add_argument("--json", help="file for all numbers, pair by pair")
    scale.add_argument("--reference", help="motion-capture trajectory, only to print the error")
    scale.add_argument("--shrink", type=float, default=1.0, help="test: divide the trajectory by this number first")
    scale.add_argument("--max-keyframes", type=int, default=0, help="use only the first keyframes (0: all)")
    fusion.add_argument("--out", default="mesh.ply", help="file for the mesh")
    fusion.add_argument("--voxel", type=float, default=0.02, help="voxel size in metres; the truncation is three voxels")
    fusion.add_argument("--first", type=int, default=0, help="use only the first images (0: all)")
    fusion.add_argument("--keyframes", action="store_true", help="fuse only one image for every 0.30 m or 25 degrees")
    fusion.add_argument("--keep-axes", action="store_true", help="do not turn the mesh upright; z of the trajectory points up already")
    c = add("room", command_room, "room model from a mesh in metres with z up, or NO ANSWER")
    c.add_argument("--mesh", required=True, help="mesh file, for example the output of fuse")
    c.add_argument("--out", default="room", help="folder for the results")
    c.add_argument("--strict", action="store_true", help="answer only if all four walls have strong evidence")
    c.add_argument("--any-density", action="store_true", help="accept a mesh that is coarser than the tested ones (not recommended)")
    o = parser.parse_args(arguments)
    return o.function(o)


if __name__ == "__main__":
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    sys.exit(main())
