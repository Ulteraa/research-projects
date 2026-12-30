"""Shared functions of the ETH3D experiments: reference cameras, laser scans, visibility, pose errors."""
import json, os, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get("ETH3D", "data/eth3d"); WORK = os.environ.get("EXT_WORK", os.path.join(H, "work"))      # scenes; large intermediate files
OUTDOOR = ("courtyard", "electro", "facade", "meadow", "playground", "terrace"); SCENES = sorted(OUTDOOR + ("delivery_area", "kicker", "office", "pipes", "relief", "relief_2", "terrains"))


def qmat(q): w, x, y, z = q / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Scene:
    """Reference model of a scene: K (3x3), size, and world-to-camera [R|t] for every image, in the order of the file names."""
    def __init__(s, name):
        s.name = name; s.root = f"{DATA}/{name}"; cal = f"{s.root}/dslr_calibration_undistorted"; cams = {}
        for l in open(f"{cal}/cameras.txt"):
            if l[0] != "#": v = l.split(); assert v[1] == "PINHOLE"; f = list(map(float, v[4:])); cams[v[0]] = (int(v[2]), int(v[3]), np.array([[f[0], 0, f[2]], [0, f[1], f[3]], [0, 0, 1.0]]))
        L = [l for l in open(f"{cal}/images.txt") if l[0] != "#"]; im = []
        for l in L[::2]: v = l.split(); im.append((v[9], qmat(np.array(v[1:5], float)), np.array(v[5:8], float), v[8]))
        im.sort(key=lambda v: v[0]); s.names = [os.path.basename(v[0]) for v in im]; s.R = np.stack([v[1] for v in im]); s.t = np.stack([v[2] for v in im]); s.K = np.stack([cams[v[3]][2] for v in im]); s.size = [cams[v[3]][:2] for v in im]; s.C = np.stack([-a.T @ b for a, b in zip(s.R, s.t)])

    def path(s, i): return f"{s.root}/images/dslr_images_undistorted/{s.names[i]}"

    def scan(s, voxel=0.0, seed=0, keep=None):
        """Laser points of all scans in the world frame of the cameras."""
        import open3d as o3d
        P = []
        for m in ET.parse(f"{s.root}/dslr_scan_eval/scan_alignment.mlp").getroot().iter("MLMesh"):
            T = np.array(m.find("MLMatrix44").text.split(), float).reshape(4, 4); c = o3d.io.read_point_cloud(f"{s.root}/dslr_scan_eval/{m.get('filename')}"); c.transform(T); P.append(c)
        c = P[0]
        for q in P[1:]: c += q
        if voxel: c = c.voxel_down_sample(voxel)
        X = np.asarray(c.points)
        if keep and len(X) > keep: X = X[np.random.default_rng(seed).choice(len(X), keep, replace=False)]
        return X


def project(X, R, t, K): Y = X @ R.T + t; z = Y[:, 2]; u = Y @ K.T; return u[:, 0] / u[:, 2], u[:, 1] / u[:, 2], z


def zbuffer(X, R, t, K, size, w):
    """Reference depth at width w from the laser points: nearest point per pixel, leaks at depth edges removed. Returns depth (nan = none) and the scaled K."""
    s = w / size[0]; h = int(round(size[1] * s)); Q = K.copy(); Q[0] *= s; Q[1] *= h / size[1]; u, v, z = project(X, R, t, Q); m = (z > 0.1) & (u >= 0) & (v >= 0) & (u < w) & (v < h); i = v[m].astype(int) * w + u[m].astype(int); d = np.full(h * w, np.inf); np.minimum.at(d, i, z[m]); d = d.reshape(h, w)
    from scipy.ndimage import minimum_filter
    lo = minimum_filter(d, 3); d[(d > lo * 1.05) | ~np.isfinite(d)] = np.nan; return d, Q


def angle(R): return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def pair_errors(R, t, Rg, tg, ok):
    """Relative rotation error and error of the direction between two cameras, for every pair; pairs with a missing camera get 180 degrees."""
    n = len(Rg); E = []
    for i in range(n):
        for j in range(i + 1, n):
            if not (ok[i] and ok[j]): E.append((180.0, 180.0)); continue
            A, B = R[j] @ R[i].T, Rg[j] @ Rg[i].T; a, b = t[j] - A @ t[i], tg[j] - B @ tg[i]; c = np.clip(a @ b / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)), -1, 1); E.append((float(angle(A @ B.T)), float(np.degrees(np.arccos(c)))))
    return np.array(E)


def sim3(X, Y):
    """Similarity that maps X to Y (least squares)."""
    x, y = X.mean(0), Y.mean(0); U, D, V = np.linalg.svd((Y - y).T @ (X - x) / len(X)); S = np.diag([1, 1, np.sign(np.linalg.det(U @ V))]); R = U @ S @ V; s = np.trace(np.diag(D) @ S) / ((X - x) ** 2).sum(1).mean(); return s, R, y - s * R @ x


def centre_error(C, Cg): s, R, t = sim3(C, Cg); e = np.linalg.norm(s * C @ R.T + t - Cg, axis=1); return s, R, t, e
