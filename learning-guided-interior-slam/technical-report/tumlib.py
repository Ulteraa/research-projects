"""Shared helpers. Association limits, camera model, odometry call, pair checks, fusion settings and the
surface metric are the ones of the project scripts (learning-guided-interior-slam/src)."""
import bisect, os
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DATA = os.environ.get("TUM_DATA", "data/tum")
DEFAULT_K = tuple(float(v) for v in os.environ.get("CAMERA_K", "525.0,525.0,319.5,239.5").split(","))          # 525 is used by all depth steps of the project; CAMERA_K is set only for the rooms of ICL-NUIM (E6)
CALIB_K = {"1": (517.3, 516.5, 318.6, 255.3), "3": (535.4, 539.2, 320.1, 247.6)}   # per-camera values of the data set


def _index(path, n=2):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#"):
            f = line.split()
            if len(f) >= n:
                out.append((float(f[0]), f[1:] if n > 2 else f[1]))
    return sorted(out, key=lambda x: x[0])


def _near(rec, times, t, lim):
    i = bisect.bisect_left(times, t)
    c = [j for j in (i - 1, i) if 0 <= j < len(rec)]
    if not c:
        return None
    j = min(c, key=lambda k: abs(times[k] - t))
    return rec[j] if abs(times[j] - t) <= lim else None


def pose(v):
    T = np.eye(4); T[:3, :3] = Rotation.from_quat(v[3:7]).as_matrix(); T[:3, 3] = v[:3]
    return T


class Seq:
    """RGB frames with a depth image within 30 ms and a motion-capture pose within 20 ms."""
    def __init__(self, name):
        self.name = name; self.root = f"{DATA}/rgbd_dataset_{name}"; self.cam = name[len("freiburg")]
        rgb, dep = _index(f"{self.root}/rgb.txt"), _index(f"{self.root}/depth.txt")
        gt = [(t, np.array([float(x) for x in v[:7]])) for t, v in _index(f"{self.root}/groundtruth.txt", 8)]
        td, tg = [d[0] for d in dep], [g[0] for g in gt]
        self.frames = []
        for t, f in rgb:
            d, g = _near(dep, td, t, 0.030), _near(gt, tg, t, 0.020)
            if d and g:
                self.frames.append(dict(t=t, rgb=f"{self.root}/{f}", depth=f"{self.root}/{d[1]}", T=pose(g[1])))

    def at(self, times):
        ts = [f["t"] for f in self.frames]
        return [self.frames[int(np.argmin(np.abs(np.array(ts) - t)))] for t in times]

    def keyframes(self, dt=0.30, dr=25.0):
        """Motion rule: a new keyframe after dt metres or dr degrees."""
        K = [self.frames[0]]
        for f in self.frames[1:]:
            R = K[-1]["T"][:3, :3].T @ f["T"][:3, :3]
            if np.linalg.norm(f["T"][:3, 3] - K[-1]["T"][:3, 3]) >= dt or np.degrees(Rotation.from_matrix(R).magnitude()) >= dr:
                K.append(f)
        return K


def rgbd(f, intensity=False):
    return o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.io.read_image(f["rgb"]), o3d.io.read_image(f["depth"]),
        depth_scale=5000.0, depth_trunc=5.0, convert_rgb_to_intensity=intensity)


def camera(K=DEFAULT_K):
    return o3d.camera.PinholeCameraIntrinsic(640, 480, *K)


JAC = o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()
OPT = o3d.pipelines.odometry.OdometryOption()


def pair_scale(src, dst, cam, E):
    """One motion pair: SLAM motion E (source to target), metric motion from RGB-D odometry started at E."""
    b = float(np.linalg.norm(E[:3, 3]))
    if not 0.04 <= b <= 1.50:
        return None
    ok, M, _ = o3d.pipelines.odometry.compute_rgbd_odometry(src, dst, cam, E, JAC, OPT)
    if not ok:
        return None
    M = np.asarray(M)
    if not np.isfinite(M).all():                       # the solver can return NaN; such a pair is rejected
        return None
    a, m = E[:3, 3], M[:3, 3]; bm = float(np.linalg.norm(m))
    rot = np.degrees(Rotation.from_matrix(M[:3, :3] @ E[:3, :3].T).magnitude())
    cos = float(a @ m / (b * max(bm, 1e-12))); q = float(a @ m / (a @ a))
    good = 0.04 <= bm <= 2.0 and rot <= 15.0 and cos >= 0.75 and 0.5 <= q <= 2.0
    return dict(b=b, bm=bm, rot=float(rot), cos=cos, q=q, ok=bool(good), M=M)


def robust_scale(q):
    """Median, then a cut at max(0.08, 3 * 1.4826 * MAD), then the median again."""
    q = np.asarray(q, float)
    if len(q) < 3:
        return np.nan, len(q)
    m = np.median(q); mad = np.median(np.abs(q - m)); keep = np.abs(q - m) <= max(0.08, 3 * 1.4826 * mad)
    return (float(np.median(q[keep])) if keep.sum() >= 3 else np.nan), int(keep.sum())


def rigid(src, dst, scale=False):
    ms, md = src.mean(0), dst.mean(0); S, D = src - ms, dst - md
    U, w, Vt = np.linalg.svd(D.T @ S / len(src)); C = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        C[2, 2] = -1
    R = U @ C @ Vt; s = float((w * np.diag(C)).sum() / (S ** 2).sum(1).mean()) if scale else 1.0
    t = md - s * R @ ms; e = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
    return s, R, t, float(np.sqrt((e ** 2).mean()))


def fuse(frames, poses, K=DEFAULT_K, voxel=0.02, trunc=0.06):
    vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, volume_unit_resolution=16, depth_sampling_stride=1)
    cam = camera(K)
    for f, T in zip(frames, poses):
        vol.integrate(rgbd(f), cam, np.linalg.inv(T))
    m = vol.extract_triangle_mesh()
    m.remove_duplicated_vertices(); m.remove_duplicated_triangles(); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    return m


def sample(mesh, seed, n=100_000):
    o3d.utility.random.seed(seed)
    return np.asarray(mesh.sample_points_uniformly(n).points)


def surface(p, q):
    d = np.concatenate([cKDTree(q).query(p, workers=1)[0], cKDTree(p).query(q, workers=1)[0]])
    return dict(rmse=float(np.sqrt((d ** 2).mean())), median=float(np.median(d)), p95=float(np.percentile(d, 95)), in2=float((d < 0.02).mean()))
