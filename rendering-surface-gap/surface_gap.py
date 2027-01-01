#!/usr/bin/env python3
"""How far can the surface of a Gaussian-splatting model move before the images notice?

    shift   first of all: do the renderings lie where the photographs are? A wrong camera model moves them
    width   before the training: the largest displacement that the images cannot exclude, for colours of degree 0 to 3
    steps   during the training: can an image limit and a geometry limit be met together? Two trial steps answer it
    read    after the training: where the model's own renderings place the surface, for every splat
    mesh    a triangle mesh through the points that read has found
    demo    shift, width, steps and read on the files of this folder, no download

The commands belong to Sections 7.5, 5.2, 7.2 and 6.3 of the report "The Rendering-Surface Gap in Gaussian Splatting".
They need NumPy, SciPy and OpenCV, Matplotlib for the pictures, and Open3D for the mesh.

Conventions: a camera looks along its third axis, x points to the right and y down. Pixel (0, 0) has its centre at
(0.5, 0.5). Lengths are in the unit of the cameras; --unit-mm gives this unit in millimetres for the output.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
IMAGES = (".png", ".jpg", ".jpeg")


# ---------------------------------------------------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Camera:
    """A pinhole camera. R turns world axes into camera axes (rows: right, down, forward); eye is its place."""
    name: str
    R: np.ndarray
    eye: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    note: str = ""                                                                # a key of NOTES

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel positions (n, 2) and depths (n) of the points X."""
        p = (X - self.eye) @ self.R.T
        z = np.where(np.abs(p[:, 2]) < 1e-9, 1e-9, p[:, 2])
        return np.stack([self.fx * p[:, 0] / z + self.cx, self.fy * p[:, 1] / z + self.cy], 1), p[:, 2]

    def sees(self, X: np.ndarray) -> np.ndarray:
        """Which of the points X lie in front of the camera and inside its image."""
        uv, z = self.project(X)
        return (z > 0) & (uv > 0).all(1) & (uv < (self.width, self.height)).all(1)

    def resized(self, width: int, height: int) -> "Camera":
        """The same camera for images of another size. An image with other proportions does not fit."""
        a, b = width / self.width, height / self.height
        if abs(a / b - 1) > 0.01:
            sys.exit(f"{self.name}: the image has {width} x {height} pixels and its camera {self.width} x {self.height}. "
                     "If the images were cropped, give the cameras of the cropped images.")
        return replace(self, fx=self.fx * a, cx=self.cx * a, fy=self.fy * b, cy=self.cy * b, width=width, height=height)


NOTES = dict(centre="NOTE: the camera file has no optical centre, so the middle of the image is used. This is right for renderings of\n"
                    "      3D Gaussian Splatting and perhaps wrong for photographs and other programs; calibrated cameras avoid it.",
             lens="WARNING: this camera file has lens distortion, which is not used here. Undistort the images first and give the new cameras.")


def remarks(cams: list[Camera]) -> list[str]:
    """What the user must know about the camera file."""
    return [NOTES[k] for k in NOTES if any(c.note == k for c in cams)]


def label(name: str) -> str:
    """The name of an image without its ending. Folders stay, because two folders can hold images of the same name."""
    p = PurePosixPath(str(name).replace("\\", "/"))
    return str(p.with_suffix("") if p.suffix.lower() in IMAGES else p)


def _from_splatting(rows: list) -> list[Camera]:
    """cameras.json as 3D Gaussian Splatting writes it. The file has no optical centre, so it is the middle."""
    return [Camera(label(c["img_name"]), np.array(c["rotation"], float).T, np.array(c["position"], float), c["fx"], c["fy"],
                   c["width"] / 2, c["height"] / 2, c["width"], c["height"], "centre") for c in rows]


def _from_transforms(data: dict, folder: Path) -> list[Camera]:
    """transforms.json of NeRF and Nerfstudio: camera to world, y up and z backwards."""
    out = []
    for f in data["frames"]:
        get = lambda key: f.get(key, data.get(key))
        w, h = get("w"), get("h")
        if w is None:
            file = next((p for p in (folder / f["file_path"], folder / (f["file_path"] + ".png")) if p.is_file()), None)
            if file is None:
                sys.exit(f"{f['file_path']}: no size in transforms.json and no image to read it from")
            h, w = cv2.imread(str(file), cv2.IMREAD_UNCHANGED).shape[:2]
        if not (get("fl_x") or get("camera_angle_x")):
            sys.exit(f"{f['file_path']}: no focal length (fl_x or camera_angle_x) in transforms.json")
        fx = get("fl_x") or 0.5 * w / math.tan(0.5 * get("camera_angle_x"))
        T = np.array(f["transform_matrix"], float)
        cx, cy = get("cx"), get("cy")
        note = "lens" if any(get(k) for k in ("k1", "k2", "k3", "k4", "p1", "p2")) else "centre" if cx is None or cy is None else ""
        out.append(Camera(label(f["file_path"]), (T[:3, :3] * (1, -1, -1)).T, T[:3, 3], fx, get("fl_y") or fx,
                          w / 2 if cx is None else cx, h / 2 if cy is None else cy, int(w), int(h), note))
    return out


# number of parameters of the camera models of COLMAP, in the order of their identifiers
_COLMAP = [("SIMPLE_PINHOLE", 3), ("PINHOLE", 4), ("SIMPLE_RADIAL", 4), ("RADIAL", 5), ("OPENCV", 8), ("OPENCV_FISHEYE", 8),
           ("FULL_OPENCV", 12), ("FOV", 5), ("SIMPLE_RADIAL_FISHEYE", 4), ("RADIAL_FISHEYE", 5), ("THIN_PRISM_FISHEYE", 12)]


def _from_colmap(folder: Path) -> list[Camera]:
    """cameras and images of a COLMAP model, binary or text. Lens distortion is not used: undistort the images first."""
    lens, views = {}, []
    if (folder / "cameras.bin").exists():
        b = (folder / "cameras.bin").read_bytes()
        at = 8
        for _ in range(struct.unpack_from("<Q", b)[0]):
            key, model, w, h = struct.unpack_from("<iiQQ", b, at)
            if model >= len(_COLMAP):
                sys.exit(f"{folder}: camera model {model} of COLMAP is not known here. Undistort the images first.")
            name, n = _COLMAP[model]
            lens[key] = (name, w, h, struct.unpack_from(f"<{n}d", b, at + 24))
            at += 24 + 8 * n
        b = (folder / "images.bin").read_bytes()
        at = 8
        for _ in range(struct.unpack_from("<Q", b)[0]):
            v = struct.unpack_from("<i7di", b, at)
            end = b.index(b"\0", at + 64)
            views.append((v[1:5], v[5:8], v[8], b[at + 64:end].decode()))
            at = end + 9 + 24 * struct.unpack_from("<Q", b, end + 1)[0]
    else:
        for line in (folder / "cameras.txt").read_text().splitlines():
            if line.strip() and line[0] != "#":
                key, name, w, h, *par = line.split()
                lens[int(key)] = (name, int(w), int(h), tuple(map(float, par)))
        rows = [x for x in (folder / "images.txt").read_text().splitlines() if not x.startswith("#")]
        for line in rows[::2]:                                                    # every second line lists 2D points
            if line.strip():
                v = line.split()
                views.append((tuple(map(float, v[1:5])), tuple(map(float, v[5:8])), int(v[8]), " ".join(v[9:])))
    out = []
    for (w, x, y, z), t, key, name in views:
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        model, W, H, par = lens[key]
        one = model.startswith(("SIMPLE", "RADIAL"))                                  # one focal length for both axes
        fx, fy, cx, cy = (par[0], *par[:3]) if one else par[:4]
        note = "lens" if "FISHEYE" in model or any(par[3 if one else 4:]) else ""
        out.append(Camera(label(name), R, -R.T @ np.array(t), fx, fy, cx, cy, int(W), int(H), note))
    return out


def load_cameras(path: str | Path) -> list[Camera]:
    """Cameras from cameras.json (3D Gaussian Splatting), transforms.json (NeRF, Nerfstudio) or a COLMAP folder."""
    path = Path(path)
    if path.name in ("cameras.bin", "cameras.txt", "images.bin", "images.txt"):
        path = path.parent
    if path.is_dir():
        for folder in (path, path / "sparse" / "0", path / "sparse"):
            if (folder / "cameras.bin").exists() or (folder / "cameras.txt").exists():
                return sorted(_from_colmap(folder), key=lambda c: c.name)
        sys.exit(f"{path}: no cameras.bin or cameras.txt here or in sparse/0")
    try:
        data = json.loads(path.read_text())
        cams = _from_transforms(data, path.parent) if isinstance(data, dict) and "frames" in data else _from_splatting(data)
    except (ValueError, KeyError, TypeError):
        sys.exit(f"{path}: not a camera file. Give cameras.json, transforms.json or the folder of a COLMAP model.")
    return sorted(cams, key=lambda c: c.name)


def split(cams: list[Camera], every: int) -> list[Camera]:
    """Training cameras if every n-th image, in the order of the names, is a test image (--eval of 3DGS: 8)."""
    return [c for i, c in enumerate(cams) if not every or i % every]


def common_point(cams: list[Camera]) -> tuple[np.ndarray, np.ndarray]:
    """The point nearest to all optical axes, and the unit directions from it to the cameras."""
    d = np.array([c.R[2] for c in cams])
    C = np.array([c.eye for c in cams])
    P = np.eye(3) - d[:, :, None] * d[:, None, :]
    X = np.linalg.solve(P.sum(0), (P @ C[..., None]).sum(0)[:, 0])
    return X, (C - X) / np.linalg.norm(C - X, axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------------------------------------
# width: what the images cannot exclude
# ---------------------------------------------------------------------------------------------------------------------
def harmonics(d: np.ndarray, degree: int) -> np.ndarray:
    """Real spherical harmonics of the unit directions d, in the order of 3D Gaussian Splatting: (n, (degree + 1)^2)."""
    x, y, z = d.T
    H = [np.full_like(x, 0.28209479177387814)]
    if degree > 0:
        H += [-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x]
    if degree > 1:
        k = 1.0925484305920792
        H += [k * x * y, -k * y * z, 0.31539156525252005 * (3 * z * z - 1), -k * x * z, 0.5 * k * (x * x - y * y)]
    if degree > 2:
        a, b = 0.5900435899266435, 0.4570457994644658
        H += [-a * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z, -b * y * (5 * z * z - 1),
              0.3731763325901154 * z * (5 * z * z - 3), -b * x * (5 * z * z - 1), 1.445305721320277 * z * (x * x - y * y),
              -a * x * (x * x - 3 * y * y)]
    return np.stack(H, 1)


def unit(a: np.ndarray) -> np.ndarray:
    """Values from 0 to 1 of an image in 8 or 16 bits. Other values stay as they are."""
    return a.astype(np.float32) / (np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1)


def read_image(file: str | Path, raw: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """An image as RGB from 0 to 1, and its alpha channel if it has one. raw: with the whole numbers of the file, to save memory."""
    I = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if I is None:
        sys.exit(f"{file}: cannot be read as an image")
    I = np.repeat(I[..., None], 3, 2) if I.ndim == 2 else I
    top = float(np.iinfo(I.dtype).max)
    C, A = I[..., 2::-1], I[..., 3] if I.shape[2] == 4 else None
    return (C, A) if raw else (C.astype(np.float64) / top, None if A is None else A / top)


def wide_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur with a large sigma, made on a reduced image."""
    k, (h, w) = max(1, int(sigma / 8)), a.shape[:2]
    small = cv2.GaussianBlur(cv2.resize(a, (-(-w // k), -(-h // k)), interpolation=cv2.INTER_AREA), (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def variogram(images: list[np.ndarray], masks: list[np.ndarray | None], lags: int = 80, shading: float = 60.0) -> np.ndarray:
    """Half the mean squared difference of two pixels at the distances 0 ... lags (rows and columns, all channels).

    Slow changes of the brightness (shading) are removed first with a wide blur, because they are not texture. The sums over
    all pairs of pixels inside the mask are correlations: sum w w' (I - I')^2 = sum (w I^2) w' + w (w' I'^2) - 2 (w I)(w' I')."""
    total = np.zeros(lags + 1)
    for I, M in zip(images, masks):
        w = np.ones(I.shape[:2]) if M is None else M.astype(float)
        I = (I - wide_blur(I * w[..., None], shading) / np.maximum(wide_blur(w, shading), 1e-6)[..., None]) * w[..., None]
        for axis in (0, 1):
            n = cv2.getOptimalDFTSize(w.shape[axis] + lags)
            W, S, *C = (np.fft.rfft(a, n, axis=axis) for a in (w, (I ** 2).sum(2), I[..., 0], I[..., 1], I[..., 2]))
            pair = lambda a, b: np.fft.irfft((a.conj() * b).sum(1 - axis), n)[:lags + 1]
            pairs = pair(W, W)
            if pairs.min() < 1:
                sys.exit(f"The photographs, or the object in them, are smaller than {lags} pixels.")
            total += 0.5 * (pair(S, W) + pair(W, S) - 2 * sum(pair(c, c) for c in C)) / pairs / 3 / (2 * len(images))
    return total - total[0]


def white_background(I: np.ndarray) -> np.ndarray:
    """Mask of an object in front of a white background."""
    k = np.ones((9, 9), np.uint8)
    return cv2.erode(cv2.morphologyEx((I.min(2) < 0.97).astype(np.uint8), cv2.MORPH_CLOSE, k), k) > 0


class Width:
    """The best colours for a displaced surface point, in closed form.

    A point with the normal n is displaced by D. Camera i then needs the colour t(x + D p_i), where p_i is the slope of its
    ray. For a texture with the variogram g, the best colours from the harmonics of degree q leave the squared error

        e^2(D) = - 1/m  sum_ij N_ij g(D |p_i - p_j|),     N = I - (projection onto the harmonics at the m cameras).
    """

    def __init__(self, cams: list[Camera], point: np.ndarray, normal: np.ndarray, gamma: np.ndarray, pixels: float, max_angle=70.0):
        """gamma: variogram of the texture in pixels; pixels: pixels per unit of length on the surface."""
        v = np.array([c.eye for c in cams]) - point
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        self.angles = np.degrees(np.arccos(np.clip(v @ normal, -1, 1)))
        v = v[self.angles < max_angle]
        if len(v) < 2:
            sys.exit(f"{len(v)} cameras see the point under at most {max_angle:g} degrees. Check --point and --normal.")
        side = np.cross(normal, np.eye(3)[np.abs(normal).argmin()])
        side /= np.linalg.norm(side)
        z = v @ normal
        self.slopes = np.stack([v @ side, v @ np.cross(normal, side)], 1) / z[:, None]
        self.point, self.normal, self.m, self.pixels = point, normal, len(v), pixels
        self.apart = np.linalg.norm(self.slopes[:, None] - self.slopes[None], axis=2)
        self.lags = len(gamma) - 1
        h = np.arange(self.lags + 1)
        self.gamma = CubicSpline(np.r_[-h[::-1], h[1:]], np.r_[gamma[::-1], gamma[1:]])      # even, so smooth at zero
        self.N = []
        for q in range(4):
            U, s, _ = np.linalg.svd(harmonics(v, q), full_matrices=False)
            U = U[:, s > 1e-9 * s[0]]
            self.N.append(np.eye(self.m) - U @ U.T if self.m > U.shape[1] else None)

    def left(self, q: int) -> float:
        """Share of the first-order signal that the best colours of degree q leave, compared with degree zero."""
        f = lambda N: math.sqrt(max(np.trace(self.slopes.T @ N @ self.slopes), 0.0))
        return 0.0 if self.N[q] is None else f(self.N[q]) / f(self.N[0])

    def error(self, D: float, q: int) -> float:
        """Root-mean-square image error for the displacement D and the best colours of degree q."""
        if self.N[q] is None:
            return 0.0
        g = self.gamma(np.minimum(abs(D) * self.pixels * self.apart, self.lags))
        return math.sqrt(max(-(self.N[q] * g).sum() / self.m, 0.0))

    def hidden(self, error: float, q: int, reach: float = 30.0) -> float:
        """Largest displacement whose image error stays below `error`; infinite beyond `reach` pixels."""
        D = np.geomspace(1e-3, reach, 120) / self.pixels
        e = np.array([self.error(d, q) for d in D])
        over = np.nonzero(e > error)[0]
        if not len(over):
            return math.inf
        if over[0] == 0:
            return D[0] * error / e[0]
        a, b = D[over[0] - 1], D[over[0]]
        for _ in range(40):
            c = math.sqrt(a * b)
            a, b = (a, c) if self.error(c, q) > error else (c, b)
        return a


def width(cams: list[Camera], images: list[np.ndarray], masks: list, hold_out=0, point=None, normal=None, max_angle=70.0) -> list[Width]:
    """Width at the point that the cameras look at, or at a given one. Only cameras that see this point count. Without a normal, the surface
    faces their mean direction. If they stand all around, there is no such direction; then up to 24 normals are used, one towards a camera each."""
    X = common_point(cams)[0] if point is None else np.asarray(point, float)
    used, cams = ([c for c in group if c.sees(X[None])[0]] for group in (split(cams, hold_out), cams))
    if len(used) < 2:
        sys.exit("The cameras do not look at a common point. Give a point of the surface with --point X Y Z." if point is None else
                 f"Cameras that see this point: {len(used)}. Is it in the unit of the cameras?")
    v = np.array([c.eye for c in cams]) - X
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    mean = v.mean(0)
    if normal is not None:
        normals = [np.asarray(normal, float) / np.linalg.norm(normal)]
    elif np.linalg.norm(mean) > 0.5:
        normals = [mean / np.linalg.norm(mean)]
    else:
        normals = list(v[:: -(-len(v) // 24)])
    far = float(np.mean([np.linalg.norm(c.eye - X) for c in cams]))
    pixels = float(np.mean([c.fx * images[0].shape[1] / c.width for c in cams])) / far
    gamma = variogram(images, masks)
    if not gamma[60:].mean() > 1e-6:
        sys.exit("The photographs have no texture (inside the mask), so they cannot show a displacement.")
    return [Width(used, X, n, gamma, pixels, max_angle) for n in normals]


def cmd_width(a) -> int:
    cams = load_cameras(a.cameras)
    data = [read_image(f) for f in a.image]
    sizes = sorted({I.shape[1::-1] for I, _ in data})
    if len(sizes) > 1:
        sys.exit(f"The photographs have different sizes: {', '.join(f'{w} x {h}' for w, h in sizes)}. Give photographs of one size.")
    min(cams, key=lambda c: abs(sizes[0][0] * c.height / (sizes[0][1] * c.width) - 1)).resized(*sizes[0])                # stops if no camera has these proportions
    masks = [white_background(I) if a.white_background else (None if A is None else A > 0.5) for I, A in data]
    W = width(cams, [I for I, _ in data], masks, a.hold_out, a.point, a.normal, a.max_angle)
    mm, unit = (a.unit_mm, "mm") if a.unit_mm else (1.0, "units")
    far = float(np.mean([np.linalg.norm(c.eye - W[0].point) for c in cams])) * mm
    m = int(np.median([w.m for w in W]))
    print(f"{len(cams)} cameras, {len(split(cams, a.hold_out))} for training; {m} see the point under at most {a.max_angle:g} degrees; "
          f"mean distance {far:.4g} {unit}")
    print(f"texture of {len(data)} image{'s' if len(data) > 1 else ''}: contrast {math.sqrt(W[0].gamma(np.arange(60, 81)).mean()):.3f}, "
          f"{W[0].pixels / mm:.4g} pixels per {unit.rstrip('s')}")
    if len(W) > 1:
        print(f"the cameras stand all around: medians over {len(W)} directions of the surface")
    for line in off_centre(cams, far, unit) + remarks(cams):
        print(line)
    tenth = 10 ** (-a.psnr[0] / 20) * math.sqrt(10 ** 0.01 - 1)          # an independent error that costs 0.1 dB at the first level
    levels = [10 ** (-p / 20) for p in a.psnr] + [tenth]
    head = [f"hidden at {p:g} dB" for p in a.psnr] + [f"costs 0.1 dB at {a.psnr[0]:g}"]
    print(f"\n{'degree':>6} {'numbers':>8} {'signal left':>12} " + " ".join(f"{h:>20}" for h in head))
    show = lambda d: "no limit" if math.isinf(d) else f"{d * mm:{'.2f' if a.unit_mm and d * mm >= 0.01 else '.3g'}} {unit}"
    rows = []
    for q in range(4):
        d = [float(np.median([w.hidden(e, q) for w in W])) for e in levels]
        left = float(np.median([w.left(q) for w in W]))
        rows.append(dict(degree=q, signal_left=left, hidden={f"{p:g}": x * mm for p, x in zip(a.psnr, d)}, tenth_of_a_decibel=d[-1] * mm))
        print(f"{q:6d} {(q + 1) ** 2:8d} {100 * left:11.1f}% " + " ".join(f"{show(x):>20}" for x in d))
    if m <= 16:
        print(f"\nOnly {m} cameras see the point. Sixteen harmonics can reproduce any colours of 16 cameras,\nso degree 3 hides every displacement.")
    if a.json:
        target(a.json).write_text(json.dumps(dict(cameras=m, unit=unit, pixels_per_unit=W[0].pixels / mm, rows=rows), indent=1))
    if a.plot:
        plot_width(W[len(W) // 2], mm, unit, a.psnr[0], a.plot)
        print("picture:", a.plot)
    return 0


def off_centre(cams: list[Camera], far: float, unit: str) -> list[str]:
    """A warning if the optical centre is not the middle of the image, because many programs read only the field of view."""
    s = np.array([[(c.cx - c.width / 2) / c.fx, (c.cy - c.height / 2) / c.fy] for c in cams]).mean(0)
    px = s * np.mean([[c.fx, c.fy] for c in cams], 0)
    if np.hypot(*px) < 1:
        return []
    c = cams[0]
    size = [2 * int(min(p, n - p)) for p, n in ((c.cx, c.width), (c.cy, c.height))]
    start = [round(p - n / 2) for p, n in zip((c.cx, c.cy), size)]
    return [f"WARNING: the optical centre lies {px[0]:+.1f}, {px[1]:+.1f} pixels from the middle of the image. In a program that reads",
            f"         only the field of view, every ray passes the object about {np.hypot(*s) * far:.3g} {unit} beside its true place. Check",
            f"         that your program uses cx and cy. Or crop the images to {size[0]} x {size[1]} pixels from pixel ({start[0]}, {start[1]}),",
            "         subtract this pixel from cx and cy, and enter the new size."]


def plot_width(w: Width, mm: float, unit: str, psnr: float, file: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = np.geomspace(0.05, 25, 60) / w.pixels
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw=dict(width_ratios=(1.7, 1)), layout="constrained")
    tone = ["#0b3c7d", "#2a78d6", "#6da7ec", "#a9ccf5"]
    for q in range(4):
        if w.N[q] is not None:
            ax[0].loglog(D * mm, [max(w.error(d, q), 1e-6) for d in D], "-", color=tone[q], lw=2, label=f"degree {q}")
    e = 10 ** (-psnr / 20)
    ax[0].axhline(e, color="0.35", lw=0.8)
    ax[0].text(D[0] * mm, e * 1.1, f"{psnr:g} dB", color="0.35", fontsize=8)
    ax[0].set(xlabel=f"displacement of the surface ({unit})", ylabel="image error left (RMS)", ylim=(2e-5, 0.4), title="Best colours on a wrong surface")
    ax[0].legend(frameon=False, fontsize=8)
    h = [w.hidden(e, q) * mm for q in range(4)]
    for q, x in enumerate(h):
        v = x if math.isfinite(x) else 1.15 * max([y for y in h if math.isfinite(y)] + [1])
        ax[1].barh(q, v, color=tone[q], height=0.62)
        ax[1].text(v, q, f" {x:.3g}" if math.isfinite(x) else " no limit", va="center", fontsize=9)
    ax[1].set(yticks=range(4), yticklabels=[f"degree {q}" for q in range(4)], xlabel=f"hidden at {psnr:g} dB ({unit})", title="Hidden displacement")
    ax[1].invert_yaxis()
    ax[1].margins(x=0.2)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.savefig(target(file), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# steps: two trial steps before a long run
# ---------------------------------------------------------------------------------------------------------------------
def feasible(small, large, loss_limit: float, gain_limit: float) -> dict:
    """Which step sizes meet both limits? small and large are (step size, image loss, geometry gain) of two trial steps.

    The smallest useful step comes from the gain, the largest allowed step from the loss. Both are interpolated in two ways:
    by the power law through the two trials, and by the straight line through zero and the large trial. Without a measured loss and
    gain in the short trial there is no power law, and the answer is open, unless a trial step meets both limits itself."""
    (s0, l0, g0), (s1, l1, g1) = small, large
    power = lambda y0, y1, limit: s1 * (limit / y1) ** (math.log(s1 / s0) / math.log(y1 / y0)) if y1 > y0 > 0 else math.nan
    line = lambda y1, limit: s1 * limit / y1 if y1 > 0 else math.inf
    R = dict(needed=dict(power=power(g0, g1, gain_limit), line=line(g1, gain_limit)),
             allowed=dict(power=power(l0, l1, loss_limit), line=line(l1, loss_limit)))
    lo, hi = (np.array([v for v in R[k].values() if not math.isnan(v)]) for k in ("needed", "allowed"))
    R["met"] = [s for s, loss, gain in (small, large) if loss <= loss_limit and gain >= gain_limit]
    R["measured"] = not any(math.isnan(R[k]["power"]) for k in ("needed", "allowed"))
    if R["met"] or max(g0, g1) <= 0:
        R["answer"] = "yes" if R["met"] else "no"
    else:
        R["answer"] = "open" if not R["measured"] else "yes" if lo.max() <= hi.min() else "no" if lo.min() > hi.max() else "open"
    return R


def cmd_steps(a) -> int:
    small, large = sorted([a.small, a.large])
    if not 0 < small[0] < large[0]:
        sys.exit("The two trial steps must have two different sizes above zero.")
    R = feasible(small, large, a.max_loss, a.min_gain)
    f = lambda d: " and ".join(f"{v:.3g} ({'power law' if k == 'power' else 'straight line'})" for k, v in d.items() if not math.isnan(v))
    print(f"gain of at least {a.min_gain:g}: needs a step of {f(R['needed'])}")
    print(f"loss of at most {a.max_loss:g}: allows a step of {f(R['allowed'])}")
    if R["met"]:
        print(f"ANSWER: the trial step of {R['met'][-1]:g} meets both limits already.")
    elif max(small[2], large[2]) <= 0:
        print("ANSWER: no trial step improves the geometry. Check the direction of the step.")
    elif not R["measured"]:
        print("ANSWER: open. The loss or the gain does not grow from zero over the two trials, so only a straight line can be drawn. A third trial step decides.")
    else:
        print({"yes": "ANSWER: both limits can be met. Try a step between these values.",
               "no": "ANSWER: the two limits exclude each other. A longer run cannot change this; change a limit or the method.",
               "open": "ANSWER: open. The two ways to interpolate disagree, so a third trial step between these values decides."}[R["answer"]])
    lo, hi = (d["line"] if math.isnan(d["power"]) else d["power"] for d in (R["needed"], R["allowed"]))
    if R["answer"] == "open" and math.isfinite(lo * hi):
        print(f"        next trial: {math.sqrt(lo * hi):.3g}")
    return 0 if R["answer"] == "yes" else 2


# ---------------------------------------------------------------------------------------------------------------------
# read: the surface in the model's own renderings
# ---------------------------------------------------------------------------------------------------------------------
_PLY = dict(char="i1", uchar="u1", short="i2", ushort="u2", int="i4", uint="u4", float="f4", double="f8", int8="i1", uint8="u1",
            int16="i2", uint16="u2", int32="i4", uint32="u4", float32="f4", float64="f8")


def read_ply(file: str | Path) -> np.ndarray:
    """The vertices of a binary PLY file as a structured array."""
    with open(file, "rb") as f:
        fields, n, inside = [], 0, False
        for line in iter(f.readline, b""):
            w = line.decode("ascii", "replace").split()
            if w[:1] == ["format"] and w[1] != "binary_little_endian":
                sys.exit(f"{file}: only binary little-endian PLY files can be read")
            if w[:1] == ["element"]:
                inside = w[1] == "vertex"
                n = int(w[2]) if inside else n
            if w[:1] == ["property"] and inside:
                fields.append((w[2], "<" + _PLY[w[1]]))
            if w == ["end_header"]:
                return np.frombuffer(f.read(n * np.dtype(fields).itemsize), np.dtype(fields), n)
    sys.exit(f"{file}: not a PLY file")


def target(file: str | Path) -> Path:
    """The path of a result. Its folder is made if it does not exist."""
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    return Path(file)


def write_ply(file: str | Path, **columns: np.ndarray) -> None:
    """Vertices with the given columns (float or unsigned char) as a binary PLY file."""
    kind = {k: ("u1", "uchar") if v.dtype == np.uint8 else ("<f4", "float") for k, v in columns.items()}
    a = np.empty(len(next(iter(columns.values()))), np.dtype([(k, t) for k, (t, _) in kind.items()]))
    for k, v in columns.items():
        a[k] = v
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(a)}", *[f"property {t} {k}" for k, (_, t) in kind.items()], "end_header\n"]
    target(file).write_bytes("\n".join(head).encode() + a.tobytes())


def layer(x: np.ndarray, weight: np.ndarray, eyes: np.ndarray, pick: np.ndarray, k: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """The layer that the splats form: the chosen centres moved into the plane of their k neighbours, and the normals of these
    planes, turned towards the side from which most cameras look."""
    own = x[pick]
    j = cKDTree(x).query(own, k, workers=-1)[1]
    near, w = x[j], weight[j] + 1e-3
    middle = lambda m: (w[:, :m, None] * near[:, :m]).sum(1) / w[:, :m].sum(1)[:, None]
    y = near[:, :20] - middle(20)[:, None]
    n = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", w[:, :20], y, y))[1][:, :, 0]
    votes = sum(np.sign(((e - own) * n).sum(1)) for e in eyes)
    n = np.where(votes >= 0, 1, -1)[:, None] * n
    return own - ((own - middle(k)) * n).sum(1)[:, None] * n, n


def front(cam: Camera, x: np.ndarray, cell: int) -> np.ndarray:
    """Depth of the nearest of the points x in every cell of cell x cell pixels; infinite where there is none."""
    uv, z = cam.project(x)
    w, h = -(-cam.width // cell), -(-cam.height // cell)
    i, j = np.floor(uv / cell).astype(int).T
    ok = (z > 0) & (i >= 0) & (i < w) & (j >= 0) & (j < h)
    Z = np.full(w * h, np.inf)
    np.minimum.at(Z, j[ok] * w + i[ok], z[ok])
    return Z.reshape(h, w)


def read_surface(x, opacity, cams: list[Camera], images: list[np.ndarray], coverage: list | None = None, depth: list | None = None,
                 reach=3.6, step=0.15, smooth=4.2, near=4.8, edge=2, least=10, most=300_000, say=None) -> dict:
    """For every splat the distance along its normal to the place where the images agree (plane sweep around a known layer).

    x, opacity: centres and opacities. images: one for each camera, for example the model's own renderings; values from 0 to 1, or the whole
    numbers of an image file. coverage: share of every pixel that the model covers (alpha). depth: depth maps of the model; without them the nearest centres decide what is hidden.
    reach, step, smooth and near are lengths in pixels on the object: how far to search, in which steps, over which distance the
    agreement is averaged, and which difference of depth still counts as visible. edge: distance from the outline in pixels.
    least: smallest number of cameras for a splat. most: a larger model is read at so many of its splats, chosen at random."""
    x, opacity = np.asarray(x, float), np.asarray(opacity, float)
    cams = [c.resized(I.shape[1], I.shape[0]) for c, I in zip(cams, images)]
    pick = np.arange(len(x)) if len(x) <= most else np.sort(np.random.default_rng(0).choice(len(x), most, replace=False))
    X, n = layer(x, opacity, np.array([c.eye for c in cams]), pick)
    N, shifts = len(X), np.arange(-round(reach / step), round(reach / step) + 1) * step

    size, views = np.zeros(N), np.zeros(N)                                       # size of a pixel on the object at every splat
    for c in cams:
        inside = c.sees(X)
        size, views = size + np.where(inside, c.project(X)[1] / c.fx, 0), views + inside
    size = np.where(views > 0, size / views.clip(1), np.median(size[views > 0] / views[views > 0]) if views.any() else 1.0)

    if depth is None:                                                            # cells so large that a closed layer has no holes
        solid = x[opacity > 0.5] if (opacity > 0.5).mean() > 0.2 else x[opacity > np.median(opacity)]
        gap = np.median(cKDTree(solid).query(solid[:: max(1, len(solid) // 20000)], 2)[0][:, 1]) / np.median(size)
        cell = max(1, math.ceil(1.5 * gap))
    S0, S1, S2, count = np.zeros(N, np.float32), np.zeros((len(shifts), N, 3), np.float32), np.zeros((len(shifts), N), np.float32), np.zeros(N, int)
    for k, (cam, I) in enumerate(zip(cams, images)):
        I = unit(I)
        Z = depth[k].astype(np.float32) if depth is not None else front(cam, solid, cell)
        if coverage is not None and coverage[k] is not None:
            M = (unit(coverage[k]) > 0.8).astype(np.uint8)
        elif depth is not None:
            M = (np.isfinite(Z) & (Z > 0)).astype(np.uint8)
        else:
            M = cv2.morphologyEx(np.isfinite(Z).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            M = cv2.resize(M, None, fx=cell, fy=cell, interpolation=cv2.INTER_NEAREST)[:cam.height, :cam.width]
        M = cv2.erode(M, np.ones((2 * edge + 1,) * 2, np.uint8), borderValue=0).astype(np.float32)
        p, q = (X - cam.eye) @ cam.R.T, (n * size[:, None]) @ cam.R.T             # centres and steps of one pixel in camera axes

        def sample(F, d, i, how=cv2.INTER_LINEAR):
            r = p[i] + d * q[i]
            uv = np.stack([cam.fx * r[:, 0] / r[:, 2] + cam.cx - 0.5, cam.fy * r[:, 1] / r[:, 2] + cam.cy - 0.5], 1).astype(np.float32)
            uv = np.pad(uv, ((0, -len(uv) % 8192), (0, 0)), constant_values=-9).reshape(-1, 8192, 2)          # cv2.remap needs short rows
            return cv2.remap(F, uv[..., 0], uv[..., 1], how, borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape((-1,) + F.shape[2:])[:len(i)]

        cos = -(p * q).sum(1) / np.linalg.norm(p, axis=1) / size
        i = np.nonzero((cos > 0.15) & (p[:, 2] > 0))[0]
        i = i[np.min([sample(M, d, i) for d in (-0.67 * reach, 0.0, 0.67 * reach)], 0) > 0.99] if len(i) else i
        if not len(i):
            continue
        if depth is not None:
            seen = np.abs(sample(Z, 0.0, i, cv2.INTER_NEAREST) - p[i, 2]) < near * size[i]
        else:
            uv = np.stack([cam.fx * p[i, 0] / p[i, 2] + cam.cx, cam.fy * p[i, 1] / p[i, 2] + cam.cy], 1)
            slope = np.sqrt(1 - np.minimum(cos[i], 1) ** 2) / cos[i]
            seen = p[i, 2] - Z[tuple((uv / cell).astype(int).T[::-1])] < (near + cell * slope) * size[i]
        i = i[seen]
        w = cos[i].astype(np.float32)
        S0[i] += w
        count[i] += 1
        for g, d in enumerate(shifts if len(i) else []):
            C = sample(I, d, i)
            S1[g, i] += w[:, None] * C
            S2[g, i] += w * (C ** 2).sum(1)
        if say:
            say(f"   image {k + 1} of {len(cams)}", end="\r")
    ok = count >= least
    R = dict(offset=np.zeros(N), normal=n, layer=X, valid=ok, cameras=count, pixel=size, pick=pick, differ=np.zeros((3, N)))
    if ok.sum() < 40:
        R["valid"] = np.zeros(N, bool)
        return R
    weight = S0.clip(1e-9)
    spread = S2 / weight - ((S1 / weight[:, None]) ** 2).sum(2)                    # variance of the colours that the cameras see
    dist, j = cKDTree(X[ok]).query(X, 40, workers=-1)
    w = np.exp(-0.5 * (dist / (smooth * size[:, None])) ** 2) * np.einsum("ni,nki->nk", n, n[ok][j]).clip(0) * S0[ok][j]
    E = np.stack([(w * e[ok][j]).sum(1) / w.sum(1).clip(1e-12) for e in spread])
    i, b = np.arange(N), E.argmin(0).clip(1, len(shifts) - 2)
    lo, mid, hi = E[b - 1, i], E[b, i], E[b + 1, i]
    d = (shifts[b] + 0.5 * step * (lo - hi) / (lo - 2 * mid + hi).clip(1e-12)).clip(shifts[0], shifts[-1])          # vertex of a parabola
    R.update(offset=d * size, differ=np.sqrt(np.stack([E[len(shifts) // 2], E.min(0), E.max(0)]).clip(0)))
    return R


def load_splats(file: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Centres and opacities from a file point_cloud.ply of 3D Gaussian Splatting."""
    p = read_ply(file)
    x = np.stack([p["x"], p["y"], p["z"]], 1).astype(float)
    return x, 1 / (1 + np.exp(-p["opacity"].astype(float))) if "opacity" in p.dtype.names else np.ones(len(x))


def pictures(folder: str | Path) -> list[Path]:
    """The images of a folder in the order of their names, or those of its subfolders if it has none itself."""
    for found in (Path(folder).iterdir(), Path(folder).rglob("*")):
        files = sorted(f for f in found if f.suffix.lower() in IMAGES)
        if files:
            return files
    return []


def match(cams: list[Camera], folder: str | Path, hold_out: int = 0) -> list[Path]:
    """The image of every camera: by name if exactly one image has the name of each camera.

    By order if the numbers agree and the images have no names but are numbered 0, 1, 2 ..., as render.py of 3D Gaussian Splatting
    numbers the training views in the order of their names, or if no name agrees at all."""
    files = pictures(folder)
    twice = [n for n, k in Counter(c.name for c in cams).items() if k > 1]
    if twice:
        sys.exit(f"Two cameras have the same name, {twice[0]}, so the images cannot be paired.")
    for short in (lambda s: s, lambda s: s.rsplit("/", 1)[-1]):                          # with and without the folders
        names, wanted = [short(label(f.relative_to(folder).as_posix())) for f in files], [short(c.name) for c in cams]
        found, same = Counter(names), Counter(wanted)
        fits = [found[n] == same[n] == 1 for n in wanted]
        if all(fits):
            return [dict(zip(names, files))[n] for n in wanted]
    numbered = [f.stem.lstrip("0") or "0" for f in files] == [str(i) for i in range(len(files))]
    if len(files) == len(cams) and (numbered or not any(fits)):
        return files
    missing = [c.name for c, ok in zip(cams, fits) if not ok]
    sys.exit(f"{folder}: {len(files)} images for {len(cams)} cameras, "
             + (f"and no image (or more than one) for {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''}." if any(fits) else "and no name agrees.")
             + (" Was the model trained with --eval? Then use --hold-out 8." if not hold_out and len(files) == len(split(cams, 8)) else ""))


def depth_map(file: Path, shape: tuple) -> np.ndarray:
    """A depth map of the model for an image of this shape."""
    Z = np.squeeze(np.load(file))
    if Z.shape != tuple(shape[:2]):
        sys.exit(f"{file}: the depth map has the shape {Z.shape}, and its image {tuple(shape[:2])}")
    return Z


def cmd_read(a) -> int:
    cams = split(load_cameras(a.cameras), a.hold_out)
    files = match(cams, a.images, a.hold_out)
    data = [read_image(f, raw=True) for f in files]
    x, o = load_splats(a.ply)
    keep = np.isfinite(x).all(1) & (o > a.min_opacity)
    if keep.sum() < 40:
        sys.exit(f"{a.ply}: only {keep.sum()} splats with an opacity above {a.min_opacity:g}, too few for a surface.")
    if a.out:
        target(a.out)
    mm, unit = (a.unit_mm, "mm") if a.unit_mm else (1.0, "units")
    depth = [depth_map((Path(a.depths) / f.relative_to(a.images)).with_suffix(".npy"), I.shape) for f, (I, _) in zip(files, data)] if a.depths else None
    R = read_surface(x[keep], o[keep], cams, [I for I, _ in data], [A for _, A in data], depth, a.reach, a.step, a.smooth, a.near, least=a.least,
                     most=a.most, say=print if sys.stdout.isatty() else None)
    ok, d, px = R["valid"], R["offset"], R["pixel"]
    print(f"{len(x)} splats, {keep.sum()} with an opacity above {a.min_opacity:g}; {len(cams)} images")
    for line in remarks(cams):
        print(line)
    if ok.sum() < 40:
        print(f"NO ANSWER: fewer than 40 splats are seen by {a.least} cameras.\n           Check --cameras, --hold-out and the order of the images.")
        return 2
    print(f"read at {ok.sum()} splats that at least {a.least} cameras see; a pixel covers {np.median(px[ok]) * mm:.3g} {unit} on the object")
    at_layer, best, worst = np.median(R["differ"][:, ok], 1)
    print(f"colours of one point differ between the images by {at_layer:.3f} on the layer, {best:.3f} at the best place, {worst:.3f} at the worst")
    if best > 0.7 * worst:
        print("NO ANSWER: no place in the search range fits the images clearly better than the others.\n"
              "           Check that the images belong to these cameras, in this order.")
        return 2
    lo, mid, hi = np.percentile(d[ok], [25, 50, 75]) * mm
    print(f"ANSWER: the images place the surface {abs(mid):.3g} {unit} ({abs(np.median(d[ok] / px[ok])):.2f} pixels) "
          f"{'outside' if mid > 0 else 'inside'} the layer of the splats\n        (median; quartiles {lo:+.3g} and {hi:+.3g} {unit})")
    if a.out:
        y = R["layer"] + d[:, None] * R["normal"]
        write_ply(a.out, **{k: v[ok] for k, v in dict(x=y[:, 0], y=y[:, 1], z=y[:, 2], nx=R["normal"][:, 0], ny=R["normal"][:, 1], nz=R["normal"][:, 2],
                                                      offset=d, cameras=R["cameras"].astype(float)).items()})
        print("surface points with normals:", a.out)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# shift
# ---------------------------------------------------------------------------------------------------------------------
def local_shifts(photo: np.ndarray, rendering: np.ndarray, reach: int = 12, size: int = 41, most: int = 600) -> np.ndarray:
    """Where the surroundings of every corner of the photograph lie in the rendering: shifts (n, 2) in pixels, to the right and down.

    Normalised cross-correlation of windows with size x size pixels, up to reach pixels to all sides; a parabola gives the fraction."""
    a, b = (cv2.GaussianBlur(cv2.cvtColor(I.astype(np.float32), cv2.COLOR_RGB2GRAY), (0, 0), 1.0) for I in (photo, rendering))
    n, m = size // 2, size // 2 + reach
    inner = np.zeros(a.shape, np.uint8)
    inner[m:-m, m:-m] = 255
    corners = cv2.goodFeaturesToTrack(a, most, 0.01, size / 3, mask=inner)
    out = []
    for x, y in (corners.reshape(-1, 2).astype(int) if corners is not None else []):
        window = a[y - n:y + n + 1, x - n:x + n + 1]
        if window.std() < 0.02:
            continue
        C = cv2.matchTemplate(b[y - m:y + m + 1, x - m:x + m + 1], window, cv2.TM_CCOEFF_NORMED)
        i, j = np.unravel_index(C.argmax(), C.shape)
        if C[i, j] < 0.6 or not (0 < i < 2 * reach and 0 < j < 2 * reach):
            continue
        top = lambda l, c, r: 0.5 * (l - r) / (l - 2 * c + r) if l - 2 * c + r < 0 else 0.0
        out.append((j - reach + top(*C[i, j - 1:j + 2]), i - reach + top(*C[i - 1:i + 2, j])))
    return np.array(out).reshape(-1, 2)


def moved(image: np.ndarray, x: float, y: float) -> np.ndarray:
    """The image moved by x pixels to the right and y pixels down."""
    return cv2.warpAffine(image.astype(np.float32), np.float32([[1, 0, x], [0, 1, y]]), image.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def cmd_shift(a) -> int:
    photos, renders = ([f for w in words for f in (pictures(w) if Path(w).is_dir() else [Path(w)])] for words in (a.photos, a.renders))
    if len(photos) == 1:
        photos *= len(renders)
    elif {f.stem for f in renders} <= {f.stem for f in photos}:
        photos = [{f.stem: f for f in photos}[g.stem] for g in renders]
    if not renders or len(photos) != len(renders):
        sys.exit(f"{len(photos)} photographs and {len(renders)} renderings: give one photograph for every rendering, in the same order.")
    print(f"{'rendering':<24} {'places':>6} {'right':>7} {'down':>7} {'agree':>6} {'PSNR':>7} {'moved back':>11}")
    worst, unclear = 0.0, 0
    for f, g in zip(photos, renders):
        P, I = read_image(f)[0], read_image(g)[0]
        if P.shape != I.shape:
            P = cv2.resize(P, I.shape[1::-1], interpolation=cv2.INTER_AREA)
        s = local_shifts(P, I, a.reach)
        psnr = lambda J: -10 * math.log10(max(float(((np.clip(J, 0, 1) - P) ** 2).mean()), 1e-12))
        if len(s) < 20:
            unclear += 1
            print(f"{g.stem[:24]:<24} {len(s):6d}   too few places with texture that both images show")
            continue
        x, y = np.median(s, 0)
        agree = float((np.hypot(*(s - (x, y)).T) < 1.5).mean())
        unclear += agree < 0.5
        worst = max(worst, math.hypot(x, y) if agree >= 0.5 else 0.0)
        print(f"{g.stem[:24]:<24} {len(s):6d} {x:+7.2f} {y:+7.2f} {100 * agree:5.0f}% {psnr(I):7.2f} {psnr(moved(I, -x, -y)):11.2f}")
    judged = len(renders) - unclear
    if not judged:
        print(f"NO ANSWER: no rendering has a common shift of up to {a.reach} pixels. Check that the images belong together,\n"
              "           or search farther with --reach.")
        return 2
    if worst > a.limit:
        print(f"ANSWER: a rendering lies {worst:.1f} pixels beside its photograph. Compare the cameras of the program with the\n"
              "        calibration, above all the optical centre, before you judge the surface.")
        return 2
    if unclear > judged:
        print(f"ANSWER: open. {judged} of {len(renders)} renderings in the right place, and the others could not be judged.")
        return 2
    print(f"ANSWER: the renderings lie in the right place (largest shift {worst:.1f} pixels{f'; {unclear} of {len(renders)} could not be judged' if unclear else ''}).")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# mesh
# ---------------------------------------------------------------------------------------------------------------------
def poisson(x: np.ndarray, normal: np.ndarray, depth: int = 0, reach: float = 1.5):
    """Poisson reconstruction through points with normals (Kazhdan and Hoppe, 2013; the program is part of Open3D).

    depth is the depth of the octree; 0 takes cells about half as wide as the distance of the points. The reconstruction closes every
    hole, so triangles farther from all points than reach times this distance are removed."""
    import open3d as o3d
    tree = cKDTree(x)
    gap = float(np.median(tree.query(x, 7, workers=-1)[0][:, -1]))
    depth = depth or int(np.clip(math.ceil(math.log2(2.2 * np.ptp(x, 0).max() / gap)), 5, 11))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x))
    cloud.normals = o3d.utility.Vector3dVector(normal)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)[0]
    mesh.remove_vertices_by_mask(tree.query(np.asarray(mesh.vertices), workers=-1)[0] > reach * gap)
    mesh.remove_unreferenced_vertices()
    mesh.compute_triangle_normals()
    return mesh.compute_vertex_normals(), depth


def cmd_mesh(a) -> int:
    if Path(a.out).suffix.lower() not in (".ply", ".obj", ".stl"):
        sys.exit(f"{a.out}: use .ply, .obj or .stl for the mesh")
    p = read_ply(a.points)
    if not {"nx", "ny", "nz"} <= set(p.dtype.names) or not any(p[k].any() for k in ("nx", "ny", "nz")):
        sys.exit(f"{a.points}: the points have no normals. Give the file that read has written with --out.")
    try:
        import open3d as o3d
    except ImportError:
        sys.exit("mesh needs the package Open3D:  pip install open3d")
    x, n = (np.stack([p[k] for k in names], 1).astype(float) for names in (("x", "y", "z"), ("nx", "ny", "nz")))
    mesh, depth = poisson(x, n, a.depth, a.reach)
    if not o3d.io.write_triangle_mesh(str(target(a.out)), mesh):
        sys.exit(f"cannot write {a.out}")
    print(f"{len(x)} points, octree of depth {depth}, {len(mesh.triangles)} triangles: {a.out}")
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------------------------------------------------
def cmd_demo(a) -> int:
    from demo.run import run
    return run(Path(a.out))


def every(text: str) -> int:
    """The number behind --hold-out."""
    n = int(text)
    if n == 1 or n < 0:
        raise argparse.ArgumentTypeError("0 if there are no test images, else 2 or more")
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    cams = dict(required=True, help="cameras.json of 3DGS, transforms.json, or the folder of a COLMAP model")
    hold = dict(type=every, default=0, metavar="N", help="every N-th image is a test image (3DGS with --eval: 8)")
    unit = dict(type=float, default=0.0, metavar="MM", help="millimetres in one unit of the cameras, for the output")
    vec = dict(type=float, nargs=3, metavar=("X", "Y", "Z"))

    q = s.add_parser("shift", help="do the renderings lie where the photographs are?")
    q.add_argument("--photos", nargs="+", required=True, help="folder or files of the photographs")
    q.add_argument("--renders", nargs="+", required=True, help="folder or files of the renderings of the same views, best of held-out ones")
    q.add_argument("--reach", type=int, default=12, help="largest shift that is searched, in pixels (default 12)")
    q.add_argument("--limit", type=float, default=0.5, help="shift that is still accepted, in pixels (default 0.5)")
    q.set_defaults(run=cmd_shift)

    q = s.add_parser("width", help="the displacement that the images cannot exclude")
    q.add_argument("--cameras", **cams)
    q.add_argument("--image", nargs="+", required=True, help="one or more photographs, for the texture")
    q.add_argument("--white-background", action="store_true", help="count only the object in front of a white background")
    q.add_argument("--hold-out", **hold)
    q.add_argument("--psnr", type=float, nargs="+", default=[30.0, 40.0], help="error levels of the images in dB (default 30 40)")
    q.add_argument("--point", **vec, help="surface point (default: where the optical axes meet)")
    q.add_argument("--normal", **vec, help="its normal (default: mean direction to the cameras, or all directions if they stand around the object)")
    q.add_argument("--max-angle", type=float, default=70.0, help="only cameras within this angle of the normal (default 70 degrees)")
    q.add_argument("--unit-mm", **unit)
    q.add_argument("--json", help="write the numbers to this file")
    q.add_argument("--plot", help="write a picture to this file")
    q.set_defaults(run=cmd_width)

    q = s.add_parser("steps", help="can an image limit and a geometry limit be met together?")
    three = dict(type=float, nargs=3, required=True, metavar=("SIZE", "LOSS", "GAIN"))
    q.add_argument("--small", **three, help="a short trial step: its size, the image loss and the geometry gain")
    q.add_argument("--large", **three, help="a longer trial step")
    q.add_argument("--max-loss", type=float, required=True, help="largest image loss that you accept")
    q.add_argument("--min-gain", type=float, required=True, help="smallest geometry gain that you want")
    q.set_defaults(run=cmd_steps)

    q = s.add_parser("read", help="where the model's own renderings place the surface")
    q.add_argument("--ply", required=True, help="point_cloud.ply of the model")
    q.add_argument("--cameras", **cams)
    q.add_argument("--images", required=True, help="folder with the renderings of the training views, or the photographs with their calibrated cameras")
    q.add_argument("--depths", help="folder with depth maps of the model as .npy files (default: the nearest centres decide)")
    q.add_argument("--hold-out", **hold)
    q.add_argument("--min-opacity", type=float, default=0.05)
    q.add_argument("--least", type=int, default=10, help="smallest number of cameras for a splat (default 10)")
    q.add_argument("--reach", type=float, default=3.6, help="search range to both sides, in pixels on the object")
    q.add_argument("--step", type=float, default=0.15, help="step of the search, in pixels")
    q.add_argument("--smooth", type=float, default=4.2, help="width of the average over the neighbours, in pixels")
    q.add_argument("--near", type=float, default=4.8, help="difference of depth that still counts as visible, in pixels")
    q.add_argument("--most", type=int, default=300_000, help="read a larger model at so many splats, chosen at random")
    q.add_argument("--unit-mm", **unit)
    q.add_argument("--out", help="write the surface points with normals to this PLY file")
    q.set_defaults(run=cmd_read)

    q = s.add_parser("mesh", help="a triangle mesh through the points that read has found")
    q.add_argument("--points", required=True, help="the PLY file that read has written")
    q.add_argument("--depth", type=int, default=0, help="depth of the octree (default: from the distance of the points)")
    q.add_argument("--reach", type=float, default=1.5, help="remove triangles farther from the points than so many point distances (default 1.5)")
    q.add_argument("--out", required=True, help="file for the mesh: .ply, .obj or .stl")
    q.set_defaults(run=cmd_mesh)

    q = s.add_parser("demo", help="shift, width, steps and read on the files of this folder")
    q.add_argument("--out", default="demo_out", help="folder for the pictures")
    q.set_defaults(run=cmd_demo)
    a = p.parse_args(argv)
    try:
        return a.run(a)
    except OSError as e:                                                         # a file that is missing or cannot be written
        sys.exit(f"{e.filename}: {e.strerror}" if e.filename else str(e))


if __name__ == "__main__":
    sys.exit(main())
