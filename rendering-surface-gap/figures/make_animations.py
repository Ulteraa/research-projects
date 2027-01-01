#!/usr/bin/env python3
"""The animations of the README and the picture of the mesh.

    python figures/make_animations.py paint     a surface that moves away from the truth, painted in the best possible way (Section 6.1)
    python figures/make_animations.py read      the layer of a finished model before and after the reading (Section 6.3)
    python figures/make_animations.py mesh      from the splats to a mesh with the commands read and mesh
    python figures/make_animations.py blink     a photograph of DTU Scan 24 and two renderings of the same view in turns (Section 7.5)

Needs Pillow. All but blink also need the packages and environment variables of the tests in space (see technical-report/README.md).
"""
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "technical-report")]
import surface_gap as sg  # noqa: E402
if sys.argv[1:] != ["blink"]:
    from world3d import Jar, look_up, point  # noqa: E402

CACHE = Path(os.environ.get("WORK3D", "/tmp/work3d")) / "animation"
SIZE, VIEW, BOX = (600, 450), 18, (134, 40, 466, 420)                       # size of the photographs; camera and part of the picture that is shown
NAVY, GREY, GREEN, ORANGE = "#1f2a44", "#6b7280", "#0f9960", "#e8622c"
CAMERAS = ("#6a4ce2", "#c98a00", "#2f6db5")
DEGREES = ("#0b3c7d", "#2a78d6", "#6da7ec", "#a9ccf5")
SUN = np.array([0.62, -0.45, 0.64])                                           # direction of the light


def rays(cam) -> np.ndarray:
    """Directions of the rays through all pixels; a length along a ray is a depth."""
    u, v = np.meshgrid(np.arange(cam.w) + 0.5, np.arange(cam.h) + 0.5)
    return np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], -1) @ cam.R


def sample(image, uv):
    """Bilinear values of an image at pixel positions."""
    n = len(uv)
    uv = np.pad((uv - 0.5).astype(np.float32), ((0, -n % 8192), (0, 0)), constant_values=-9).reshape(-1, 8192, 2)
    return cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=0).reshape((-1,) + image.shape[2:])[:n]


def best_paint(V, D: float, cam) -> tuple[dict, np.ndarray]:
    """The jar whose surface lies D millimetres outside, seen by one camera. Every pixel has the colours of degree 0 to 3 that fit the
    photographs of the 42 training cameras best (weighted least squares). Returns the four images and the pixels that at least 17 cameras see."""
    jar = Jar(D=lambda a, l: 0 * a + D)
    d = rays(cam)
    t, a, l = jar.cast(cam.eye, d)
    hit = np.isfinite(t)
    X = (cam.eye + d * np.where(hit, t, 0)[..., None])[hit]
    N = point(a[hit], l[hit])[1]
    n, m = len(X), len(V.train)
    Y, W, C = np.zeros((n, m, 16), np.float32), np.zeros((n, m), np.float32), np.zeros((n, m, 3), np.float32)
    for k, i in enumerate(V.train):
        c = V.K[i]
        v = X - c.eye
        r = np.linalg.norm(v, axis=1)
        cos = -(v * N).sum(1) / r
        q = v @ c.R.T
        uv = np.stack([c.f * q[:, 0] / q[:, 2] + c.cx, c.f * q[:, 1] / q[:, 2] + c.cy], 1)
        first = jar.scene.cast_rays(jar.T(np.concatenate([np.broadcast_to(c.eye, X.shape), v], 1)))["t_hit"].numpy()
        on = (first > 1 - 1.5 / r) & (cos > 0.1) & (sample(cv2.erode(V.M[i], np.ones((3, 3))), uv) > 0.999)
        W[:, k], C[:, k], Y[:, k] = np.where(on, cos * (600 / r) ** 2, 0), sample(V.clean[i], uv), sg.harmonics(v / r[:, None], 3)
    e = X - cam.eye
    E = sg.harmonics(e / np.linalg.norm(e, axis=1, keepdims=True), 3)
    colour = np.ones((4, n, 3))
    for s in range(0, n, 4096):                                                # normal equations of 4,096 pixels at a time
        s = slice(s, s + 4096)
        P = (Y[s] * W[s][..., None]).transpose(0, 2, 1)
        A, b, total = (P @ Y[s]).astype(float), (P @ C[s]).astype(float), W[s].sum(1) + 1e-9
        for q in range(4):
            z = (q + 1) ** 2
            x = np.linalg.solve(A[:, :z, :z] + 1e-6 * total[:, None, None] * np.eye(z), b[:, :z])
            colour[q, s] = np.einsum("ni,nic->nc", E[s, :z], x)
    images, count = {q: np.ones(d.shape) for q in range(4)}, (W > 0).sum(1)
    for q in range(4):
        images[q][hit] = colour[q]
    seen = np.zeros(hit.shape, bool)
    seen[hit] = count >= 17
    return images, seen


def paint_steps(steps) -> list[dict]:
    """Images and PSNR (inside the object, against the clean photograph) for every displacement; kept in files."""
    from train3d import Views
    CACHE.mkdir(parents=True, exist_ok=True)
    out, V = [], None
    for D in steps:
        file = CACHE / f"paint_{D:.2f}.npz"
        if not file.exists():
            V = V or Views(size=SIZE)
            i = V.train[VIEW]
            images, seen = best_paint(V, D, V.K[i])
            inside = seen & (cv2.erode(V.M[i], np.ones((5, 5))) > 0.999)
            on = (V.M[i] > 0.02)[..., None]
            x0, y0, x1, y1 = BOX
            byte = lambda I: (255 * np.clip(np.where(on, I, 1.0)[y0:y1, x0:x1], 0, 1) + 0.5).astype(np.uint8)
            psnr = [-10 * np.log10(((images[q] - V.clean[i])[inside] ** 2).mean()) for q in range(4)]
            np.savez_compressed(file, psnr=psnr, photo=byte(V.clean[i]), **{f"degree{q}": byte(images[q]) for q in range(4)})
            print(f"{D:.2f} mm:", np.round(psnr, 2), flush=True)
        out.append(dict(np.load(file)))
    return out


def canvas(width=1280, height=640):
    """An empty picture in which one unit is one pixel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    have = {f.name for f in fontManager.ttflist}
    plt.rcParams["font.family"] = next(f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in have)
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def frame(fig) -> np.ndarray:
    import matplotlib.pyplot as plt
    fig.canvas.draw()
    I = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return I


def paint_frame(D: float, steps, data, photo) -> np.ndarray:
    """One frame: why one colour is not enough (left), the two paintings (middle and right), and the image quality (below left)."""
    fig, ax = canvas()
    here = data[int(np.argmin(np.abs(np.array(steps) - D)))]
    ax.text(28, 46, f"The surface is {D:.2f} mm wrong", fontsize=22, weight="bold", color=NAVY, va="center")
    ax.text(480, 47, "both jars carry the best possible colours for all 42 cameras", fontsize=14, color=GREY, va="center")
    ax.plot((28, 1252), (76, 76), color=NAVY, lw=1.4)

    # the wall of the jar from the side, 21 pixels for a millimetre: three rays meet at a point of the moved surface
    k, x0, y0, R, top = 21, 222, 284, 1500, 112
    s = np.linspace(-182, 182, 100)
    bend = s ** 2 / (2 * R)
    py = y0 - k * D
    ax.plot(x0 + s, y0 + bend, color=GREEN, lw=3.2, solid_capstyle="round", zorder=3)
    ax.plot(x0 + s, py + bend, color=ORANGE, lw=3.2, solid_capstyle="round", zorder=4)
    for slope, c in zip((-0.9, 0.0, 0.9), CAMERAS):
        end, along = np.array([x0 - slope * (py - top), top]), np.array([slope, 1]) / np.hypot(slope, 1)
        side = np.array([along[1], -along[0]])
        ax.fill(*np.stack([end, end + 19 * along + 10 * side, end + 19 * along - 10 * side], 1), fc="white", ec=c, lw=1.6, zorder=8)
        ax.plot(*end, "o", color=c, ms=4.5, zorder=9)
        ax.plot((x0, end[0]), (py, top), color=c, lw=1.5, zorder=2)
        hit = slope * k * D
        y = y0 + hit ** 2 / (2 * R)
        ax.plot((x0, x0 + hit), (py, y), color=c, lw=1.5, ls=(0, (3, 2)), zorder=5)
        ax.plot((x0 + hit - 7, x0 + hit + 7), (y, y), color=c, lw=9, solid_capstyle="butt", zorder=6)
    ax.plot(x0, py, "o", color=NAVY, ms=8, zorder=10)
    ax.text(28, 319, "true surface", color=GREEN, fontsize=12.5, weight="bold", va="center")
    ax.text(416, 319, "moved surface", color=ORANGE, fontsize=12.5, weight="bold", va="center", ha="right")
    ax.text(28, 343, "Three cameras meet at one point and need the", fontsize=12, color=GREY, va="center")
    ax.text(28, 361, "colours of three places of the true paint.", fontsize=12, color=GREY, va="center")

    # image quality against the displacement
    box = (64, 422, 318, 168)
    sub = fig.add_axes((box[0] / 1280, 1 - (box[1] + box[3]) / 640, box[2] / 1280, box[3] / 640))
    P = np.array([d["psnr"] for d in data])
    for q in range(4):
        sub.plot(steps, P[:, q], color=DEGREES[q], lw=2, zorder=3)
        sub.plot(D, here["psnr"][q], "o", color=DEGREES[q], ms=8, mec="white", mew=1.5, zorder=4, clip_on=False)
        sub.text(4.12, P[-1, q], str(q), color=NAVY, fontsize=11.5, va="center")
    sub.text(4.12, P[-1, 3] + 4.4, "degree", color=GREY, fontsize=11, va="center", ha="center")
    sub.axvline(D, color="0.8", lw=1, zorder=1)
    sub.set(xlim=(0, 4), ylim=(14, 44), xticks=range(5), yticks=(20, 30, 40))
    sub.tick_params(length=0, labelsize=11, labelcolor=GREY)
    sub.grid(color="0.92", lw=0.8)
    sub.set_axisbelow(True)
    for side in sub.spines.values():
        side.set_visible(False)
    ax.text(28, 403, "PSNR of this view (dB)", fontsize=12.5, color=NAVY, weight="bold", va="center")
    ax.text(box[0] + box[2] / 2, 620, "displacement of the surface (mm)", fontsize=12, color=GREY, ha="center", va="center")

    for x, q, name, note in ((452, 0, "Constant colours", "degree 0"), (868, 3, "View-dependent colours", "degree 3, the usual setting")):
        I = cv2.resize(here[f"degree{q}"], None, fx=1.16, fy=1.16, interpolation=cv2.INTER_CUBIC)
        h, w = I.shape[:2]
        ax.imshow(I, extent=(x, x + w, 142 + h, 142), interpolation="nearest", aspect="auto", zorder=1)
        ax.text(x + w / 2, 104, name, fontsize=17, weight="bold", color=NAVY, ha="center", va="center")
        ax.text(x + w / 2, 128, note, fontsize=12.5, color=GREY, ha="center", va="center")
        # 24.85 is printed as 24.9, as in the report
        ax.text(x + w / 2, 606, f"{math.floor(10 * round(here['psnr'][q], 2) + 0.5) / 10:.1f} dB", fontsize=20, weight="bold", color=NAVY, ha="center", va="center")
    ax.set(xlim=(0, 1280), ylim=(640, 0))
    return frame(fig)


def load_model(file: Path):
    """A model in the format of 3D Gaussian Splatting, for the renderer of the report."""
    import torch
    from splat3d import Splats
    p = sg.read_ply(file)
    g = lambda *names: np.stack([p[k] for k in names], 1).copy()
    m = Splats(g("x", "y", "z"), np.exp(g("scale_0", "scale_1", "scale_2")), g("rot_0", "rot_1", "rot_2", "rot_3"), 0.5, None, 3)
    m.o.data, m.c0.data = torch.tensor(p["opacity"].copy()), torch.tensor(g("f_dc_0", "f_dc_1", "f_dc_2"))
    m.c1.data = torch.tensor(g(*(f"f_rest_{i}" for i in range(45))).reshape(len(p), 3, 15).transpose(0, 2, 1).copy())
    return m


class Skin:
    """The true jar in soft light, coloured with values that are known at some of its points."""

    def __init__(self, X, read, values: dict, width=5.0, limit=3.0):
        """X: all points; read: which of them have values; values: one array for every map."""
        from scipy.spatial import cKDTree
        from world3d import LEN
        self.jar, self.limit = Jar(), limit
        a, l = np.meshgrid(np.linspace(0, 2 * np.pi, 721), np.linspace(0.5, LEN - 1e-3, 420), indexing="ij")
        place = point(a, l)[0].reshape(-1, 3)
        d, j = cKDTree(X[read]).query(place, 24)
        w = np.exp(-0.5 * (d / width) ** 2) + 1e-30
        self.maps = {k: ((v[j] * w).sum(1) / w.sum(1)).reshape(a.shape).astype(np.float32) for k, v in values.items()}
        d, j = cKDTree(X).query(place, 24)
        w = np.exp(-0.5 * (d / width) ** 2) + 1e-30
        self.known = ((read[j] * w).sum(1) > 0.5 * w.sum(1)).reshape(a.shape).astype(np.float32)          # most splats here were read

    def draw(self, name: str, cam, over=2) -> np.ndarray:
        o = (np.arange(over) + 0.5) / over
        u, v = np.meshgrid((np.arange(cam.w)[:, None] + o).ravel(), (np.arange(cam.h)[:, None] + o).ravel())
        d = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], -1) @ cam.R
        t, a, l = self.jar.cast(cam.eye, d)
        ok = np.isfinite(t)
        light = 0.66 + 0.34 * np.clip(point(a[ok], l[ok])[1] @ SUN, 0, 1)
        x = np.clip(look_up(self.maps[name], a[ok], l[ok]) / self.limit, -1, 1)[:, None]
        known = look_up(self.known, a[ok], l[ok])[:, None]
        tint = np.array([0.93, 0.93, 0.92]) * (1 - np.abs(x)) + np.where(x < 0, (0.05, 0.28, 0.62), (0.84, 0.30, 0.05)) * np.abs(x)
        stripes = 0.5 + 0.5 * np.sign(np.sin((u + v)[ok] / over * 0.9))[:, None]
        nothing = np.array([1.0, 1.0, 1.0]) * (1 - 0.12 * stripes)
        I = np.ones(d.shape)
        I[ok] = (known * tint + (1 - known) * nothing) * light[:, None] ** (0.35 + 0.65 * known)
        return I.reshape(cam.h, over, cam.w, over, 3).mean((1, 3))


def demo_model(angles, size, focal):
    """The demo model, what read finds in it, and cameras around it: the angles are measured from the middle of the real cameras."""
    from splat3d import Camera
    J = ROOT / "demo" / "jar"
    cams = sg.split(sg.load_cameras(J / "cameras.json"), 8)
    x, opacity = sg.load_splats(J / "point_cloud.ply")
    keep = opacity > 0.05
    R = sg.read_surface(x[keep], opacity[keep], cams, [sg.read_image(f)[0] for f in sg.match(cams, J / "renders")])
    middle = np.array([0, 0, 108.0])
    v = np.mean([c.eye - middle for c in cams], 0)
    azimuth, lift, far = np.arctan2(v[1], v[0]), np.arctan2(v[2], np.hypot(v[0], v[1])), np.linalg.norm([c.eye - middle for c in cams], axis=1).mean()
    views = []
    for angle in angles:
        a = azimuth + np.radians(angle)
        eye = middle + far * np.array([np.cos(a) * np.cos(lift), np.sin(a) * np.cos(lift), np.sin(lift)])
        views.append(Camera(eye, middle, size, 2 * np.degrees(np.arctan(size[0] / 2 / focal))))
    return load_model(J / "point_cloud.ply"), R, views


def read_frames(angles, size=(400, 430), focal=1160.0) -> list[np.ndarray]:
    """The demo model from changing directions: its rendering, the offset of its layer, and what is left after the reading."""
    import torch
    from demo.jar import Truth
    model, R, views = demo_model(angles, size, focal)
    ok, truth = R["valid"], Truth()
    before, after = (truth.distance((R["layer"] + s * R["offset"][:, None] * R["normal"])[ok]) for s in (0, 1))
    skin = Skin(R["layer"], ok, dict(before=before, after=after))
    frames = []
    for cam in views:
        with torch.no_grad():
            pictures = (model(cam)[0].numpy().clip(0, 1), skin.draw("before", cam), skin.draw("after", cam))
        fig, ax = canvas(1280, 640)
        ax.text(28, 46, "Good images, sunken splats", fontsize=22, weight="bold", color=NAVY, va="center")
        ax.text(452, 47, "splats that started on the true surface and then learned everything", fontsize=14, color=GREY, va="center")
        ax.plot((28, 1252), (76, 76), color=NAVY, lw=1.4)
        words = (("Rendering of the model", "one pixel of its images covers 1.6 mm"), ("The layer of its splats", f"{np.abs(before).mean():.1f} mm from the true surface"),
                 ("Read from its renderings", f"{np.abs(after).mean():.1f} mm from the true surface"))
        for x0, I, (name, note) in zip((30, 440, 850), pictures, words):
            ax.imshow(I, extent=(x0, x0 + size[0], 142 + size[1], 142), interpolation="nearest", aspect="auto", zorder=1)
            ax.text(x0 + size[0] / 2, 104, name, fontsize=17, weight="bold", color=NAVY, ha="center", va="center")
            ax.text(x0 + size[0] / 2, 128, note, fontsize=12.5, color=GREY, ha="center", va="center")
        s = np.linspace(-1, 1, 256)[None, :, None]
        bar = np.array([0.93, 0.93, 0.92]) * (1 - np.abs(s)) + np.where(s < 0, (0.05, 0.28, 0.62), (0.84, 0.30, 0.05)) * np.abs(s)
        ax.imshow(bar, extent=(640, 1050, 600, 588), aspect="auto", zorder=1)
        for X, word in ((640, "3 mm too deep"), (845, "true surface"), (1050, "3 mm too far out")):
            ax.text(X, 617, word, fontsize=12, color=GREY, ha="center", va="center")
        ax.text(230, 602, "striped: too few cameras, not read", fontsize=12, color=GREY, ha="center", va="center")
        ax.set(xlim=(0, 1280), ylim=(640, 0))
        frames.append(frame(fig))
    print(f"before {np.abs(before).mean():.3f} mm, after {np.abs(after).mean():.3f} mm, pixel {np.median(R['pixel'][ok]):.2f} mm")
    return frames


def blink_frames(box=(392, 190, 528, 276)) -> list[np.ndarray]:
    """One part of held-out view 0, first as the photograph and then as the rendering of MILo (left) and TSGS (right)."""
    media = ROOT / "media"
    photo, *renders = (sg.read_image(media / f"{n}_000000.png")[0] for n in ("gt", "milo", "tsgs"))
    down = [float(np.median(sg.local_shifts(photo, I), 0)[1]) for I in renders]
    x0, y0, x1, y1 = box
    k = 600 / (x1 - x0)
    frames = []
    for rendering in (False, True):
        fig, ax = canvas(1280, 540)
        ax.text(28, 46, "Blink test", fontsize=22, weight="bold", color=NAVY, va="center")
        ax.text(192, 47, "the same windows in the photograph and in the rendering, held-out view 0 of DTU Scan 24", fontsize=14, color=GREY, va="center")
        ax.plot((28, 1252), (76, 76), color=NAVY, lw=1.4)
        for left, name, I, d in zip((28, 652), ("MILo", "TSGS"), renders, down):
            part = cv2.resize(((I if rendering else photo)[y0:y1, x0:x1]).astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            h, w = part.shape[:2]
            ax.imshow(np.clip(part, 0, 1), extent=(left, left + w, 92 + h, 92), interpolation="nearest", aspect="auto", zorder=1)
            for y in (212, 261):                                                       # fixed lines at two window sills of the photograph
                ax.plot((left, left + w), (92 + (y - y0) * k,) * 2, color="white", lw=1.2, ls=(0, (5, 4)), zorder=2)
            ax.text(left + 12, 112, f"rendering of {name}" if rendering else "photograph", fontsize=14, weight="bold", color="white", va="center", zorder=3,
                    bbox=dict(boxstyle="square,pad=0.35", fc=ORANGE if rendering else NAVY, ec="none"))
            ax.text(left + w / 2, 92 + h + 26, f"{name}: about {abs(d):.0f} pixels too {'high' if d < 0 else 'low'}" if abs(d) > 0.5 else f"{name}: in its place",
                    fontsize=16, weight="bold", color=NAVY, ha="center", va="center")
        ax.set(xlim=(0, 1280), ylim=(540, 0))
        frames.append(frame(fig))
    return frames


def save(file: Path, frames: list[np.ndarray], milliseconds: list[int], quality=80) -> None:
    from PIL import Image
    first, *rest = (Image.fromarray(f) for f in frames)
    first.save(file, save_all=True, append_images=rest, duration=milliseconds, loop=0, quality=quality, method=4)
    print(file.name, len(frames), "frames,", round(file.stat().st_size / 1e6, 2), "MB")


def there_and_back(frames: list, step=110, pause=1900) -> tuple[list, list]:
    """Forwards, a pause, backwards, a shorter pause."""
    order = list(range(len(frames))) + list(range(len(frames) - 2, 0, -1))
    times = [step] * len(order)
    times[0], times[len(frames) - 1] = 900, pause
    return [frames[i] for i in order], times


def mesh_picture(angle=-24, size=(400, 430), focal=1160.0, over=3) -> np.ndarray:
    """Three steps next to each other: the rendering of the model, the points of read, and the mesh of mesh."""
    import open3d as o3d
    import torch
    from demo.jar import Truth
    from splat3d import Camera
    model, R, (cam,) = demo_model([angle], size, focal)
    ok = R["valid"]
    x, n = (R["layer"] + R["offset"][:, None] * R["normal"])[ok], R["normal"][ok]
    with torch.no_grad():
        rendering = model(cam)[0].numpy().clip(0, 1)
    big = Camera(cam.eye, np.array([0, 0, 108.0]), (size[0] * over, size[1] * over), 2 * np.degrees(np.arctan(size[0] / 2 / focal)))
    small = lambda I: I.reshape(size[1], over, size[0], over, 3).mean((1, 3))

    dots = np.ones((big.h, big.w, 3), np.float32)
    q = (x - big.eye) @ big.R.T
    front = np.nonzero(((big.eye - x) * n).sum(1) > 0)[0]
    for i in front[np.argsort(-q[front, 2])]:                                                  # far points first
        u = (big.f * q[i, 0] / q[i, 2] + big.cx, big.f * q[i, 1] / q[i, 2] + big.cy)
        shade = 0.45 + 0.55 * max(float(n[i] @ SUN), 0)
        cv2.circle(dots, (round(u[0]), round(u[1])), 6, [c * shade for c in (0.30, 0.55, 0.92)], -1, cv2.LINE_AA)

    mesh = sg.poisson(x, n)[0]
    V, F, N = np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_normals)
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    d = rays(big)
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(big.eye, d.shape), d], -1).astype(np.float32)))
    on, face, uv = (hit[k].numpy() for k in ("t_hit", "primitive_ids", "primitive_uvs"))
    on = np.isfinite(on)
    w = np.stack([1 - uv[on].sum(1), uv[on][:, 0], uv[on][:, 1]], 1)
    m = (N[F[face[on]]] * w[..., None]).sum(1)
    m *= np.sign(-(m * d[on]).sum(1, keepdims=True))                                          # the inside of the jar looks at the camera too
    shade = 0.42 + 0.58 * np.clip(m @ SUN / np.linalg.norm(m, axis=1), 0, 1)
    grey = np.ones(d.shape)
    grey[on] = (shade * np.where(w.min(1) < 0.07, 0.80, 1.0))[:, None] * (0.93, 0.92, 0.89)     # the edges of the triangles are darker
    error = np.abs(Truth().distance(np.asarray(mesh.sample_points_uniformly(20000).points))).mean()

    fig, ax = canvas(1280, 600)
    ax.text(28, 46, "From splats to a mesh", fontsize=22, weight="bold", color=NAVY, va="center")
    ax.text(372, 47, "two commands, no photograph and no depth sensor", fontsize=14, color=GREY, va="center")
    ax.plot((28, 1252), (76, 76), color=NAVY, lw=1.4)
    words = (("Splat model", "its renderings are the only input"), ("read", f"{len(x):,} points with normals"),
             ("mesh", f"{round(len(F), -2):,} triangles, {error:.1f} mm from the true surface"))
    for x0, I, (name, note) in zip((30, 440, 850), (rendering, small(dots), small(grey)), words):
        ax.imshow(np.clip(I, 0, 1), extent=(x0, x0 + size[0], 142 + size[1], 142), interpolation="nearest", aspect="auto", zorder=1)
        ax.text(x0 + size[0] / 2, 104, name, fontsize=17, weight="bold", color=NAVY, ha="center", va="center")
        ax.text(x0 + size[0] / 2, 128, note, fontsize=12.5, color=GREY, ha="center", va="center")
    ax.set(xlim=(0, 1280), ylim=(600, 0))
    print(f"{len(x)} points, {len(F)} triangles, mean distance {error:.3f} mm")
    return frame(fig)


if __name__ == "__main__":
    here = ROOT / "figures"
    if sys.argv[1:] == ["paint"]:
        steps = [round(0.25 * i, 2) for i in range(17)]
        data = paint_steps(steps)
        save(here / "moving_surface.webp", *there_and_back([paint_frame(D, steps, data, data[0]["photo"]) for D in steps]))
    elif sys.argv[1:] == ["read"]:
        turn = 45 * np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))                   # from side to side and back
        save(here / "reading.webp", read_frames(turn), [90] * len(turn))
    elif sys.argv[1:] == ["mesh"]:
        cv2.imwrite(str(here / "mesh.png"), mesh_picture()[..., ::-1])
    elif sys.argv[1:] == ["blink"]:
        save(here / "blink.webp", blink_frames(), [800, 800], quality=90)
    else:
        sys.exit(__doc__)
