"""The commands shift, width, steps and read of surface_gap.py on the files of this folder. Nothing is downloaded.

Use it with:  python surface_gap.py demo
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import surface_gap as sg
from demo.jar import Truth

ROOT = Path(__file__).resolve().parent.parent
JAR = ROOT / "demo" / "jar"
RAW = ROOT / "results" / "raw"


def call(*words) -> None:
    """Print a command as it would be typed, and run it."""
    parts = []
    for w in (str(w).replace(str(ROOT) + "/", "") for w in words):
        if w.startswith("--") or not parts:
            parts.append(w)
        else:
            parts[-1] += " " + w
    lines = ["$ python surface_gap.py"]
    for part in parts:                                                               # an option stays together with its values
        if len(lines[-1]) + len(part) > 100:
            lines[-1] += " \\"
            lines.append("     ")
        lines[-1] += " " + part
    print("\n".join(lines) + "\n")
    sg.main([str(w) for w in words])


def probes() -> tuple:
    """Two recorded trial steps on DTU Scan 24: allowed motion (mm), loss of foreground PSNR (dB), gain of the Chamfer distance (mm)."""
    unit = 231.06798                                                                  # millimetres per unit of the archived cameras
    out = []
    for name, size in (("gaugesplat", 1.015625e-4), ("rayot", 3.0e-3)):
        gate = json.loads((RAW / name / f"{name}_gate.json").read_text())
        out.append((size * unit, gate["images"]["foreground_psnr_drop"], gate["geometry"]["baseline_chamfer"] - gate["geometry"]["candidate_chamfer"]))
    return out[0], out[1], 0.02 * gate["geometry"]["baseline_chamfer"]


def skin(cam: sg.Camera, x, normal, value, limit: float, size: int = 3) -> np.ndarray:
    """Picture of a value on the surface: blue below zero, orange above, full colour at the limit; white background."""
    cam = cam.resized(cam.width * size, cam.height * size)
    front = np.nonzero(((cam.eye - x) * normal).sum(1) > 0.05 * np.linalg.norm(cam.eye - x, axis=1))[0]
    uv, z = cam.project(x[front])
    Z = sg.front(cam, x, 6 * size)
    near = z < Z[tuple(np.clip((uv / (6 * size)).astype(int), 0, np.array(Z.shape[::-1]) - 1).T[::-1])] + 14
    front, uv = front[near], uv[near]
    g = np.stack(np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5), -1).reshape(-1, 2)
    d, j = cKDTree(uv).query(g, 12, workers=-1)
    w = np.exp(-0.5 * (d / (1.6 * size)) ** 2) + 1e-12
    mean = lambda v: (w[..., None] * v[front][j].reshape(len(g), 12, -1)).sum(1) / w.sum(1)[:, None]
    n = mean(normal)
    light = np.array([0.62, -0.45, 0.64])
    shade = 0.66 + 0.34 * np.clip(n @ light / np.linalg.norm(n, axis=1), 0, 1)
    v = np.clip(mean(value[:, None]) / limit, -1, 1)
    colour = np.array([0.93, 0.93, 0.92]) * (1 - np.abs(v)) + np.where(v < 0, [0.05, 0.28, 0.62], [0.84, 0.30, 0.05]) * np.abs(v)
    picture = np.where((d[:, :1] < 2.2 * size), colour * shade[:, None], 1.0)
    return picture.reshape(cam.height, cam.width, 3)


def run(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    print("1. FIRST OF ALL: do the renderings lie where the photographs are? Three recorded renderings of DTU Scan 24\n")
    call("shift", "--photos", ROOT / "media" / "gt_000000.png", "--renders", *(ROOT / "media" / f"{n}_000000.png" for n in ("milo", "tracesplat", "tsgs")))

    print("\n\n2. BEFORE THE TRAINING: how far could the surface move? The cameras of DTU Scan 24 and one image of the scan\n")
    call("width", "--cameras", RAW / "vp0" / "cameras.json", "--image", ROOT / "media" / "gt_000000.png", "--white-background", "--hold-out", 8,
         "--psnr", 29.1, 40, "--unit-mm", 231.068, "--plot", out / "width.png")

    print("\n\n3. DURING THE TRAINING: can the two limits of the DTU study be met together? Its two recorded trial steps\n")
    small, large, gain = probes()
    number = lambda t: [f"{v:.4g}" for v in t]
    call("steps", "--small", *number(small), "--large", *number(large), "--max-loss", 0.1, "--min-gain", f"{gain:.4g}")

    print("\n\n4. AFTER THE TRAINING: where do the model's own renderings place the surface? A model of the painted jar\n")
    call("read", "--ply", JAR / "point_cloud.ply", "--cameras", JAR / "cameras.json", "--images", JAR / "renders", "--hold-out", 8, "--unit-mm", 1, "--out", out / "surface.ply")
    check(out)
    return 0


def check(out: Path) -> tuple[float, float]:
    """Compare the reading with the true surface, which is known for the jar."""
    x, opacity = sg.load_splats(JAR / "point_cloud.ply")
    x = x[opacity > 0.05]
    p = sg.read_ply(out / "surface.ply")
    y, n = (np.stack([p[k] for k in v], 1).astype(float) for v in (("x", "y", "z"), ("nx", "ny", "nz")))
    start = y - p["offset"].astype(float)[:, None] * n                               # the layer of the splats
    truth = Truth()
    before, after = truth.distance(start), truth.distance(y)
    print(f"\nTRUTH (known only for this jar): the layer lies {np.abs(before).mean():.2f} mm from the true surface, "
          f"the points that were read {np.abs(after).mean():.2f} mm")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cams = sg.split(sg.load_cameras(JAR / "cameras.json"), 8)
    cam, limit = cams[18], 3.0
    image = sg.read_image(JAR / "renders" / f"{cam.name}.png")[0]
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.9), layout="constrained")
    part = (slice(8, 142), slice(40, 160))
    big = tuple(slice(3 * s.start, 3 * s.stop) for s in part)
    for a, picture, title in zip(ax, (image[part], skin(cam, start, n, before, limit)[big], skin(cam, y, n, after, limit)[big]),
                                 ("one rendering of the model", f"layer of the splats: {np.abs(before).mean():.2f} mm off", f"read from the renderings: {np.abs(after).mean():.2f} mm off")):
        a.imshow(picture, interpolation="nearest")
        a.set_title(title, fontsize=11)
        a.axis("off")
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    shades = LinearSegmentedColormap.from_list("offset", [(0.05, 0.28, 0.62), (0.93, 0.93, 0.92), (0.84, 0.30, 0.05)])
    fig.colorbar(ScalarMappable(Normalize(-limit, limit), shades), ax=ax, shrink=0.7, label="distance to the true surface (mm)")
    fig.savefig(out / "read.png", dpi=150)
    plt.close(fig)
    print("picture:", out / "read.png")
    return float(np.abs(before).mean()), float(np.abs(after).mean())
