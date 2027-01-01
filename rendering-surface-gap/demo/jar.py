"""The painted jar of the report (Section 6.1): a surface that is known exactly, in millimetres.

The profile is a smooth curve through 19 points (radius, height); flutes at the foot and on the lid are added along the normal.
The demo uses it only to check the answers. None of the commands of surface_gap.py knows it.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

PROFILE = np.array([(0, 0), (30, 0), (43, 1), (46, 8), (52, 22), (70, 58), (80, 92), (77, 122), (61, 146), (47, 158), (45, 166), (51, 172), (50, 180),
                    (36, 192), (16, 200), (10, 206), (14, 214), (9, 221), (0, 223)], float)
KNOTS = np.r_[0, np.cumsum(np.hypot(*np.diff(PROFILE, axis=0).T))]
LENGTH = float(KNOTS[-1])
CURVE = CubicSpline(KNOTS, PROFILE, bc_type="clamped")


def flutes(angle, length):
    """Height of the relief above the smooth profile."""
    foot = 1.6 * np.cos(18 * angle) * np.exp(-0.5 * ((length - 75) / 16) ** 2)
    lid = 1.3 * np.cos(10 * angle + 0.3 * np.sin(length / 6)) * np.exp(-0.5 * ((length - 190) / 9) ** 2)
    return foot + lid


def surface(angle, length):
    """Points at the angle around the axis and the length along the profile, and their outward normals."""
    def place(a, s):
        r, z = np.moveaxis(CURVE(s), -1, 0)
        dr, dz = np.moveaxis(CURVE(s, 1), -1, 0)
        up = flutes(a, s) / np.hypot(dr, dz)
        return np.stack([(r + up * dz) * np.cos(a), (r + up * dz) * np.sin(a), z - up * dr], -1)

    e = 1e-3
    n = np.cross(place(angle + e, length) - place(angle - e, length), place(angle, length + e) - place(angle, length - e))
    return place(angle, length), n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


class Truth:
    """Signed distances to the surface: positive outside. Nearest of 346,000 points of the surface, then the tangent plane there."""

    def __init__(self, around: int = 720, along: int = 480):
        a, s = np.meshgrid(np.linspace(0, 2 * np.pi, around, endpoint=False), np.linspace(0.5, LENGTH - 1e-3, along), indexing="ij")
        X, n = surface(a, s)
        self.X, self.n = X.reshape(-1, 3), n.reshape(-1, 3)
        self.tree = cKDTree(self.X)

    def distance(self, x: np.ndarray) -> np.ndarray:
        j = self.tree.query(x, workers=-1)[1]
        return ((x - self.X[j]) * self.n[j]).sum(1)
