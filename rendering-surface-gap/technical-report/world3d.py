"""A painted jar with an exactly known surface, seen by the calibrated cameras of DTU Scan 24. Lengths in millimetres.
The surface is given by a function, so that true depths, true normals and surfaces displaced by any amount are exact. The photographs are made by casting rays at the surface (open3d, 4 x 4 rays per pixel);
the light that arrives at every point is integrated once and does not depend on the camera, so that a correct model needs no view-dependent colour. gloss > 0 adds a glaze whose highlights do depend on it."""
import json, os
import numpy as np
from scipy.interpolate import CubicSpline
H = os.path.dirname(os.path.abspath(__file__)); TEST = (0, 8, 16, 24, 32, 40, 48); UNIT = 231.0680          # millimetres per unit of the stored cameras, out/r1_recorded.json
_z = np.array([(0, 0), (30, 0), (43, 1), (46, 8), (52, 22), (70, 58), (80, 92), (77, 122), (61, 146), (47, 158), (45, 166), (51, 172), (50, 180), (36, 192), (16, 200), (10, 206), (14, 214), (9, 221), (0, 223)], float)          # profile: radius and height
_s = np.r_[0, np.cumsum(np.hypot(*np.diff(_z, axis=0).T))]; _f = CubicSpline(_s, _z, bc_type="clamped"); LEN = float(_s[-1]); TOP = 223.0


def _wave(a, s, k, seed, n):  # smooth periodic noise around the jar on the grid of the angles a and the lengths s, band-limited
    r = np.random.default_rng(seed); m, w, c, f = r.integers(-k, k + 1, n), r.uniform(-k / 75, k / 75, n), r.normal(size=n), r.uniform(0, 6.28, n); A, S = np.outer(a, m), np.outer(s, w) + f; return ((np.cos(A) * c) @ np.cos(S).T - (np.sin(A) * c) @ np.sin(S).T).astype(np.float32) / np.float32(np.sqrt(n / 2))


def relief(a, s): return 1.6 * np.cos(18 * a) * np.exp(-0.5 * ((s - 75) / 16) ** 2) + 1.3 * np.cos(10 * a + 0.3 * np.sin(s / 6)) * np.exp(-0.5 * ((s - 190) / 9) ** 2)          # flutes at the foot and on the lid


def point(a, s, D=0.0):
    """Places on the surface at the angle a and the length s along the profile, moved by D along the outward normal; also returns the normals."""
    f = lambda a, s: (lambda R, d: (lambda m, r: np.stack([(R[..., 0] + r * m[..., 0]) * np.cos(a), (R[..., 0] + r * m[..., 0]) * np.sin(a), R[..., 1] + r * m[..., 1]], -1))(np.stack([d[..., 1], -d[..., 0]], -1) / np.linalg.norm(d, axis=-1, keepdims=True), relief(a, s)))(_f(s), _f(s, 1))
    e = 1e-3; X = f(a, s); n = np.cross(f(a + e, s) - f(a - e, s), f(a, s + e) - f(a, s - e)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12); return X + np.asarray(D)[..., None] * n, n


CREAM, COBALT, TERRA, TEAL, OCHRE, INK = (np.array(c) for c in ((0.90, 0.85, 0.74), (0.10, 0.19, 0.50), (0.74, 0.28, 0.15), (0.07, 0.45, 0.43), (0.88, 0.60, 0.16), (0.13, 0.11, 0.14)))
_step = lambda x, w=0.6: np.clip(x / w * 0.5 + 0.5, 0, 1)          # a painted edge, w millimetres soft


def paint(na=3072, ns=1664):
    """The painting, unrolled: angle x length along the profile x colour. Bands with waves, triangles, leaves and a wide band of organic shapes."""
    a0, s0 = np.linspace(0, 2 * np.pi, na, dtype=np.float32), np.linspace(0, LEN, ns, dtype=np.float32); a, s = np.meshgrid(a0, s0, indexing="ij"); C = np.empty(a.shape + (3,), np.float32); C[:] = CREAM; R = np.broadcast_to(_f(s0)[:, 0].astype(np.float32), a.shape)
    def mix(c, lo, hi, m=None):  # paint the colour c between the lengths lo and hi where m is positive
        i, j = np.searchsorted(s0, lo - 1), np.searchsorted(s0, hi + 1); k = _step(s[:, i:j] - lo) * _step(hi - s[:, i:j]) * (1 if m is None else np.clip(m(a[:, i:j], s[:, i:j], slice(i, j)) * 0.5 + 0.5, 0, 1)); C[:, i:j] += (np.asarray(c, np.float32) - C[:, i:j]) * k[..., None].astype(np.float32)
    C *= (1 + 0.05 * _wave(a0, s0, 14, 1, 24))[..., None]; arc = lambda a, j, n, f: (np.mod(a * n / (2 * np.pi) + f, 1) - 0.5) * 2 * np.pi / n * R[:, j]          # cloudy ground; distance along the girth to the middle of one of n fields
    mix(TERRA, 44, 50); mix(INK, 50, 51.6); mix(COBALT, 51.6, 62, lambda a, s, j: (s - 56.5 - 3.2 * np.sin(20 * a)) / 0.8); mix(OCHRE, 62, 64.5); mix(TEAL, 64.5, 80, lambda a, s, j: s - 64.5 - 28 * np.abs(np.mod(a * 24 / (2 * np.pi), 1) - 0.5)); mix(OCHRE, 64.5, 80, lambda a, s, j: (3.2 - np.hypot(arc(a, j, 24, 0.5), s - 75.5)) / 0.8); mix(INK, 80, 81.8)
    w, v, u = _wave(a0, s0, 9, 7, 26), _wave(a0, s0, 11, 9, 26), _wave(a0, s0, 20, 13, 30); mix(COBALT, 81.8, 148, lambda a, s, j: (w[:, j] - 0.35) * 5.5); mix(TERRA, 81.8, 148, lambda a, s, j: (v[:, j] - 0.75) * 5.5); mix(CREAM, 81.8, 148, lambda a, s, j: 0.9 - np.abs(w[:, j] - 0.75) * 9); mix(OCHRE, 81.8, 148, lambda a, s, j: np.minimum((u[:, j] - 1.15) * 4, (0.2 - w[:, j]) * 5.5)); mix(TEAL, 81.8, 148, lambda a, s, j: np.minimum(0.8 - np.abs(v[:, j] + 0.55) * 8, (0.25 - w[:, j]) * 5.5))
    leaf = lambda a, s, j: 5 * (1 - ((s - 158) / 7.5) ** 2 - (np.abs(arc(a, j, 16, 0)) / 5.2) ** 1.3); mix(INK, 148, 149.8); mix(TEAL, 149.8, 166, leaf); mix(CREAM, 149.8, 166, lambda a, s, j: np.minimum((0.5 - np.abs(arc(a, j, 16, 0))) * 2, leaf(a, s, j))); mix(TERRA, 166, 169); mix(COBALT, 169, 176, lambda a, s, j: 2.2 * np.sin(36 * a)); mix(OCHRE, 176, 178.5)
    mix(COBALT, 182, 206, lambda a, s, j: 2.6 * np.sin(10 * a + 0.3 * np.sin(s / 6))); mix(TERRA, 206, 209); mix(OCHRE, 224, 260)
    zig = lambda a, s, j, c: s - c - 9 * np.abs(np.mod(a * 20 / (2 * np.pi), 1) - 0.5) * 2; mix(COBALT, 228, 258, lambda a, s, j: (1.7 - np.abs(zig(a, s, j, 239))) / 0.8); mix(TERRA, 228, 258, lambda a, s, j: (2.3 - np.hypot(arc(a, j, 20, 0), s - 241)) / 0.8); mix(CREAM, 228, 258, lambda a, s, j: (1.9 - np.hypot(arc(a, j, 20, 0.5), s - 250)) / 0.8); mix(INK, 260, 261.6)
    mix(COBALT, 262, 290, lambda a, s, j: 4 * (1 - ((s - 274) / 10.5) ** 2 - (np.abs(arc(a, j, 12, 0)) / 5.0) ** 1.4)); mix(OCHRE, 262, 290, lambda a, s, j: 4 * (1 - ((s - 272) / 5) ** 2 - (np.abs(arc(a, j, 12, 0)) / 2.2) ** 1.4)); mix(TERRA, 262, 290, lambda a, s, j: (1.5 - np.hypot(arc(a, j, 12, 0.5), s - 267)) / 0.7); mix(TEAL, 292, 297); mix(OCHRE, 300, 312); mix(COBALT, 300, 312, lambda a, s, j: 2.0 * np.sin(8 * a)); return np.clip(C, 0.02, 0.98)


def look_up(G, a, s):
    """Values of a grid (angle x length) at any places, linear between the grid points."""
    import cv2
    y = (np.mod(a, 2 * np.pi) / (2 * np.pi) * (G.shape[0] - 1)).astype(np.float32).ravel(); x = (np.clip(s, 0, LEN) / LEN * (G.shape[1] - 1)).astype(np.float32).ravel(); n = len(x); m = 16384; k = -n % m; x, y = np.pad(x, (0, k)).reshape(-1, m), np.pad(y, (0, k)).reshape(-1, m); o = cv2.remap(G, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); return o.reshape((-1,) + G.shape[2:])[:n].reshape(np.shape(a) + G.shape[2:])


def sky(d):  # light from the direction d: a large soft window at the upper left, a weaker one at the right, grey elsewhere, a bright table below
    l = lambda v, k: np.exp(k * (d @ (np.array(v) / np.linalg.norm(v)) - 1)); return 0.55 + 2.1 * l((0.9, -0.9, 1.0), 6) + 0.7 * l((0.7, 1.0, 0.5), 5) + 0.25 * np.clip(d[..., 2], 0, 1) - 0.18 * (d[..., 2] < 0)


class Jar:
    def __init__(s, na=720, ns=480, D=None, gloss=0.0):
        """D: function (angle, length) -> displacement, or None; the displaced jar carries its paint along the normals."""
        import open3d as o3d
        s.gloss = gloss; a = np.linspace(0, 2 * np.pi, na + 1); l = np.linspace(0.5, LEN - 1e-3, ns); A, L = np.meshgrid(a, l, indexing="ij"); s.D = (lambda a, l: 0 * a) if D is None else D; f = os.environ.get("JAR_CACHE", "") + f".{na}x{ns}.npy"; V = np.load(f) if D is None and os.path.exists(f) else point(A, L, s.D(A, L))[0]
        if D is None and f[0] != "." and not os.path.exists(f): np.save(f, V)
        i = np.arange((na + 1) * ns).reshape(na + 1, ns); p, q, r, t = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); s.F = np.concatenate([np.stack([p, q, r], 1), np.stack([p, r, t], 1)]).astype(np.uint32); s.V = V.reshape(-1, 3).astype(np.float32); s.P = np.stack([A, L], -1).reshape(-1, 2)
        s.scene = o3d.t.geometry.RaycastingScene(nthreads=4); s.scene.add_triangles(o3d.core.Tensor(s.V), o3d.core.Tensor(s.F)); s.T = lambda x: o3d.core.Tensor(x.astype(np.float32)); s.light = None

    def cast(s, O, d):
        """First hits of rays with any length of d: distance in units of d (inf: none), angle and length along the profile."""
        h = s.scene.cast_rays(s.T(np.concatenate([np.broadcast_to(O, d.shape), d], -1))); t = h["t_hit"].numpy(); f = h["primitive_ids"].numpy(); uv = h["primitive_uvs"].numpy(); ok = np.isfinite(t); w = np.stack([1 - uv[..., 0] - uv[..., 1], uv[..., 0], uv[..., 1]], -1); Q = np.zeros(t.shape + (2,)); Q[ok] = (s.P[s.F[f[ok]]] * w[ok][:, :, None]).sum(1); return t, Q[..., 0], Q[..., 1]

    def bake(s, n=256, seed=0):
        """The painting and the light that arrives at the points of the surface (the table below the jar sends light up); kept in the file JAR_CACHE."""
        f = os.environ.get("JAR_CACHE", "")
        if f and os.path.exists(f): z = np.load(f); s.tex, s.light = z["tex"], z["light"]; return s
        a, l = np.linspace(0, 2 * np.pi, 97), np.linspace(0, LEN, 128); A, L = np.meshgrid(a, np.clip(l, 0.5, LEN - 1e-3), indexing="ij"); X, N = point(A, L); r = np.random.default_rng(seed); u, v = (np.arange(n) + 0.5) / n, np.mod(np.arange(n) * 0.6180339887 + r.random(A.shape + (1,)), 1); up = np.where(np.abs(N[..., 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]); t = np.cross(up, N); t /= np.linalg.norm(t, axis=-1, keepdims=True); q = np.sqrt(u) * np.cos(2 * np.pi * v); p = np.sqrt(u) * np.sin(2 * np.pi * v); d = q[..., None] * t[..., None, :] + p[..., None] * np.cross(N, t)[..., None, :] + np.sqrt(1 - u)[:, None] * N[..., None, :]
        free = np.isinf(s.scene.cast_rays(s.T(np.concatenate([np.broadcast_to((X + 0.3 * N)[..., None, :], d.shape), d], -1)))["t_hit"].numpy()); E = ((sky(d) * np.where(free, 1, 0.25)).mean(-1) / 1.28).astype(np.float32); E[0] = E[-1] = (E[0] + E[-1]) / 2; s.tex, s.light = paint(), E
        if f: np.savez(f, tex=s.tex, light=s.light)
        return s

    def radiance(s, a, l, d):
        """Colour that leaves the point (a, l) against the direction d of the ray."""
        if s.light is None: s.bake()
        C = look_up(s.tex, a, l) * look_up(s.light, a, l)[..., None]
        if s.gloss: N = point(a, l)[1]; d = d / np.linalg.norm(d, axis=-1, keepdims=True); c = np.clip(-(d * N).sum(-1), 0, 1); m = d + 2 * c[..., None] * N; C = C + s.gloss * (0.04 + 0.96 * (1 - c) ** 5)[..., None] * (sky(m) - 0.4)[..., None] * 1.6
        return np.clip(C, 0, 1)

    def photo(s, cam, over=4, noise=0.0, rng=None, bg=1.0):
        """Image, share of the jar in every pixel, and the exact depth of the centre of every pixel (nan: background)."""
        o = (np.arange(over) + 0.5) / over; u, v = np.meshgrid((np.arange(cam.w)[:, None] + o).ravel(), (np.arange(cam.h)[:, None] + o).ravel()); d = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], -1) @ cam.R; t, a, l = s.cast(cam.eye, d); ok = np.isfinite(t); C = np.full(d.shape, bg); C[ok] = s.radiance(a[ok], l[ok], d[ok]); f = lambda x: x.reshape(cam.h, over, cam.w, over, -1).mean((1, 3)); I = f(C); M = f(ok.astype(float))[..., 0]; z, _, _ = s.cast(cam.eye, cam.rays().astype(float)); z = np.where(np.isfinite(z), z, np.nan)
        return (I + noise * (rng or np.random.default_rng(0)).standard_normal(I.shape) * (M[..., None] > 0)).astype(np.float32), M.astype(np.float32), z


def cameras(file, size=(200, 150), unit=UNIT):
    """The 49 calibrated cameras of DTU Scan 24 around the jar: same distances, angles and field of view; the jar stands upright in the images. Returns cameras and the numbers of the 42 training cameras."""
    from splat3d import Camera
    c = json.load(open(file)); C = np.array([x["position"] for x in c]); R = np.array([x["rotation"] for x in c]).transpose(0, 2, 1); d = R[:, 2]; X = np.linalg.solve(sum(np.eye(3) - np.outer(v, v) for v in d), sum((np.eye(3) - np.outer(v, v)) @ p for v, p in zip(d, C)))
    up = np.linalg.svd(R[:, 0])[2][2]; up *= -np.sign((R[:, 1] @ up).mean()); f = (C - X).mean(0); f -= (f @ up) * up; f /= np.linalg.norm(f); B = np.stack([f, np.cross(up, f), up]); out = []
    for i in range(len(c)): k = Camera((1, 0, 0), (0, 0, 0), size, 30); k.R = R[i] @ B.T; k.eye = unit * B @ (C[i] - X) + (0, 0, TOP / 2); k.f = c[i]["fx"] * size[0] / c[i]["width"]; k.cx, k.cy = size[0] / 2, size[1] / 2; k.sync(); out.append(k)
    return out, [i for i in range(len(c)) if i not in TEST]
