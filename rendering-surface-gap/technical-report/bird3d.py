"""A painted bird with an exactly known surface: the second object of the tests in space. Lengths in millimetres, same size, cameras and light as the jar of world3d.py.
The bird has no axis of rotation. It has hollow places (neck, under the tail), creases (around the wings), thin parts (tail, beak, crest) and flat ones. Its surface is the zero set of a function that joins ellipsoids, spheres and cones smoothly;
the paint is a function of the place, so that it has no seams and no finite resolution."""
import os
import numpy as np
import numba as nb
from world3d import CREAM, COBALT, TERRA, TEAL, OCHRE, INK, sky
TURN = np.radians(24.0); SHIFT = 16.0                    # the bird looks a little towards the cameras; its middle lies on the axis


def to_bird(X):
    """World (x towards the cameras, y to the right, z up) -> bird (u from tail to head, v across, w up)."""
    c, s = np.cos(TURN), np.sin(TURN); return np.stack([s * X[..., 0] + c * X[..., 1] - SHIFT, c * X[..., 0] - s * X[..., 1], X[..., 2]], -1)


def to_world(Q): c, s = np.cos(TURN), np.sin(TURN); u = Q[..., 0] + SHIFT; return np.stack([s * u + c * Q[..., 1], c * u - s * Q[..., 1], Q[..., 2]], -1)


@nb.njit(inline="always")
def _egg(u, v, w, cu, cv, cw, ru, rv, rw, tilt):
    c, s = np.cos(tilt), np.sin(tilt); a, b = u - cu, w - cw; p, q, r = (c * a + s * b) / ru, (v - cv) / rv, (-s * a + c * b) / rw; k0 = np.sqrt(p * p + q * q + r * r); k1 = np.sqrt((p / ru) ** 2 + (q / rv) ** 2 + (r / rw) ** 2); return k0 * (k0 - 1) / max(k1, 1e-9)


@nb.njit(inline="always")
def _rod(u, v, w, au, aw, bu, bw, ra, rb):
    """Round cone in the plane v = 0 between two balls."""
    du, dw = bu - au, bw - aw; t = min(max(((u - au) * du + (w - aw) * dw) / (du * du + dw * dw), 0.0), 1.0); return np.sqrt((u - au - t * du) ** 2 + v * v + (w - aw - t * dw) ** 2) - (ra + t * (rb - ra))


@nb.njit(inline="always")
def _join(a, b, k): h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * k * 0.25


@nb.njit(parallel=True, cache=True)
def parts(Q):
    """Joined function and the functions of the parts: body, head, beak, tail, wing, crest, foot."""
    n = len(Q); D = np.empty((n, 8))
    for i in nb.prange(n):
        u, v, w = Q[i]; av = abs(v)
        body = _egg(u, v, w, 0.0, 0.0, 99.0, 80.0, 52.0, 55.0, 0.30)
        head = _join(_rod(u, v, w, 46.0, 130.0, 63.0, 166.0, 32.0, 29.0), _egg(u, v, w, 66.0, 0.0, 173.0, 33.0, 30.0, 31.0, 0.0), 14.0)
        beak = _rod(u, v, w, 92.0, 171.0, 121.0, 162.0, 10.5, 3.0)
        tail = _egg(u, v, w, -100.0, 0.0, 104.0, 58.0, 14.0 + 20.0 * min(max((-60.0 - u) / 80.0, 0.0), 1.0), 8.5, -0.42)
        wing = _egg(u, av, w, -14.0, 43.0, 108.0, 58.0, 17.0, 33.0, 0.12)
        crest = min(min(_rod(u, v, w, 66.0, 198.0, 72.0, 212.0, 7.0, 5.0), _rod(u, v, w, 54.0, 198.0, 54.0, 213.0, 7.0, 5.0)), _rod(u, v, w, 43.0, 192.0, 36.0, 206.0, 7.0, 5.0))
        r = np.sqrt(u * u + v * v); foot = max(r - (40.0 - 0.62 * min(max(w, 0.0), 34.0) + 2.0 * np.exp(-0.5 * ((w - 12.0) / 4.0) ** 2)), max(w - 52.0, 1.5 - w)) * 0.85
        d = _join(body, head, 26.0); d = _join(d, tail, 20.0); d = _join(d, wing, 5.0); d = _join(d, beak, 7.0); d = _join(d, crest, 6.0); d = _join(d, foot, 12.0); D[i, 0] = d; D[i, 1] = body; D[i, 2] = head; D[i, 3] = beak; D[i, 4] = tail; D[i, 5] = wing; D[i, 6] = crest; D[i, 7] = foot
    return D


def field(Q): return parts(Q.reshape(-1, 3))[:, 0].reshape(Q.shape[:-1])


def gradient(Q, e=0.05): return np.stack([(field(Q + e * v) - field(Q - e * v)) / (2 * e) for v in np.eye(3)], -1)


def mesh(h=1.0):
    """Triangles of the zero set: one vertex in every cell of a grid that the surface crosses, moved onto the surface."""
    lo, hi = np.array([-170.0, -75.0, -4.0]), np.array([132.0, 75.0, 224.0]); n = np.ceil((hi - lo) / h).astype(int) + 1; ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]; F = np.empty(n, np.float32)
    for i in range(n[0]): g = np.stack(np.meshgrid(ax[0][i:i + 1], ax[1], ax[2], indexing="ij"), -1); F[i] = field(g)[0]
    I = F < 0; c = np.zeros(tuple(n - 1), np.int8)
    for a in (0, 1):
        for b in (0, 1):
            for d in (0, 1): c += I[a:n[0] - 1 + a, b:n[1] - 1 + b, d:n[2] - 1 + d]
    cell = (c > 0) & (c < 8); idx = np.full(cell.shape, -1, np.int64); q = np.argwhere(cell); idx[cell] = np.arange(len(q)); V = lo + h * (q + 0.5); T = []
    for _ in range(12): G = gradient(V); V = V - (field(V) / (G ** 2).sum(-1).clip(1e-6))[:, None] * G
    for k in range(3):                                                         # every grid line between a point inside and one outside carries a square
        a, b = [(1, 2), (2, 0), (0, 1)][k]; s0 = [slice(1, -1)] * 3; s0[k] = slice(0, -1); s1 = [slice(1, -1)] * 3; s1[k] = slice(1, None); A, B = I[tuple(s0)], I[tuple(s1)]; e = np.argwhere(A != B); o = np.ones(3, int); o[k] = 0; e = e + o; ea, eb = np.eye(3, dtype=int)[a], np.eye(3, dtype=int)[b]; g = lambda x: idx[x[:, 0], x[:, 1], x[:, 2]]; p = np.stack([g(e - ea - eb), g(e - eb), g(e), g(e - ea)], 1); flip = ~I[e[:, 0], e[:, 1], e[:, 2]]; p[flip] = p[flip][:, ::-1]; T += [p[:, [0, 1, 2]], p[:, [0, 2, 3]]]
    T = np.concatenate(T); A = V[T]; out = (A[:, 0] * np.cross(A[:, 1], A[:, 2])).sum() > 0; return V, (T if out else T[:, ::-1]).astype(np.uint32)          # the triangles face outwards


_step = lambda x, w=0.6: np.clip(x / w * 0.5 + 0.5, 0, 1)


def _clouds(Q, seed=5, n=22, k=0.11):
    r = np.random.default_rng(seed); W = r.normal(size=(n, 3)) * k; f = r.uniform(0, 6.28, n); c = r.normal(size=n) / np.sqrt(n / 2); return np.cos(Q @ W.T + f) @ c


def paint(Q):
    """Colour at places of the surface (bird coordinates)."""
    D = parts(Q); u, v, w = Q.T; av = np.abs(v); C = np.empty(Q.shape); C[:] = CREAM
    def mix(c, m): C[:] += (c - C) * np.clip(m, 0, 1)[:, None]
    band = lambda x, lo, hi, s=0.6: _step(x - lo, s) * _step(hi - x, s)
    # body: clouds of colour on the back, rows of drops on the breast
    c, s = np.cos(0.30), np.sin(0.30); a, b = c * u + s * (w - 99), -s * u + c * (w - 99); ang = np.arctan2(b, av) ; n1, n2 = _clouds(Q, 5, 22, 0.085), _clouds(Q, 9, 22, 0.10); back = _step(ang - 0.42 - 0.05 * np.sin(a / 5.0), 0.03); mix(TEAL, back); mix(COBALT, back * _step((n1 - 0.30) * 6)); mix(OCHRE, back * _step((n2 - 0.95) * 6)); mix(CREAM, back * _step(0.55 - np.abs(n1 - 0.30) * 6))
    row = np.floor(a / 11.0); x = a - 11.0 * (row + 0.5); y = ang * 52 + 5.5 * (row % 2); y = np.mod(y, 11.0) - 5.5; drop = 3.2 - np.hypot(x, y * (1 + 0.05 * x)); front = (1 - back) * _step(ang + 1.25, 0.05); pick = np.mod(row, 3); mix(TERRA, front * _step(drop) * (pick == 0)); mix(COBALT, front * _step(drop) * (pick == 1)); mix(OCHRE, front * _step(drop) * (pick == 2)); mix(CREAM, front * _step(1.1 - np.hypot(x, y)))
    mix(INK, band(ang, 0.375, 0.405, 0.02)); mix(TERRA, (1 - back) * _step(-ang - 1.25, 0.05))
    # neck and head: rings, then a cap with an eye
    neck = _step((D[:, 1] - D[:, 2]) - 2.0); z = (u - 46) * 0.42 + (w - 130) * 0.907; mix(TERRA, neck); mix(INK, neck * band(z, -4, -2.4)); mix(OCHRE, neck * band(z, -2.4, 3)); mix(COBALT, neck * band(z, 3, 12)); mix(CREAM, neck * band(z, 3, 12) * _step(2.3 * np.sin(np.arctan2(v, u - 50) * 9) - (z - 7.5)) * _step(4.4 - np.abs(z - 7.5))); mix(OCHRE, neck * band(z, 12, 14.5)); mix(INK, neck * band(z, 14.5, 16))
    face = neck * _step(z - 16); mix(CREAM, face); p9 = np.arctan2(v, u - 52) * 11; low = face * _step(33 - z, 1.0); mix(TEAL, low * band(z, 18.5, 31) * _step(5.2 * np.cos(p9) - 0.9 * np.abs(z - 24.5) + 0.3)); mix(CREAM, low * _step(1.2 - np.abs(z - 24.5)) * _step(np.cos(p9) * 4 - 1.5)); mix(TERRA, low * _step(2.3 - np.hypot((np.mod(p9 / (2 * np.pi), 1) - 0.5) * 15, z - 24.5))); line = 177 - 0.35 * (u - 66) + 2.0 * np.sin(u / 2.6); mix(COBALT, face * _step(w - line)); mix(INK, face * band(w - line, -1.4, 0)); mix(TEAL, face * _step(w - line) * _step((_clouds(Q, 12, 22, 0.16) - 0.25) * 5)); e = np.hypot(u - 78, w - 177); mix(CREAM, face * _step(9.0 - e)); mix(TERRA, face * band(e, 6.4, 8.0)); mix(INK, face * _step(4.6 - e)); mix(np.ones(3), face * _step(1.4 - np.hypot(u - 79.6, w - 178.8))); ch = np.hypot(u - 76, w - 160); mix(TERRA, face * _step(5.5 - ch)); mix(OCHRE, face * _step(2.4 - ch))
    # beak, crest
    k = _step(np.minimum(D[:, 2], D[:, 1]) - D[:, 3] - 1.5); mix(OCHRE, k); mix(INK, k * _step(0.7 - np.abs(w - (167.0 - 0.31 * (u - 105))))); mix(TERRA, k * _step(u - 113)); k = _step(np.minimum(D[:, 2], D[:, 1]) - D[:, 6] - 1.0); mix(OCHRE, k); mix(TERRA, k * _step(w - 207.5)); mix(INK, k * band(w, 205.9, 207.5))
    # tail: long stripes with waves
    k = _step(D[:, 1] - D[:, 4] - 3.0); q = v + 2.0 * np.sin(u / 5.0) * (1 + 0.004 * u); j = np.floor(q / 7.0 + 0.5); mix(COBALT, k); mix(OCHRE, k * (np.mod(j, 3) == 1)); mix(TERRA, k * (np.mod(j, 3) == 2)); mix(INK, k * _step(0.55 - np.abs(np.mod(q / 7.0, 1) - 0.5) * -7.0 - 3.5)); mix(CREAM, k * _step(1.7 - np.hypot(np.mod(u, 12.0) - 6.0, q - 7.0 * j))); edge = -60 - u; mix(CREAM, k * band(edge, 82, 86)); mix(INK, k * _step(edge - 86)); mix(CREAM, k * band(edge, -2, 1.5))
    # wings: rows of feathers
    k = _step(np.minimum(D[:, 1], D[:, 4]) - D[:, 5] - 0.5); p = -(u + 14) * 0.993 - (w - 108) * 0.12; q = -(u + 14) * -0.12 + (w - 108) * 0.993; rw = np.floor(p / 9.0); X = p - 9.0 * rw; Y = np.mod(q + 6.5 * (rw % 2), 13.0) - 6.5; X2 = X + 9.0; Y2 = np.mod(q + 6.5 * ((rw - 1) % 2), 13.0) - 6.5; over = np.hypot(X2 - 5.0, Y2) < 7.6; fx, fy, fr = np.where(over, X2, X), np.where(over, Y2, Y), np.where(over, rw - 1, rw); r = np.hypot(fx - 5.0, fy); cols = np.stack([COBALT, TEAL, OCHRE, TERRA]); base = cols[np.mod(fr, 4).astype(int)]; C[:] += (base - C) * k[:, None]; mix(INK, k * band(r, 6.5, 7.7, 0.5)); mix(CREAM, k * band(r, 5.1, 6.1, 0.5)); mix(CREAM, k * _step(0.55 - np.abs(fy)) * _step(4.2 - r)); rim = _step(D[:, 5] * 0 + 2.2 - np.abs(np.minimum(D[:, 1], D[:, 4]) - D[:, 5] - 1.6), 0.8); mix(CREAM, rim * (k > 0))
    # foot: a band with triangles
    k = _step(D[:, 1] - D[:, 7] - 2.0); t = np.arctan2(v, u); mix(COBALT, k); tri = np.abs(np.mod(t * 14 / (2 * np.pi), 1) - 0.5) * 2; mix(OCHRE, k * band(w, 15.5, 28) * _step((tri * 12 - (w - 16)) / 1.0)); mix(TERRA, k * band(w, 8.5, 15.5)); mix(CREAM, k * band(w, 14.6, 16.0)); mix(CREAM, k * _step(1.7 - np.hypot((np.mod(t * 20 / (2 * np.pi), 1) - 0.5) * 12, w - 11.5))); mix(INK, k * band(w, 7.3, 8.5)); mix(CREAM, k * band(w, 28.5, 30.0))
    return np.clip(C * (1 + 0.05 * _clouds(Q, 21, 20, 0.14))[:, None], 0.02, 0.98)


class Bird:
    """Same interface as the Jar: scene, V, F, T, photo."""
    def __init__(s, h=1.0):
        import open3d as o3d
        f = os.path.join(os.environ.get("WORK3D", "/tmp"), f"bird_{h:g}.npz")
        if not os.path.exists(f): Q, F = mesh(h); np.savez(f, Q=Q, F=F, light=np.zeros(0))
        z = np.load(f); s.Q, s.F = z["Q"], z["F"][:, ::-1].copy()          # the way from the bird to the world is a reflection: turned, the triangles face outwards
        s.V = to_world(s.Q).astype(np.float32); s.scene = o3d.t.geometry.RaycastingScene(nthreads=4); s.scene.add_triangles(o3d.core.Tensor(s.V), o3d.core.Tensor(s.F)); s.T = lambda x: o3d.core.Tensor(x.astype(np.float32)); s.light = z["light"]
        if not len(s.light): s.light = s._bake(); np.savez(f, Q=s.Q, F=s.F, light=s.light)

    def normal(s, Q):
        """Outward normals in the world at places given in bird coordinates."""
        g = gradient(Q); g /= np.linalg.norm(g, axis=-1, keepdims=True); o = np.array([SHIFT, 0, 0]); return to_world(g - o)

    def _bake(s, n=192, seed=0):
        """The light that arrives at every vertex, as for the jar."""
        N = s.normal(s.Q); X = s.V.astype(float); r = np.random.default_rng(seed); E = np.empty(len(X), np.float32)
        for a in range(0, len(X), 20000):
            x, m = X[a:a + 20000], N[a:a + 20000]; u, v = (np.arange(n) + 0.5) / n, np.mod(np.arange(n) * 0.6180339887 + r.random((len(x), 1)), 1); up = np.where(np.abs(m[:, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]); t = np.cross(up, m); t /= np.linalg.norm(t, axis=-1, keepdims=True); b = np.cross(m, t); q, p = np.sqrt(u) * np.cos(2 * np.pi * v), np.sqrt(u) * np.sin(2 * np.pi * v); d = q[..., None] * t[:, None] + p[..., None] * b[:, None] + np.sqrt(1 - u)[:, None] * m[:, None]
            free = np.isinf(s.scene.cast_rays(s.T(np.concatenate([np.broadcast_to((x + 0.3 * m)[:, None], d.shape), d], -1)))["t_hit"].numpy()); E[a:a + 20000] = (sky(d) * np.where(free, 1, 0.25)).mean(-1) / 1.28
        return E

    def cast(s, O, d):
        h = s.scene.cast_rays(s.T(np.concatenate([np.broadcast_to(O, d.shape), d], -1))); return h["t_hit"].numpy(), h["primitive_ids"].numpy(), h["primitive_uvs"].numpy()

    def colour(s, f, uv):
        """Colour of places given by triangle and place in the triangle."""
        w = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1); F = s.F[f]; return np.clip(paint((s.Q[F] * w[..., None]).sum(1)) * (s.light[F] * w).sum(1)[:, None], 0, 1)

    def photo(s, cam, over=4, bg=1.0):
        o = (np.arange(over) + 0.5) / over; u, v = np.meshgrid((np.arange(cam.w)[:, None] + o).ravel(), (np.arange(cam.h)[:, None] + o).ravel()); d = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], -1) @ cam.R; t, p, q = s.cast(cam.eye, d); ok = np.isfinite(t); C = np.full(d.shape, bg, np.float32); C[ok] = s.colour(p[ok], q[ok]); f = lambda x: x.reshape(cam.h, over, cam.w, over, -1).mean((1, 3)); z = s.cast(cam.eye, cam.rays().astype(float))[0]; return f(C).astype(np.float32), f(ok.astype(np.float32))[..., 0].astype(np.float32), np.where(np.isfinite(z), z, np.nan)

    def places(s, gap, seed=0):
        """Places on the surface with about equal distances, one per gap x gap on average: positions, normals, colours."""
        from scipy.spatial import cKDTree
        r = np.random.default_rng(seed); A = s.V[s.F].astype(float); ar = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1) / 2; n = int(25 * ar.sum() / gap ** 2); f = r.choice(len(ar), n, p=ar / ar.sum()); q = r.random((n, 2)); m = q.sum(1) > 1; q[m] = 1 - q[m]; w = np.stack([1 - q[:, 0] - q[:, 1], q[:, 0], q[:, 1]], 1); X = (A[f] * w[..., None]).sum(1); t = cKDTree(X); gone = np.zeros(n, bool); keep = []
        for i in range(n):
            if not gone[i]: keep.append(i); gone[t.query_ball_point(X[i], 0.83 * gap)] = True
        keep = np.array(keep); f, q = f[keep], q[keep]; w = np.stack([1 - q[:, 0] - q[:, 1], q[:, 0], q[:, 1]], 1); Q = (s.Q[s.F[f]] * w[..., None]).sum(1); return X[keep], s.normal(Q), s.colour(f, q)


if __name__ == "__main__":
    import sys, time, cv2
    from splat3d import Camera
    from world3d import cameras
    t = time.time(); b = Bird(); print("vertices", len(b.V), "triangles", len(b.F), "largest |f| at a vertex", float(np.abs(field(b.Q)).max()), "area", float(np.linalg.norm(np.cross(b.V[b.F[:, 1]] - b.V[b.F[:, 0]], b.V[b.F[:, 2]] - b.V[b.F[:, 0]]), axis=1).sum() / 2), "box", b.V.min(0).round(1), b.V.max(0).round(1), round(time.time() - t), "s")
    K, train = cameras(os.environ["DTU_CAMERAS"], (400, 300)); out = []
    for i in [int(x) for x in sys.argv[2:]] or (0, 8, 24, 40): I, M, z = b.photo(K[i], over=3); out.append(I); print("view", i, "share", float(M.mean()), round(time.time() - t), "s")
    cv2.imwrite(sys.argv[1], (np.concatenate(out, 1)[..., ::-1] * 255).astype(np.uint8))
