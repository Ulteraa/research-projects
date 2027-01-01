"""A small trainer for 3D Gaussian splats.
The image formation is that of 3D Gaussian Splatting: every splat is projected to an ellipse, the ellipses are sorted by depth and blended from front to back, and the colour of a splat depends on the direction through spherical harmonics.
Compiled loops blend the pixels and return exact gradients (check: python splat3d.py); everything that concerns single splats is written in PyTorch. Units and axes: a camera looks along its third row, x to the right, y downwards."""
import math, os, time
os.environ.setdefault("NUMBA_NUM_THREADS", os.environ.get("SPLAT_THREADS", "4"))
import numba as nb
import numpy as np
import torch
CUT = 1 / 255; TILE = 16; LOW = 0.3; FAR = 6.0                                 # as in the original code: smallest opacity that counts, size of a tile, blur of the projected ellipse in squared pixels


@nb.njit(cache=True)
def _bins(uv, ext, order, w, h):
    """For every tile the splats that touch it, from front to back."""
    nx, ny = (w + TILE - 1) // TILE, (h + TILE - 1) // TILE; cnt = np.zeros(nx * ny + 1, np.int64); B = np.empty((len(order), 4), np.int32)
    for j in range(len(order)):
        i = order[j]; x0 = max(int(math.floor((uv[i, 0] - ext[i, 0]) / TILE)), 0); x1 = min(int(math.floor((uv[i, 0] + ext[i, 0]) / TILE)), nx - 1); y0 = max(int(math.floor((uv[i, 1] - ext[i, 1]) / TILE)), 0); y1 = min(int(math.floor((uv[i, 1] + ext[i, 1]) / TILE)), ny - 1); B[j] = (x0, x1, y0, y1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1): cnt[y * nx + x + 1] += 1
    off = np.cumsum(cnt); pos = off[:-1].copy(); L = np.empty(off[-1], np.int32)
    for j in range(len(order)):
        for y in range(B[j, 2], B[j, 3] + 1):
            for x in range(B[j, 0], B[j, 1] + 1): t = y * nx + x; L[pos[t]] = order[j]; pos[t] += 1
    return off, L, nx, ny


FAST = dict(fastmath={"contract", "reassoc", "nsz", "arcp"}, error_model="numpy", cache=True)


@nb.njit(inline="always")
def _bell(h):
    """exp(-h) for h from 0 to 6, right to 0.00005: a short series for a sixteenth of h, squared four times. Unlike exp it runs on many pixels at once."""
    y = h * np.float32(0.0625); g = np.float32(1) - y * (np.float32(1) - y * (np.float32(0.5) - y * (np.float32(1 / 6) - y * (np.float32(1 / 24) - y * np.float32(1 / 120))))); g = g * g; g = g * g; g = g * g; return g * g


@nb.njit(parallel=True, **FAST)
def _forward(uv, S, o, c, z, ext, off, L, nx, ny, w, h, bg, tau, cut, six):
    """Colour, light that passes, mean depth, and the depth where the collected opacity reaches tau. The splats of a tile are laid down from front to back."""
    nc = c.shape[1]; C = np.zeros((h, w, nc), np.float32); T = np.ones((h, w), np.float32); D = np.zeros((h, w), np.float32); M = np.zeros((h, w), np.float32); one, half, top = np.float32(1), np.float32(0.5), np.float32(0.99)
    for t in nb.prange(nx * ny):
        x0, y0 = (t % nx) * TILE, (t // nx) * TILE; x1, y1 = min(x0 + TILE, w), min(y0 + TILE, h); K = np.zeros((nc + 3, TILE, TILE), np.float32); K[nc] = 1; q = 0
        for k in range(off[t], off[t + 1]):
            i = L[k]; u, v = uv[i, 0], uv[i, 1]; a0, b0, d0, oi, zi = S[i, 0], S[i, 1], S[i, 2], o[i], z[i]; xa, xb = max(x0, int(u - ext[i, 0])), min(x1, int(u + ext[i, 0]) + 1); ya, yb = max(y0, int(v - ext[i, 1])), min(y1, int(v + ext[i, 1]) + 1)
            for y in range(ya, yb):
                dy = np.float32(y) + half - v; P = K[nc, y - y0]; Q = K[nc + 1, y - y0]; N = K[nc + 2, y - y0]; m0 = d0 * dy * dy; m1 = np.float32(2) * b0 * dy
                if nc == 3:
                    R0, R1, R2 = K[0, y - y0], K[1, y - y0], K[2, y - y0]; c0, c1, c2 = c[i, 0], c[i, 1], c[i, 2]
                    for x in range(xa - x0, xb - x0): dx = np.float32(x + x0) + half - u; a = oi * _bell(min(half * (a0 * dx * dx + m1 * dx + m0), six)); a = min(a, top); a = a if a >= cut else np.float32(0); f = P[x] * a; R0[x] += f * c0; R1[x] += f * c1; R2[x] += f * c2; Q[x] += f * zi; P[x] -= f; N[x] = zi if (N[x] == 0) & (one - P[x] >= tau) else N[x]
                else:
                    for x in range(xa - x0, xb - x0):
                        dx = np.float32(x + x0) + half - u; a = oi * _bell(min(half * (a0 * dx * dx + m1 * dx + m0), six)); a = min(a, top); a = a if a >= cut else np.float32(0); f = P[x] * a
                        for n in range(nc): K[n, y - y0, x] += f * c[i, n]
                        Q[x] += f * zi; P[x] -= f; N[x] = zi if (N[x] == 0) & (one - P[x] >= tau) else N[x]
            q += 1
            if q % 8 == 0:
                r = np.float32(0)
                for y in range(y1 - y0):
                    for x in range(x1 - x0): r = max(r, K[nc, y, x])
                if r < 1e-4: break
        for y in range(y1 - y0):
            for x in range(x1 - x0):
                P1 = K[nc, y, x]; T[y0 + y, x0 + x] = P1; D[y0 + y, x0 + x] = K[nc + 1, y, x] / max(one - P1, np.float32(1e-6)); M[y0 + y, x0 + x] = K[nc + 2, y, x]
                for n in range(nc): C[y0 + y, x0 + x, n] = K[n, y, x] + P1 * bg[n]
    return C, T, D, M


@nb.njit(parallel=True, **FAST)
def _backward(uv, S, o, c, ext, off, L, nx, ny, w, h, bg, cut, six, G, l1):
    """Gradients of sum(G * C): place, shape, opacity and colour of every splat. With l1 > 0, G is an image and the gradients are those of l1 * sum |C - G|; the sum itself is the second result."""
    nc = c.shape[1]; sums = np.zeros(nx * ny, np.float32); E = np.zeros((len(L), 6 + nc), np.float32); one, half, top, no = np.float32(1), np.float32(0.5), np.float32(0.99), np.float32(0)
    for t in nb.prange(nx * ny):
        if off[t + 1] == off[t]: continue
        x0, y0 = (t % nx) * TILE, (t // nx) * TILE; x1, y1 = min(x0 + TILE, w), min(y0 + TILE, h); m = off[t + 1] - off[t]; box = np.empty((m, 4), np.int64); at = np.empty(m + 1, np.int64); at[0] = 0
        for k in range(m): i = L[off[t] + k]; u, v = uv[i, 0], uv[i, 1]; box[k] = (max(x0, int(u - ext[i, 0])), min(x1, int(u + ext[i, 0]) + 1), max(y0, int(v - ext[i, 1])), min(y1, int(v + ext[i, 1]) + 1)); at[k + 1] = at[k] + max(box[k, 1] - box[k, 0], 0) * max(box[k, 3] - box[k, 2], 0)
        A, F = np.empty(at[m], np.float32), np.empty(at[m], np.float32); K = np.ones((TILE, TILE), np.float32); last = m
        for k in range(m):
            i = L[off[t] + k]; u, v = uv[i, 0], uv[i, 1]; a0, b0, d0, oi = S[i, 0], S[i, 1], S[i, 2], o[i]; xa, xb, ya, yb = box[k]; e = at[k] - xa
            for y in range(ya, yb):
                dy = np.float32(y) + half - v; P = K[y - y0]; m0 = d0 * dy * dy; m1 = np.float32(2) * b0 * dy
                for x in range(xa, xb): dx = np.float32(x) + half - u; a = oi * _bell(min(half * (a0 * dx * dx + m1 * dx + m0), six)); a = min(a, top); a = a if a >= cut else no; A[e + x] = a; F[e + x] = P[x - x0]; P[x - x0] *= one - a
                e += xb - xa
            if k % 8 == 7:
                r = no
                for y in range(y1 - y0):
                    for x in range(x1 - x0): r = max(r, K[y, x])
                if r < 1e-4: last = k + 1; break
        B = np.empty((nc, TILE, TILE), np.float32); R = np.empty((TILE, TILE, nc), np.float32)
        for n in range(nc): B[n] = bg[n]
        if l1 > 0:                                                             # colour of the tile, then the sign of the error
            Q = np.zeros((nc, TILE, TILE), np.float32)
            for k in range(last):
                i = L[off[t] + k]; xa, xb, ya, yb = box[k]; e = at[k] - xa
                for y in range(ya, yb):
                    for n in range(nc):
                        cn = c[i, n]; q = Q[n, y - y0]
                        for x in range(xa, xb): q[x - x0] += F[e + x] * A[e + x] * cn
                    e += xb - xa
            r = no
            for n in range(nc):
                for y in range(y1 - y0):
                    for x in range(x1 - x0): v = Q[n, y, x] + K[y, x] * bg[n] - G[y0 + y, x0 + x, n]; r += abs(v); R[y, x, n] = l1 if v > 0 else -l1
            sums[t] = r
        else: R[:y1 - y0, :x1 - x0] = G[y0:y1, x0:x1]
        d = np.zeros((TILE, TILE), np.float32)
        for k in range(last - 1, -1, -1):
            i = L[off[t] + k]; u, v = uv[i, 0], uv[i, 1]; a0, b0, d0, oi = S[i, 0], S[i, 1], S[i, 2], o[i]; xa, xb, ya, yb = box[k]; e = at[k] - xa; e0 = e1 = e2 = e3 = e4 = e5 = no
            for y in range(ya, yb):
                dy = np.float32(y) + half - v; q = d[y - y0]
                for x in range(xa, xb): q[x - x0] = no
                for n in range(nc):
                    cn = c[i, n]; b = B[n, y - y0]; g = R[y - y0]; r = no
                    for x in range(xa, xb): a = A[e + x]; gx = g[x - x0, n]; q[x - x0] += gx * (cn - b[x - x0]); r += gx * F[e + x] * a; b[x - x0] = a * cn + (one - a) * b[x - x0]
                    E[off[t] + k, 6 + n] += r
                for x in range(xa, xb): dx = np.float32(x) + half - u; a = A[e + x]; s1 = q[x - x0] * F[e + x]; s1 = s1 if a < top else no; vv = s1 * a; e0 += vv * (a0 * dx + b0 * dy); e1 += vv * (b0 * dx + d0 * dy); e2 -= half * vv * dx * dx; e3 -= vv * dx * dy; e4 -= half * vv * dy * dy; e5 += vv
                e += xb - xa
            w0 = off[t] + k; E[w0, 0] = e0; E[w0, 1] = e1; E[w0, 2] = e2; E[w0, 3] = e3; E[w0, 4] = e4; E[w0, 5] = e5 / oi
    return E, sums.sum()


@nb.njit(cache=True)
def _gather(E, L, n):
    R = np.zeros((n, E.shape[1]), np.float32)
    for k in range(len(L)):
        for m in range(E.shape[1]): R[L[k], m] += E[k, m]
    return R


@nb.njit(inline="always")
def _turn(w, x, y, z, T):
    """Rotation matrix of a quaternion of any length; returns the length."""
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n; T[0, 0] = 1 - 2 * (y * y + z * z); T[0, 1] = 2 * (x * y - w * z); T[0, 2] = 2 * (x * z + w * y); T[1, 0] = 2 * (x * y + w * z); T[1, 1] = 1 - 2 * (x * x + z * z); T[1, 2] = 2 * (y * z - w * x); T[2, 0] = 2 * (x * z - w * y); T[2, 1] = 2 * (y * z + w * x); T[2, 2] = 1 - 2 * (x * x + y * y); return n


@nb.njit(inline="always")
def _sh(x, y, z, Y, D):
    """Harmonics of degree 1 to 3 and their derivatives after the direction."""
    k, a, b, c, e, f, g, h, i = 0.4886025119029199, 1.0925484305920792, 0.31539156525252005, 0.5462742152960396, 0.5900435899266435, 2.890611442640554, 0.4570457994644658, 0.3731763325901154, 1.445305721320277; D[:] = 0
    Y[0] = -k * y; D[0, 1] = -k; Y[1] = k * z; D[1, 2] = k; Y[2] = -k * x; D[2, 0] = -k; Y[3] = a * x * y; D[3, 0] = a * y; D[3, 1] = a * x; Y[4] = -a * y * z; D[4, 1] = -a * z; D[4, 2] = -a * y; Y[5] = b * (3 * z * z - 1); D[5, 2] = 6 * b * z; Y[6] = -a * x * z; D[6, 0] = -a * z; D[6, 2] = -a * x; Y[7] = c * (x * x - y * y); D[7, 0] = 2 * c * x; D[7, 1] = -2 * c * y
    Y[8] = -e * y * (3 * x * x - y * y); D[8, 0] = -6 * e * x * y; D[8, 1] = -3 * e * (x * x - y * y); Y[9] = f * x * y * z; D[9, 0] = f * y * z; D[9, 1] = f * x * z; D[9, 2] = f * x * y; Y[10] = -g * y * (5 * z * z - 1); D[10, 1] = -g * (5 * z * z - 1); D[10, 2] = -10 * g * y * z; Y[11] = h * z * (5 * z * z - 3); D[11, 2] = h * (15 * z * z - 3)
    Y[12] = -g * x * (5 * z * z - 1); D[12, 0] = -g * (5 * z * z - 1); D[12, 2] = -10 * g * x * z; Y[13] = i * z * (x * x - y * y); D[13, 0] = 2 * i * x * z; D[13, 1] = -2 * i * y * z; D[13, 2] = i * (x * x - y * y); Y[14] = -e * x * (x * x - 3 * y * y); D[14, 0] = -3 * e * (x * x - y * y); D[14, 1] = 6 * e * x * y


@nb.njit(**FAST)
def _place(x, size, quat, c0, c1, m, R, eye, f, cx, cy, low):
    """Place, inverse shape and depth of all splats in the image, and their colours with m harmonics."""
    n = len(x); U, S, Z, C = np.empty((n, 2), np.float32), np.empty((n, 3), np.float32), np.empty(n, np.float32), np.empty((n, 3), np.float32); Y, D = np.empty(15), np.empty((15, 3)); T = np.empty((3, 3)); B = np.empty((2, 3)); d = np.empty(3)
    for i in range(n):
        for k in range(3): d[k] = x[i, k] - eye[k]
        X, V, W = (R[0, 0] * d[0] + R[0, 1] * d[1] + R[0, 2] * d[2]), (R[1, 0] * d[0] + R[1, 1] * d[1] + R[1, 2] * d[2]), (R[2, 0] * d[0] + R[2, 1] * d[1] + R[2, 2] * d[2]); Z[i] = W; z = max(W, 1e-3); X /= z; V /= z; U[i, 0] = f * X + cx; U[i, 1] = f * V + cy; _turn(quat[i, 0], quat[i, 1], quat[i, 2], quat[i, 3], T); a = c = low; b = 0.0
        for j in range(3): B[0, j] = (R[0, j] - X * R[2, j]) * f / z; B[1, j] = (R[1, j] - V * R[2, j]) * f / z
        for k in range(3): s = math.exp(size[i, k]); m0 = (B[0, 0] * T[0, k] + B[0, 1] * T[1, k] + B[0, 2] * T[2, k]) * s; m1 = (B[1, 0] * T[0, k] + B[1, 1] * T[1, k] + B[1, 2] * T[2, k]) * s; a += m0 * m0; b += m0 * m1; c += m1 * m1
        e = a * c - b * b; S[i, 0] = c / e; S[i, 1] = -b / e; S[i, 2] = a / e
        if m: l = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2); _sh(d[0] / l, d[1] / l, d[2] / l, Y, D)
        for h in range(3):
            v = 0.5 + 0.28209479177387814 * c0[i, h]
            for k in range(m): v += Y[k] * c1[i, k, h]
            C[i, h] = max(v, 0.0)
    return U, S, Z, C


@nb.njit(**FAST)
def _place_back(E, x, size, quat, C, c1, m, R, eye, f, low, gx, gs, gq, g0, g1):
    """From the gradients after place (2), inverse shape (3), opacity and colour (3) in the image to those after place, size, rotation and colour coefficients."""
    Y, D = np.empty(15), np.empty((15, 3)); M, B, GM, J = np.empty((2, 3)), np.empty((2, 3)), np.empty((2, 3)), np.empty((2, 3)); GT, T = np.empty((3, 3)), np.empty((3, 3)); d, s, t, gd = np.empty(3), np.empty(3), np.empty(4), np.empty(3)
    for i in range(len(x)):
        for k in range(3): d[k] = x[i, k] - eye[k]
        X, V, z = (R[0, 0] * d[0] + R[0, 1] * d[1] + R[0, 2] * d[2]), (R[1, 0] * d[0] + R[1, 1] * d[1] + R[1, 2] * d[2]), (R[2, 0] * d[0] + R[2, 1] * d[1] + R[2, 2] * d[2])
        if z <= 1e-3 or (E[i, 0] == 0 and E[i, 5] == 0 and E[i, 6] == 0 and E[i, 7] == 0 and E[i, 8] == 0): gx[i] = 0; gs[i] = 0; gq[i] = 0; g0[i] = 0; g1[i] = 0; continue
        nq = _turn(quat[i, 0], quat[i, 1], quat[i, 2], quat[i, 3], T); w, x1, y1, z1 = quat[i, 0] / nq, quat[i, 1] / nq, quat[i, 2] / nq, quat[i, 3] / nq; a = c = low; b = 0.0; fz = f / z
        for j in range(3): s[j] = math.exp(size[i, j]); B[0, j] = (R[0, j] - X / z * R[2, j]) * fz; B[1, j] = (R[1, j] - V / z * R[2, j]) * fz
        for k in range(3): M[0, k] = (B[0, 0] * T[0, k] + B[0, 1] * T[1, k] + B[0, 2] * T[2, k]) * s[k]; M[1, k] = (B[1, 0] * T[0, k] + B[1, 1] * T[1, k] + B[1, 2] * T[2, k]) * s[k]; a += M[0, k] ** 2; b += M[0, k] * M[1, k]; c += M[1, k] ** 2
        e = a * c - b * b; u0, u1, u2 = E[i, 2] / e ** 2, E[i, 3] / e ** 2, E[i, 4] / e ** 2; ga = -u0 * c * c + u1 * b * c - u2 * b * b; gb = 2 * u0 * b * c - u1 * (a * c + b * b) + 2 * u2 * a * b; gc = -u0 * b * b + u1 * a * b - u2 * a * a
        for k in range(3): GM[0, k] = 2 * ga * M[0, k] + gb * M[1, k]; GM[1, k] = 2 * gc * M[1, k] + gb * M[0, k]; gs[i, k] = GM[0, k] * M[0, k] + GM[1, k] * M[1, k]
        for j in range(3):
            for k in range(3): GT[j, k] = (GM[0, k] * B[0, j] + GM[1, k] * B[1, j]) * s[k]
        for r in range(2):
            v0 = GM[r, 0] * T[0, 0] * s[0] + GM[r, 1] * T[0, 1] * s[1] + GM[r, 2] * T[0, 2] * s[2]; v1 = GM[r, 0] * T[1, 0] * s[0] + GM[r, 1] * T[1, 1] * s[1] + GM[r, 2] * T[1, 2] * s[2]; v2 = GM[r, 0] * T[2, 0] * s[0] + GM[r, 1] * T[2, 1] * s[1] + GM[r, 2] * T[2, 2] * s[2]
            for h in range(3): J[r, h] = v0 * R[h, 0] + v1 * R[h, 1] + v2 * R[h, 2]
        fq = fz / z; px = E[i, 0] * fz - J[0, 2] * fq; py = E[i, 1] * fz - J[1, 2] * fq; pz = -(E[i, 0] * X + E[i, 1] * V) * fq - (J[0, 0] + J[1, 1]) * fq + 2 * fq / z * (J[0, 2] * X + J[1, 2] * V)
        for j in range(3): gx[i, j] = R[0, j] * px + R[1, j] * py + R[2, j] * pz
        t[0] = 2 * (-z1 * GT[0, 1] + y1 * GT[0, 2] + z1 * GT[1, 0] - x1 * GT[1, 2] - y1 * GT[2, 0] + x1 * GT[2, 1]); t[1] = 2 * (y1 * GT[0, 1] + z1 * GT[0, 2] + y1 * GT[1, 0] - 2 * x1 * GT[1, 1] - w * GT[1, 2] + z1 * GT[2, 0] + w * GT[2, 1] - 2 * x1 * GT[2, 2])
        t[2] = 2 * (-2 * y1 * GT[0, 0] + x1 * GT[0, 1] + w * GT[0, 2] + x1 * GT[1, 0] + z1 * GT[1, 2] - w * GT[2, 0] + z1 * GT[2, 1] - 2 * y1 * GT[2, 2]); t[3] = 2 * (-2 * z1 * GT[0, 0] - w * GT[0, 1] + x1 * GT[0, 2] + w * GT[1, 0] - 2 * z1 * GT[1, 1] + y1 * GT[1, 2] + x1 * GT[2, 0] + y1 * GT[2, 1])
        v = t[0] * w + t[1] * x1 + t[2] * y1 + t[3] * z1; gq[i, 0] = (t[0] - w * v) / nq; gq[i, 1] = (t[1] - x1 * v) / nq; gq[i, 2] = (t[2] - y1 * v) / nq; gq[i, 3] = (t[3] - z1 * v) / nq; e0, e1, e2 = (E[i, 6] if C[i, 0] > 0 else 0.0, E[i, 7] if C[i, 1] > 0 else 0.0, E[i, 8] if C[i, 2] > 0 else 0.0); q = 0.28209479177387814; g0[i, 0] = q * e0; g0[i, 1] = q * e1; g0[i, 2] = q * e2
        if m:
            l = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2); d /= l; _sh(d[0], d[1], d[2], Y, D); gd[:] = 0
            for k in range(m): g1[i, k, 0] = e0 * Y[k]; g1[i, k, 1] = e1 * Y[k]; g1[i, k, 2] = e2 * Y[k]; v = e0 * c1[i, k, 0] + e1 * c1[i, k, 1] + e2 * c1[i, k, 2]; gd[0] += v * D[k, 0]; gd[1] += v * D[k, 1]; gd[2] += v * D[k, 2]
            v = gd[0] * d[0] + gd[1] * d[1] + gd[2] * d[2]; gx[i, 0] += (gd[0] - d[0] * v) / l; gx[i, 1] += (gd[1] - d[1] * v) / l; gx[i, 2] += (gd[2] - d[2] * v) / l


@nb.njit(**FAST)
def _adam(p, g, m, v, a, k1, k2, eps):
    b1, b2, c1, c2 = np.float32(0.9), np.float32(0.999), np.float32(0.1), np.float32(0.001)
    for i in range(len(p)): m[i] = b1 * m[i] + c1 * g[i]; v[i] = b2 * v[i] + c2 * g[i] * g[i]; p[i] -= a * (m[i] * k1) / (np.sqrt(v[i] * k2) + eps)


class Adam:
    """Adam with one learning rate per group (see Splats.groups), on the arrays themselves."""
    def __init__(s, groups, eps=1e-15): s.param_groups = groups; s.eps = np.float32(eps); s.t = 0; s.state = [(np.zeros(g["params"][0].numel(), np.float32), np.zeros(g["params"][0].numel(), np.float32)) for g in groups]
    def step(s):
        s.t += 1; f = np.float32
        for g, (m, v) in zip(s.param_groups, s.state): p = g["params"][0]; _adam(p.detach().numpy().reshape(-1), p.grad.numpy().reshape(-1), m, v, f(g["lr"]), f(1 / (1 - 0.9 ** s.t)), f(1 / (1 - 0.999 ** s.t)), s.eps)


def _sort(U, Q, O, Z, w, h):
    det = Q[:, 0] * Q[:, 2] - Q[:, 1] ** 2; r = np.sqrt(np.maximum(2 * np.log(np.maximum(O, 1e-9) / CUT), 0)); ext = (np.stack([np.sqrt(Q[:, 2] / det), np.sqrt(Q[:, 0] / det)], 1) * r[:, None]).astype(np.float32)
    ok = (Z > 1e-3) & (r > 0) & (U[:, 0] + ext[:, 0] > 0) & (U[:, 0] - ext[:, 0] < w) & (U[:, 1] + ext[:, 1] > 0) & (U[:, 1] - ext[:, 1] < h); idx = np.nonzero(ok)[0]; order = idx[np.argsort(Z[idx], kind="stable")].astype(np.int32); return (ext,) + _bins(U, ext, order, w, h) + (order,)


class Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, uv, S, o, c, z, size, bg, tau, keep):
        U, Q, O, K, Z = (v.detach().numpy().astype(np.float32) for v in (uv, S, o, c, z)); w, h = size; ext, off, L, nx, ny, order = _sort(U, Q, O, Z, w, h); bg = np.asarray(bg, np.float32)
        C, T, D, M = _forward(U, Q, O, K, Z, ext, off, L, nx, ny, w, h, bg, np.float32(tau), np.float32(CUT), np.float32(FAR)); ctx.x = (U, Q, O, K, ext, off, L, nx, ny, w, h, bg, np.float32(CUT), np.float32(FAR)); keep.update(passes=T, mean=D, depth=M, seen=order); return torch.from_numpy(C)

    @staticmethod
    def backward(ctx, G): U = ctx.x[0]; E = _gather(_backward(*ctx.x, G.numpy().astype(np.float32), np.float32(0))[0], ctx.x[6], len(U)); E = torch.from_numpy(E); return E[:, :2], E[:, 2:5], E[:, 5], E[:, 6:], None, None, None, None, None


def harmonics(d, q):
    """Real spherical harmonics up to degree q in the order and with the signs of 3D Gaussian Splatting; one row for each direction."""
    x, y, z = d.unbind(-1); H = [torch.full_like(x, 0.28209479177387814)]
    if q > 0: k = 0.4886025119029199; H += [-k * y, k * z, -k * x]
    if q > 1: H += [1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (3 * z * z - 1), -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y)]
    if q > 2: H += [-0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z, -0.4570457994644658 * y * (5 * z * z - 1), 0.3731763325901154 * z * (5 * z * z - 3), -0.4570457994644658 * x * (5 * z * z - 1), 1.445305721320277 * z * (x * x - y * y), -0.5900435899266435 * x * (x * x - 3 * y * y)]
    return torch.stack(H, -1)


def rotation(q):
    w, x, y, z = (q / q.norm(dim=1, keepdim=True)).unbind(1); return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


class Camera:
    """eye and target in the world; fov: horizontal angle in degrees."""
    def __init__(s, eye, target, size, fov, up=(0, 0, 1)):
        s.w, s.h = size; s.eye = np.asarray(eye, float); f = np.asarray(target, float) - s.eye; f /= np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r); s.R = np.stack([r, np.cross(f, r), f]); s.f = 0.5 * s.w / math.tan(math.radians(fov) / 2); s.cx, s.cy = s.w / 2, s.h / 2; s.sync()

    def sync(s): s.Rt, s.et = torch.tensor(s.R, dtype=torch.float32), torch.tensor(s.eye, dtype=torch.float32)

    def rays(s): u, v = np.meshgrid(np.arange(s.w) + 0.5, np.arange(s.h) + 0.5); d = np.stack([(u - s.cx) / s.f, (v - s.cy) / s.f, np.ones_like(u)], -1) @ s.R; return d.astype(np.float32)      # the third coordinate in the camera is 1: a length along the ray is a depth


class Splats(torch.nn.Module):
    def __init__(s, x, size, quat, opacity=0.1, rgb=None, degree=3):
        super().__init__(); P = lambda v: torch.nn.Parameter(torch.as_tensor(np.asarray(v), dtype=torch.float32).clone()); n = len(x); s.degree = degree; s.on = degree; s.x, s.size, s.quat = P(x), P(np.log(size)), P(quat); s.o = P(np.full(n, math.log(opacity / (1 - opacity))) if np.isscalar(opacity) else np.log(opacity / (1 - opacity))); s.c0 = P(((np.full((n, 3), 0.5) if rgb is None else np.asarray(rgb)) - 0.5) / 0.28209479177387814); s.c1 = P(np.zeros((n, (degree + 1) ** 2 - 1, 3)))

    def colour(s, cam, base=False):
        c = 0.5 + 0.28209479177387814 * s.c0
        if s.on and not base: d = s.x - cam.et; d = d / d.norm(dim=1, keepdim=True); k = (s.on + 1) ** 2; c = c + (harmonics(d.detach() if getattr(s, "still", False) else d, s.on)[:, 1:k, None] * s.c1[:, :k - 1]).sum(1)
        return c.clamp_min(0)

    def project(s, cam):
        p = (s.x - cam.et) @ cam.Rt.T; z = p[:, 2].clamp_min(1e-3); uv = torch.stack([cam.f * p[:, 0] / z + cam.cx, cam.f * p[:, 1] / z + cam.cy], 1); O = torch.zeros_like(z); J = torch.stack([cam.f / z, O, -cam.f * p[:, 0] / z ** 2, O, cam.f / z, -cam.f * p[:, 1] / z ** 2], 1).view(-1, 2, 3)
        A = J @ cam.Rt @ (rotation(s.quat) * s.size.exp()[:, None]); a, b, c = (A[:, 0] ** 2).sum(1) + LOW, (A[:, 0] * A[:, 1]).sum(1), (A[:, 1] ** 2).sum(1) + LOW; k = a * c - b * b; return uv, torch.stack([c / k, -b / k, a / k], 1), p[:, 2]

    def forward(s, cam, bg=(1, 1, 1), tau=0.5, colour=None, base=False):
        """Image and a dictionary: passes (light that passes), mean (mean depth), depth (depth at which the collected opacity reaches tau; 0: never), seen."""
        uv, S, z = s.project(cam); keep = {}; c = s.colour(cam, base) if colour is None else colour; bg = tuple(bg) if len(bg) == c.shape[1] else (0,) * c.shape[1]; return Blend.apply(uv, S, torch.sigmoid(s.o), c, z, (cam.w, cam.h), bg, tau, keep), keep

    def step_l1(s, cam, I, bg=(1, 1, 1), base=False):
        """Mean absolute error of one image and the gradients of all parameters, without autograd: the fast way to train."""
        x, size, quat, lo, c0, c1 = (getattr(s, k).detach().numpy() for k in ("x", "size", "quat", "o", "c0", "c1")); m = 0 if base else (s.on + 1) ** 2 - 1; a = cam.R, cam.eye, float(cam.f); U, Q, Z, C = _place(x, size, quat, c0, c1, m, *a, float(cam.cx), float(cam.cy), LOW); O = 1 / (1 + np.exp(-lo)); w, h = cam.w, cam.h; ext, off, L, nx, ny, order = _sort(U, Q, O, Z, w, h)
        E, e = _backward(U, Q, O, C, ext, off, L, nx, ny, w, h, np.asarray(bg, np.float32), np.float32(CUT), np.float32(FAR), np.asarray(I), np.float32(1 / (3 * w * h))); E = _gather(E, L, len(x)); P = (s.x, s.size, s.quat, s.c0, s.c1, s.o)
        for p in P:
            if p.grad is None: p.grad = torch.zeros_like(p)
        _place_back(E, x, size, quat, C, c1, m, *a, LOW, *(p.grad.numpy() for p in P[:5])); s.o.grad.numpy()[:] = E[:, 5] * O * (1 - O)
        return e / (3 * w * h)

    def groups(s, scale=1.0, x=1.6e-4, colour=2.5e-3, rest=20, opacity=0.05, size=5e-3, quat=1e-3): return [dict(params=[s.x], lr=x * scale, name="x"), dict(params=[s.c0], lr=colour, name="c0"), dict(params=[s.c1], lr=colour / rest, name="c1"), dict(params=[s.o], lr=opacity, name="o"), dict(params=[s.size], lr=size, name="size"), dict(params=[s.quat], lr=quat, name="quat")]


def psnr(a, b, m=None): d = (np.asarray(a, float) - np.asarray(b, float)) ** 2; return -10 * math.log10(max(float(d.mean() if m is None else d[m].mean()), 1e-12))


def quat_to(n):
    """Rotations (as quaternions) that turn the third axis into the directions n."""
    n = np.asarray(n, float); n = n / np.linalg.norm(n, axis=1, keepdims=True); q = np.stack([1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))], 1); q[n[:, 2] < -0.9999] = (0, 1, 0, 0); return q / np.linalg.norm(q, axis=1, keepdims=True)


def check():
    global CUT, FAR; CUT, FAR = 1e-5, 12.0                                             # without the cut the image is smooth, so that differences can be taken
    """The gradients against finite differences in double steps, and the time of one training step."""
    rng = np.random.default_rng(0); n = 60; m = Splats(rng.normal(size=(n, 3)) * 0.4, np.exp(rng.normal(size=(n, 3)) * 0.3) * 0.12, rng.normal(size=(n, 4)), rng.uniform(0.2, 0.8, n), rng.uniform(0.2, 0.8, (n, 3))); m.c1.data += torch.randn_like(m.c1) * 0.05; cam = Camera((0, -4, 1.0), (0, 0, 0), (64, 48), 30); G = torch.randn(48, 64, 3); f = lambda: float((m(cam)[0].detach().double() * G).sum()); (m(cam)[0] * G).sum().backward(); r = []
    for name, p in m.named_parameters():
        for k in rng.choice(p.numel(), 40, replace=False):
            e = 2e-3; v = p.data.view(-1); a = float(v[k]); v[k] = a + e; u = f(); q = m(cam)[1]["seen"]; v[k] = a - e; d = f(); same = np.array_equal(q, m(cam)[1]["seen"]); v[k] = a; same and r.append((name, (u - d) / (2 * e), float(p.grad.view(-1)[k])))
    for name in dict(m.named_parameters()): a, b = np.array([x[1:] for x in r if x[0] == name]).T; print(f"{name:5s} correlation {np.corrcoef(a, b)[0, 1]:.4f}  largest difference {np.abs(a - b).max():.4f} of {np.abs(a).max():.3f}")
    I = torch.rand(48, 64, 3); m.zero_grad(); (m(cam)[0] - I).abs().mean().backward(); g = {k: p.grad.clone() for k, p in m.named_parameters()}; m.step_l1(cam, I.numpy()); print("fast way against the other:", {k: f"{float((p.grad - g[k]).abs().max() / g[k].abs().max()):.1e}" for k, p in m.named_parameters()})
    CUT, FAR = 1 / 255, 6.0; n = 6000; d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); m = Splats(d, np.full((n, 3), 0.03) * (1, 1, 0.2), quat_to(d), 0.7, rng.uniform(0, 1, (n, 3))); cam = Camera((0, -5, 1.0), (0, 0, 0), (240, 180), 32); opt = torch.optim.Adam(m.groups(), eps=1e-15); I = torch.rand(180, 240, 3); [m(cam)[0].mean().backward() for _ in range(2)]; t = time.time()
    opt = Adam(m.groups()); I = I.numpy(); [(m.step_l1(cam, I), opt.step()) for _ in range(2)]; clock = time.process_time; t = clock()
    for _ in range(20): m.step_l1(cam, I); opt.step()
    print("one step with", n, "splats and 240 x 180 pixels:", round(50 * (clock() - t), 1), "ms of processor time")


if __name__ == "__main__": check()
