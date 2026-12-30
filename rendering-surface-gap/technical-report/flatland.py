"""Flatland: Gaussian splatting of a textured curve in a plane, seen by one-dimensional cameras. Small enough for exact Jacobians and exact least squares.
Units are chosen like a DTU scene: camera distance 650 mm, focal length 2892/4 pixels, 400 pixels per camera (a quarter of 1600)."""
import json, sys, time
import numpy as np
import torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
DIST, F, W = 650.0, 723.0, 400; H = __file__.rsplit("/", 1)[0]


def surface(x, amp=1.0): return amp * (18.0 * torch.sin(2 * np.pi * x / 170.0) + 7.0 * torch.sin(2 * np.pi * x / 61.0 + 1.0))            # height towards the cameras, mm
def slope(x, amp=1.0): return amp * (18.0 * 2 * np.pi / 170 * torch.cos(2 * np.pi * x / 170.0) + 7.0 * 2 * np.pi / 61 * torch.cos(2 * np.pi * x / 61.0 + 1.0))


def texture(x, contrast, seed=0, lo=8.0, hi=80.0, n=16):
    r = np.random.default_rng(seed); k = 2 * np.pi / np.exp(r.uniform(np.log(lo), np.log(hi), n)); a = r.uniform(0.5, 1, n); p = r.uniform(0, 2 * np.pi, n); s = contrast / np.sqrt((a ** 2).sum() / 2)
    return 0.5 + s * sum(float(a[i]) * torch.sin(float(k[i]) * x + float(p[i])) for i in range(n))


def cameras(n, half):  # n cameras on an arc of +- half degrees around the object; all look at its centre
    a = torch.deg2rad(torch.linspace(-half, half, n)) if n > 1 else torch.zeros(1); return a, torch.stack([DIST * torch.sin(a), DIST * torch.cos(a)], 1)


# parameters of a splat: 0 x, 1 y, 2 log length, 3 log thickness, 4 angle, 5 opacity logit, 6.. colour coefficients (polynomial in the camera angle)
def make(n, contrast, half=300.0, deg=0, thick=0.1, seed=0, opacity=3.0, amp=1.0, overlap=0.75):
    x = torch.linspace(-half, half, n); P = torch.zeros(n, 7 + deg); P[:, 0], P[:, 1] = x, surface(x, amp); P[:, 2] = np.log(2 * half / n * overlap); P[:, 3] = np.log(thick); P[:, 4] = torch.atan(slope(x, amp)); P[:, 5] = opacity; P[:, 6] = texture(x, contrast, seed); return P


def splat(P, a, C, wide=0.0):
    """Per camera: alpha of every splat at every pixel (sorted from near to far), depths and colours. wide > 0 widens the pixel filter (in pixels)."""
    ca, sa = torch.cos(a), torch.sin(a); d = P[None, :, :2] - C[:, None]; X = ca[:, None] * d[..., 0] - sa[:, None] * d[..., 1]; Z = -(sa[:, None] * d[..., 0] + ca[:, None] * d[..., 1]); u = F * X / Z + W / 2
    c, s = torch.cos(P[:, 4]), torch.sin(P[:, 4]); L2, T2 = torch.exp(2 * P[:, 2]), torch.exp(2 * P[:, 3]); S00, S01, S11 = c * c * L2 + s * s * T2, c * s * (L2 - T2), s * s * L2 + c * c * T2; jx, jz = F / Z, F * X / Z ** 2
    gx, gy = jx * ca[:, None] + jz * sa[:, None], -jx * sa[:, None] + jz * ca[:, None]; var = gx ** 2 * S00 + 2 * gx * gy * S01 + gy ** 2 * S11 + 0.25 + wide ** 2                     # du = jx dX - jz dZ, dX = ca dx - sa dy, dZ = -(sa dx + ca dy)
    order = torch.argsort(Z.detach(), 1); g = lambda q: torch.gather(q, 1, order); px = torch.arange(W) + 0.5; al = torch.sigmoid(P[:, 5])[order][..., None] * torch.exp(-0.5 * (px[None, None] - g(u)[..., None]) ** 2 / g(var)[..., None])
    col = sum(P[:, 6 + k][None] * (a[:, None] / 0.35) ** k for k in range(P.shape[1] - 6)); return al, g(Z), g(col.expand(len(a), -1)), order


def blend(al):  # weights of all splats and the light that passes
    T = torch.cumprod(torch.cat([torch.ones_like(al[:, :1]), 1 - al], 1), 1); return T[:, :-1] * al, T[:, -1]


def render(P, a, C, bg=0.0, **k): al, Z, col, _ = splat(P, a, C, **k); w, T = blend(al); return (w * col[..., None]).sum(1) + T * bg


def weights(P, a, C):  # images = A c for view-independent colours c: camera, pixel, splat
    al, Z, col, o = splat(P, a, C); w, _ = blend(al); return torch.zeros_like(w).scatter_(1, o[..., None].expand_as(w), w).permute(0, 2, 1)


def jacobian(P, a, C): return torch.func.jacfwd(lambda p: render(p.reshape(P.shape), a, C).reshape(-1))(P.reshape(-1)).reshape(-1, *P.shape)
def normal(P): return torch.stack([-torch.sin(P[:, 4]), torch.cos(P[:, 4])], 1)
def gradient(I): return float((0.5 * (I[:, 2:] - I[:, :-2])).pow(2).mean().sqrt())
def psnr(e): return -20 * np.log10(e)
