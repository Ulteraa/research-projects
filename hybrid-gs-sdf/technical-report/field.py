#!/usr/bin/env python3
"""Library of the field tests: shapes with a known signed distance, the project's decoder and losses (cut out of its own file), and the measures.
Environment: GSSDF = path of the project's train_unified_world_model.py."""
import ast, json, math, os, sys, time
from typing import Dict, List, Tuple
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
_want = ["SDFDecoder", "point_bbox", "sample_surface_points", "nearest_distance", "sample_outside_points", "surface_zero_loss", "outside_positive_loss", "eikonal_loss", "gaussian_surface_consistency_loss"]
_ns = dict(torch=torch, nn=nn, F=F, Tuple=Tuple, List=List, Dict=Dict, GaussianModel=object)
for _n in ast.parse(open(os.environ["GSSDF"], encoding="utf-8").read()).body:
    if isinstance(_n, (ast.ClassDef, ast.FunctionDef)) and _n.name in _want: exec(compile(ast.Module(body=[_n], type_ignores=[]), "project", "exec"), _ns)
P = {k: _ns[k] for k in _want}                                         # the project's own pieces
MARGIN, EXPAND = 0.03, 0.20                                            # its default margin and box

# ---- shapes: exact signed distances (negative inside) -----------------------------------------------------------------------------------------
L = lambda x: x.norm(dim=-1)


def sphere(x): return L(x) - 0.5


def torus(x): return L(torch.stack([L(x[..., :2]) - 0.38, x[..., 2]], -1)) - 0.13


def box(x):
    q = x.abs() - x.new_tensor([0.45, 0.30, 0.20]); return L(q.clamp(min=0)) + q.max(-1).values.clamp(max=0)


def capsules(x):  # two crossed rods, one of them thin
    def rod(p, a, r): a = x.new_tensor(a); t = ((p * a).sum(-1) / (a * a).sum()).clamp(-1, 1); return L(p - t[..., None] * a) - r
    return torch.minimum(rod(x, [0.38, 0.0, 0.0], 0.12), rod(x, [0.0, 0.25, 0.38], 0.05))


SHAPES = dict(sphere=sphere, torus=torus, box=box, rods=capsules)


def gradient(f, x):
    x = x.detach().requires_grad_(True); y = f(x); return y.detach(), torch.autograd.grad(y.sum(), x)[0]


def cloud(shape, n, g):
    """n points on the surface, spread evenly by area: points near the surface are pulled onto it."""
    f = SHAPES[shape]; out = []
    while sum(len(o) for o in out) < n:
        x = (torch.rand(200000, 3, generator=g) - 0.5) * 1.3; x = x[f(x).abs() < 0.01]
        for _ in range(3): y, d = gradient(f, x); x = x - y[:, None] * d
        out.append(x[f(x).abs() < 1e-4])
    x = torch.cat(out); return x[torch.randperm(len(x), generator=g)[:n]]


def nearest(q, ref):
    """Distance to the nearest reference point (search tree instead of the project's full matrix; same result)."""
    from scipy.spatial import cKDTree
    return torch.from_numpy(cKDTree(ref.numpy()).query(q.numpy(), workers=1)[0]).float()


def outside(S, n, g):
    """The project's rule for "outside" points: anywhere in the enlarged box, more than the margin away from the point cloud."""
    a, b = P["point_bbox"](S, expand=EXPAND); ref = S[torch.randperm(len(S), generator=g)[:16384]]; out = []
    while sum(len(o) for o in out) < n: x = torch.rand(2 * n, 3, generator=g) * (b - a) + a; out.append(x[nearest(x, ref) > MARGIN])
    return torch.cat(out)[:n]


# ---- cameras and free space ----------------------------------------------------------------------------------------------------------------------
def cameras(n=24, r=2.0):  # spread evenly over a sphere around the object
    i = torch.arange(n) + 0.5; z = 1 - 2 * i / n; a = i * math.pi * (3 - math.sqrt(5)); s = (1 - z * z).sqrt(); return r * torch.stack([s * a.cos(), s * a.sin(), z], 1)


def visible(shape, X, C):
    """Which camera sees which surface point (true shape, sphere tracing from the point towards the camera). Only this visibility is used, as structure from motion gives it."""
    f = SHAPES[shape]; V = []
    for c in C:
        _, n = gradient(f, X); d = c - X; T = L(d); d = d / T[:, None]; ok = (n * d).sum(1) > 0.05; t = torch.full((len(X),), 0.01)
        for _ in range(60): t = torch.minimum(t + f(X + t[:, None] * d).clamp(min=1e-3), T)
        k = torch.linspace(0.01, 1.6, 80); free = torch.stack([f(X + a * d) for a in k]).min(0).values > 0.0; V.append(ok & free)
    return torch.stack(V, 1)


# ---- a field and its measures -----------------------------------------------------------------------------------------------------------------------
class Field:
    """The project's decoder with one fixed scene code of the size that its encoder gives (mean of four normalised codes)."""

    def __init__(s, seed, code=True, width=256, latent=256):
        torch.manual_seed(seed); s.net = P["SDFDecoder"](latent_dim=latent, hidden_dim=width, n_layers=6); z = torch.stack([F.layer_norm(torch.randn(256), (256,)) for _ in range(4)]).mean(0, keepdim=True); s.z = z if code else torch.zeros(1, latent)        # latent = 0: a network without inputs for a code

    def __call__(s, x): return s.net(x, s.z).squeeze(-1)


def grid(n=64, half=0.65): g = torch.linspace(-half, half, n); return torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1), float(g[1] - g[0])


def values(f, X, chunk=65536):
    with torch.no_grad(): return torch.cat([f(x) for x in X.reshape(-1, 3).split(chunk)]).reshape(X.shape[:-1])


def crossings(v, X):
    """Points where the field changes its sign along an edge of the grid (linear interpolation)."""
    out = []
    for d in range(3):
        a, b = v.narrow(d, 0, v.shape[d] - 1), v.narrow(d, 1, v.shape[d] - 1); p, q = X.narrow(d, 0, v.shape[d] - 1), X.narrow(d, 1, v.shape[d] - 1); k = (a < 0) != (b < 0); t = a[k] / (a[k] - b[k]); out.append(p[k] + t[:, None] * (q[k] - p[k]))
    return torch.cat(out)


def measure(f, shape, S, n=64):
    """S = points of the true surface. Lengths in units of the scene (the object is about one unit long). Everything is measured inside the box in which the field is trained (bounding box of S, enlarged as in the project)."""
    X, h = grid(n); v = values(f, X); s = SHAPES[shape](X); a, b = P["point_bbox"](S, expand=EXPAND); M = ((X >= a) & (X <= b)).all(-1); near = (s.abs() < 0.1) & M; i, o = (s < -0.02) & M, (s > 0.02) & M; C = crossings(v, X); C = C[((C >= a) & (C <= b)).all(-1)]; q = X[M]; _, g = gradient(lambda x: f(x), q[torch.arange(0, len(q), max(1, len(q) // 7000))])
    m = dict(box=1.0, inside_negative=float((v[i] < 0).float().mean()), outside_positive=float((v[o] > 0).float().mean()), slope=float(L(g).mean()), size=float(v[M].abs().mean()), error=float((v - s).abs()[near].mean()), error_unsigned=float((v - s.abs()).abs()[near].mean()), crossings=len(C))
    m["balanced"] = 0.5 * (m["inside_negative"] + m["outside_positive"]); m["iou"] = float(((v < 0) & (s < 0) & M).sum() / (((v < 0) | (s < 0)) & M).sum())
    if len(C): m["accuracy"] = float(SHAPES[shape](C).abs().mean()); D = nearest(S[:4000], C); m["completeness"] = float(D.mean()); m["within"] = float((SHAPES[shape](C).abs() < 0.02).float().mean()); m["covered"] = float((D < 0.02).float().mean())
    return m
