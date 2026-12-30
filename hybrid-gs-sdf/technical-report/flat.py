#!/usr/bin/env python3
"""Library of the tests in the plane: closed curves with a known signed distance, the project's decoder class in a small version (two inputs, 64 units), the project's own loss functions, rays, and measures.
Environment: GSSDF = path of the project's train_unified_world_model.py."""
from field import P, MARGIN, EXPAND, L, gradient, nearest, crossings, values
from field import np, torch, nn, F, os, sys, json, math, time, H
torch.set_num_threads(1)


def circle(x): return L(x) - 0.5


def ring(x): return (L(x) - 0.38).abs() - 0.13


def block(x): q = x.abs() - x.new_tensor([0.5, 0.25]); return L(q.clamp(min=0)) + q.max(-1).values.clamp(max=0)


def star(x):  # five round arms: the smallest distance to five segments from the centre, minus half a width
    d = []
    for k in range(5): a = x.new_tensor([math.sin(2 * math.pi * k / 5), math.cos(2 * math.pi * k / 5)]) * 0.42; t = ((x * a).sum(-1) / (a * a).sum()).clamp(0, 1); d.append(L(x - t[..., None] * a))
    return torch.stack(d).min(0).values - 0.08


SHAPES = dict(circle=circle, ring=ring, block=block, star=star)


def cloud(shape, n, g):
    f = SHAPES[shape]; out = []
    while sum(len(o) for o in out) < n:
        x = (torch.rand(100000, 2, generator=g) - 0.5) * 1.3; x = x[f(x).abs() < 0.01]
        for _ in range(4): y, d = gradient(f, x); x = x - y[:, None] * d
        out.append(x[f(x).abs() < 1e-4])
    x = torch.cat(out); return x[torch.randperm(len(x), generator=g)[:n]]


def box_of(S): return P["point_bbox"](S, expand=EXPAND)


def outside(S, n, g):
    """The project's rule: anywhere in the enlarged box, more than the margin away from the cloud."""
    a, b = box_of(S); out = []
    while sum(len(o) for o in out) < n: x = torch.rand(2 * n, 2, generator=g) * (b - a) + a; out.append(x[nearest(x, S) > MARGIN])
    return torch.cat(out)[:n]


def cameras(n=24, r=2.0): t = torch.arange(n) * 2 * math.pi / n; return r * torch.stack([torch.sin(t), torch.cos(t)], 1)


def visible(shape, X, C):
    """Which camera sees which point of the true curve (as structure from motion would store it)."""
    f = SHAPES[shape]; _, n = gradient(f, X); V = []
    for c in C: d = F.normalize(c - X, dim=1); k = torch.linspace(0.01, 1.4, 140); V.append(((n * d).sum(1) > 0.05) & (torch.stack([f(X + a * d) for a in k]).min(0).values > 0))
    return torch.stack(V, 1)


class Field:
    """The project's decoder class with two inputs; width 64 instead of 256."""

    def __init__(s, seed, width=64, latent=0, gain=1.0): torch.manual_seed(seed); s.net = P["SDFDecoder"](latent_dim=latent - 1, hidden_dim=width, n_layers=6); s.z = torch.zeros(1, latent); s.net.mlp[0].weight.data[:, :2] *= gain        # latent > 0: inputs for a scene code, all zero; gain: factor on the start weights of the coordinates

    def __call__(s, x): return s.net(x, s.z).squeeze(-1)


def grid(n=160, half=0.65): h = torch.linspace(-half, half, n); return torch.stack(torch.meshgrid(h, h, indexing="ij"), -1), float(h[1] - h[0])


def evaluate(f, X, chunk=65536):
    with torch.no_grad(): return torch.cat([f(x) for x in X.reshape(-1, 2).split(chunk)]).reshape(X.shape[:-1])


def zero_set(v, X):
    out = []
    for d in range(2):
        a, b = v.narrow(d, 0, v.shape[d] - 1), v.narrow(d, 1, v.shape[d] - 1); p, q = X.narrow(d, 0, v.shape[d] - 1), X.narrow(d, 1, v.shape[d] - 1); k = (a < 0) != (b < 0); t = a[k] / (a[k] - b[k]); out.append(p[k] + t[:, None] * (q[k] - p[k]))
    return torch.cat(out)


def measure(f, shape, S):
    """iou: overlap of {f < 0} with the true inside. chamfer: mean of the two mean distances between the zero set and the true curve. slope: mean length of the gradient. error: mean |f - true distance|. Everything inside the box in which the field is trained."""
    S = S.detach(); X, h = grid(); v = evaluate(f, X); s = SHAPES[shape](X); a, b = box_of(S); M = ((X >= a) & (X <= b)).all(-1); C = zero_set(v, X); C = C[((C >= a) & (C <= b)).all(-1)]; g = gradient(f, X[M][::7])[1].detach(); u = s.abs(); i, o = (s < -0.02) & M, (s > 0.02) & M
    m = dict(box=1.0, iou=float(((v < 0) & (s < 0) & M).sum() / (((v < 0) | (s < 0)) & M).sum()), slope=float(L(g).mean()), error=float((v - s).abs()[M].mean()), error_unsigned=float((v - u).abs()[M].mean()), surface=float(evaluate(f, S).abs().mean()), inside_negative=float((v[i] < 0).float().mean()), outside_positive=float((v[o] > 0).float().mean()))
    if len(C): c, d = float(SHAPES[shape](C).abs().mean()), float(nearest(S, C).mean()); m.update(accuracy=c, completeness=d, chamfer=(c + d) / 2)
    return m
