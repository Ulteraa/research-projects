#!/usr/bin/env python3
"""F5b: the values of the project's losses for the right and the exchanged sign in the plane (as "signs" in f5_checks.py for the shapes in space). Usage: GSSDF=... f5b_signs_plane.py      -> out/f5b_signs_plane.json"""
from flat import *


class Fn:                                                              # a function in place of the network
    def __init__(s, f): s.f = f
    def __call__(s, x, z): return s.f(x)[:, None]


out = {}
for name, d in SHAPES.items():
    g = torch.Generator().manual_seed(0); S = cloud(name, 20000, g).detach(); O = outside(S, 40000, g); E = torch.cat([S[:10000] + 0.01 * torch.randn(10000, 2, generator=g), O[:10000]]); r = {}
    for k, f in dict(signed=d, exchanged=lambda x: -d(x), unsigned=lambda x: d(x).abs(), flat=lambda x: 0 * x[..., 0]).items():
        D = Fn(f); r[k] = float(P["surface_zero_loss"](D, S, None)) + 0.2 * float(P["outside_positive_loss"](D, O, None, margin=MARGIN)) + 0.05 * float(P["eikonal_loss"](D, E, None).detach())
    out[name] = dict(total=r, share_inside=float((d(O) < 0).float().mean())); print(name, {k: round(v, 4) for k, v in r.items()}, "share of the \"outside\" points inside", round(out[name]["share_inside"], 3))
json.dump(out, open(f"{H}/out/f5b_signs_plane.json", "w"), indent=1)
