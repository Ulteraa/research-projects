#!/usr/bin/env python3
"""F1: what the project's three losses are worth for fields that we can write down. Usage: GSSDF=... f1_values.py   -> out/f1_values.json"""
from field import *
out = {}
for shape, s in SHAPES.items():
    torch.manual_seed(0); S = cloud(shape, 20000, torch.Generator().manual_seed(0)); O = outside(S, 20000, torch.Generator().manual_seed(1)); sur = S[:4096]; E = torch.cat([sur + 0.01 * torch.randn_like(sur), O[:4096]]); r = dict(outside_points_inside_object=float((s(O) < 0).float().mean()))
    a = torch.tensor([0.0, 0.0, 1.0]); T = dict(signed=s, unsigned=lambda x: s(x).abs(), flat=lambda x: 0 * x[..., 0], plane=lambda x: (x * a).sum(-1), constant=lambda x: 0 * x[..., 0] + MARGIN, half=lambda x: 0.5 * s(x).abs())
    for k, f in T.items():
        D = type("D", (), {"__call__": lambda q, x, z, f=f: f(x)[:, None]})(); L_ = dict(surface=float(P["surface_zero_loss"](D, sur, None)), outside=float(P["outside_positive_loss"](D, O, None, margin=MARGIN)), eikonal=float(P["eikonal_loss"](D, E, None).detach()))
        for n, w in (("project", (1.0, 0.2, 0.05)), ("eikonal1", (1.0, 0.2, 1.0))): L_[n] = sum(p * q for p, q in zip(w, (L_["surface"], L_["outside"], L_["eikonal"])))
        r[k] = L_
    out[shape] = r; print(shape, "outside samples inside the object", round(100 * r["outside_points_inside_object"], 1), "%", {k: (round(v["project"], 4), round(v["eikonal1"], 3)) for k, v in r.items() if isinstance(v, dict)})
S = cloud("torus", 20000, torch.Generator().manual_seed(0)); x = torch.rand(4000, 3) - 0.5; assert torch.allclose(nearest(x, S), P["nearest_distance"](x, S), atol=1e-4); q = P["sample_outside_points"](S, n=2048, margin=MARGIN, bbox_expand=EXPAND); w = outside(S, 20000, torch.Generator().manual_seed(1)); print("project's sampler against ours, share inside the object:", float((torus(q) < 0).float().mean()), float((torus(w) < 0).float().mean()), "smallest distance", float(torus(q).abs().min()), float(torus(w).abs().min()))
json.dump(out, open(f"{H}/out/f1_values.json", "w"), indent=1)
