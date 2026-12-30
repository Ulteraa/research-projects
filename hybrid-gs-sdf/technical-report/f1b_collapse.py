#!/usr/bin/env python3
"""F1b: the condition for the collapse in numbers. For fields g with slope one we compute A = mean |g| on the cloud, the threshold 2 w_E + w_O zeta'(m) E_O[g], and the best factor s in s*g (by search).
Fields: the true signed distance of the object made larger or smaller, a plane, the sphere with the mean radius of the cloud, a small sphere. Usage: GSSDF=... f1b_collapse.py     -> out/f1b_collapse.json"""
from field import *
out = {}
for shape, d in SHAPES.items():
    S = cloud(shape, 20000, torch.Generator().manual_seed(0)); O = outside(S, 40000, torch.Generator().manual_seed(1)); c = S.mean(0); r = float(L(S - c).mean()); half = float((S.max(0).values - S.min(0).values).min()) / 2; T = {"sphere_mean_radius": lambda x: L(x - c) - r, "sphere_small": lambda x: L(x - c) - half / 3, "plane": lambda x: x[..., 2]}
    for o in (0.02, 0.05, 0.08, 0.1, 0.11, 0.12, 0.13, 0.15, 0.2): T[f"larger{o}"] = lambda x, o=o: d(x) - o
    R = {}
    for k, g in T.items():
        a, e = float(g(S).abs().mean()), float(g(O).mean()); row = dict(A=a, mean_outside=e)
        for name, w in (("project", 0.05), ("eik", 1.0)):
            s = torch.linspace(0, 1.5, 301); G = g(O)[:10000]; v = s * a + 0.2 * F.softplus(MARGIN - s[:, None] * G[None]).mean(1) + w * (1 - s) ** 2; row[name] = dict(threshold=2 * w + 0.2 * float(torch.sigmoid(torch.tensor(MARGIN))) * e, best_slope=float(s[v.argmin()]))
        R[k] = row
    out[shape] = R; print(shape, {k: (round(v["A"], 3), round(v["mean_outside"], 3), round(v["project"]["threshold"], 3), round(v["project"]["best_slope"], 2), round(v["eik"]["best_slope"], 2)) for k, v in R.items()}, flush=True)
json.dump(out, open(f"{H}/out/f1b_collapse.json", "w"), indent=1)
