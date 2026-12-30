#!/usr/bin/env python3
"""F5: small checks for the analysis, made after an independent reading of the report. Usage: GSSDF=... f5_checks.py      -> out/f5_checks.json
signs    loss of the signed distance d, of -d (inside and outside exchanged), of |d| and of the flat field, and the single terms for d
waves    a small wave sin(k x) added to the flat field: the smallest whole k for which it lowers the loss (the objects have the size one)
units    the same sphere in a scene that is D times longer: best factor of a distance field whose zero set is 5% too large, for three ways to choose the Eikonal weight
start    the untrained network over 20 random starts: the constant and the spread of its output over the box, with and without inputs for the scene code
course   mean slope over the training with the project's setting, and overlap over the training with the full repair, from the stored runs"""
from field import *
import glob
class Fn:                                                              # a function in place of the network
    def __init__(s, f): s.f = f
    def __call__(s, x, z): return s.f(x)[:, None]


def terms(f, S, O, E): D = Fn(f); return [float(P["surface_zero_loss"](D, S, None)), float(P["outside_positive_loss"](D, O, None, margin=MARGIN)), float(P["eikonal_loss"](D, E, None).detach())]


tot = lambda t, wo=0.2, we=0.05: t[0] + wo * t[1] + we * t[2]; out = dict(signs={}, waves={}, units={}, start={}, course={}); sg = float(torch.sigmoid(torch.tensor(MARGIN)))
for name, d in SHAPES.items():
    g = torch.Generator().manual_seed(0); S = cloud(name, 20000, g); O = outside(S, 40000, g); E = torch.cat([S[:10000] + 0.01 * torch.randn(10000, 3, generator=g), O[:10000]])
    T = {k: terms(f, S, O, E) for k, f in dict(signed=d, exchanged=lambda x: -d(x), unsigned=lambda x: d(x).abs(), flat=lambda x: 0 * x[..., 0]).items()}; out["signs"][name] = dict(total={k: tot(v) for k, v in T.items()}, terms_signed=T["signed"], share_inside=float((d(O) < 0).float().mean()), second_term_of_threshold=0.2 * sg * float(d(O).mean()))
    flat, k0 = tot(T["flat"]), None
    for k in range(1, 60):
        best = min(tot(terms(lambda x: 1e-3 * torch.sin(k * x @ torch.tensor(a) + p), S, O, E)) for a in ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.577, 0.577, 0.577]) for p in (0.0, 0.8, 1.57, 2.36))
        if best < flat - 1e-7: k0 = k; break
    out["waves"][name] = k0; print(name, {k: round(v, 4) for k, v in out["signs"][name]["total"].items()}, "terms of d", [round(v, 3) for v in T["signed"]], "second term", round(out["signs"][name]["second_term_of_threshold"], 4), "smallest k", k0, flush=True)
g = torch.Generator().manual_seed(0); S0 = cloud("sphere", 20000, g); O0 = outside(S0, 40000, g); s = torch.linspace(0, 1.5, 1501)
for D in (0.1, 1.0, 10.0):
    G = (L(O0) - 0.55)[:10000] * D; A = 0.05 * D; row = {}
    for lab, w in (("0.05", 0.05), ("0.05 times D", 0.05 * D), ("0.05 / D", 0.05 / D), ("1", 1.0), ("1 times D", D), ("1 / D", 1 / D)): v = s * A + 0.2 * F.softplus(MARGIN * 1.0 - s[:, None] * G[None]).mean(1) + w * (1 - s) ** 2; row[lab] = float(s[v.argmin()])
    out["units"][str(D)] = row; print("scene of size", D, "best factor for w_E =", row)
x = (torch.rand(4000, 3, generator=torch.Generator().manual_seed(0)) - 0.5) * 1.2
for w in (256, 64):
    for lat in (256, 0):
        m, sd, sl, co, bi = [], [], [], [], []
        for q in range(20):
            f = Field(q, code=False, width=w, latent=lat); y, gr = gradient(f, x); m.append(float(y.mean())); sd.append(float(y.std())); sl.append(float(L(gr).mean())); co.append(float(f.net.mlp[0].weight[:, :3].std())); bi.append(float(f.net.mlp[0].bias.std()))
        a = np.abs(m); out["start"][f"{w} units, {lat} code inputs"] = dict(constant_size=[float(np.median(a)), float(a.min()), float(a.max())], negative=float(np.mean(np.array(m) < 0)), spread=[float(np.median(sd)), float(min(sd)), float(max(sd))], slope=float(np.median(sl)), weights_of_coordinates=float(np.mean(co)), biases=float(np.mean(bi))); print(w, lat, {k: (np.round(v, 5).tolist()) for k, v in out["start"][f"{w} units, {lat} code inputs"].items()})
for name in SHAPES:
    R = {}
    for v in ("project", "rays+start+eik+sharp+strong"):
        for f in sorted(glob.glob(f"{H}/out/f2/{name}_{v}_?_w64_b256.json")): r = json.load(open(f)); R.setdefault(v, []).append(dict(seed=r["seed"], steps=[q["step"] for q in r["log"]], slope=[round(q["slope"], 4) for q in r["log"]], overlap=[round(q["iou"], 3) for q in r["log"]]))
    out["course"][name] = R
    for v, k in (("project", "slope"), ("rays+start+eik+sharp+strong", "overlap")):
        for r in R.get(v, []): print(name, v[:12], r["seed"], list(zip(r["steps"], r[k]))[:9])
json.dump(out, open(f"{H}/out/f5_checks.json", "w"), indent=1)
