#!/usr/bin/env python3
"""F6b: a test of the plane rule. A box of half sizes 0.45 x 0.30 x h is learned with the losses, weights, network inputs and learning rate of the project (64 units, 256 points of each kind, 6,000 steps), for different h.
Prediction, made without training: the flat field stays if E_S|z| - w_O zeta'(m) E_O[z] >= 2 w_E, and otherwise the plane function s z grows to the best factor s of the loss.
Usage: GSSDF=... f6b_slab.py <h> <seed> [steps]       -> out/f6b/slab_<h>_<seed>.json
       GSSDF=... f6b_slab.py curve                   -> out/f6b/curve.json (the prediction alone, for many h)"""
from field import *
os.makedirs(f"{H}/out/f6b", exist_ok=True); sg = float(torch.sigmoid(torch.tensor(MARGIN))); s = torch.linspace(0, 1.5, 1501)


def scene(h, g):
    """Points on the surface and outside of the box, their mean distance from its middle plane, the value of the rule, and the best factor of the plane function."""
    half = torch.tensor([0.45, 0.30, h])
    def slab(x): q = x.abs() - half; return L(q.clamp(min=0)) + q.max(-1).values.clamp(max=0)
    SHAPES["slab"] = slab; S = cloud("slab", 20000, g); O = outside(S, 60000, g); A, m = float(S[:, 2].abs().mean()), float(O[:, 2].mean()); v = s * A + 0.2 * F.softplus(MARGIN - s[:, None] * O[:8000, 2][None]).mean(1) + 0.05 * (1 - s) ** 2; return slab, S, O, A, A - 0.2 * sg * m, float(s[v.argmin()])


if sys.argv[1] == "curve":
    R = [(h, *scene(h, torch.Generator().manual_seed(100))[3:]) for h in np.round(np.arange(0.01, 0.2101, 0.01), 3).tolist()]; json.dump([dict(h=h, mean_distance=A, smallest=q, predicted_slope=p) for h, A, q, p in R], open(f"{H}/out/f6b/curve.json", "w")); print(*[(h, round(A, 3), round(p, 2)) for h, A, q, p in R]); sys.exit()
h, seed = float(sys.argv[1]), int(sys.argv[2]); STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000; g = torch.Generator().manual_seed(100 + seed); slab, S, O, A, small, pred = scene(h, g); a, b = P["point_bbox"](S, expand=EXPAND)
f = Field(seed, code=False, width=64, latent=256); z = f.z; opt = torch.optim.Adam(f.net.parameters(), lr=1e-4, betas=(0.9, 0.99)); R = lambda n, k: torch.randint(0, n, (k,), generator=g); X = torch.rand(4000, 3, generator=g) * (b - a) + a; log = []
for k in range(STEPS + 1):
    if k % 500 == 0:
        y, q = gradient(f, X); sd = slab(X); log.append(dict(step=k, slope=float(L(q).mean()), one_direction=float(L(q.mean(0)) / L(q).mean()), overlap=float(((y < 0) & (sd < 0)).sum() / ((y < 0) | (sd < 0)).sum()), size=float(y.abs().mean())))
    if k == STEPS: break
    p = S[R(len(S), 256)]; o = O[R(len(O), 256)]; loss = P["surface_zero_loss"](f.net, p, z) + 0.2 * P["outside_positive_loss"](f.net, o, z, margin=MARGIN) + 0.05 * P["eikonal_loss"](f.net, torch.cat([p + 0.01 * torch.randn(256, 3, generator=g), o]), z); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
json.dump(dict(h=h, seed=seed, steps=STEPS, mean_distance=A, smallest=small, predicted_slope=pred, log=log), open(f"{H}/out/f6b/slab_{h}_{seed}.json", "w")); print(h, seed, "mean distance", round(A, 3), "predicted slope", round(pred, 2), "slopes", [round(r["slope"], 3) for r in log], "one direction", round(log[-1]["one_direction"], 2), "overlap", round(log[-1]["overlap"], 2), flush=True)
