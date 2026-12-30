#!/usr/bin/env python3
"""F2, plane: train a field on one closed curve with one version of the losses. Usage: GSSDF=... f2_flat.py <shape|all> <variant|all> <seeds, e.g. 0,1,2> [steps] (default 6,000 steps, with "strong" 2,000)    -> out/flat/<shape>_<variant>_<seed>.json, .npz (the field on a grid), .pt (weights)
Variants = switches as in f2_train.py: project (the script's losses, weights and learning rate; random start; 256 inputs for the scene code, all zero) | eik (Eikonal weight 1 instead of 0.05) | start (the field starts as the distance to a circle with the mean radius of the cloud)
 | rays (free space in front of a seen point and inside shortly behind it, instead of the "outside" points) | sharp (with rays: only the sign counts, scale 0.01, weight 2, points along the mean viewing direction) | strong (no code inputs, start weights of the coordinates five times larger, learning rate 1e-3) | truth (exact distance as target)
Environment: WIDTH = units per layer (64), LATENT = number of inputs for a scene code (256, with "strong" 0)"""
from flat import *
ALL = ["project", "project+strong", "rays+start+eik+sharp+strong", "rays+eik+sharp+strong", "start+eik+strong", "rays+start+eik+strong", "rays+start+sharp+strong", "rays+start+eik+sharp", "truth+strong"]; NB = 256       # the third is the full repair, the next five leave out one part


def field_for(on, seed, width=64):
    """The network of a variant and its learning rate."""
    k = "strong" in on; n = int(os.environ.get("LATENT", 0 if k else 256)); return Field(seed, width, n, 5.0 if k else 1.0), 1e-3 if k else 1e-4, n


def fit_start(f, S, a, b, g, steps=1500):
    c = S.mean(0); r = float(L(S - c).mean()); q = torch.optim.Adam(f.net.parameters(), lr=1e-3)
    for k in range(steps):
        if k == steps * 2 // 3: q.param_groups[0]["lr"] = 1e-4
        x = torch.rand(NB, 2, generator=g) * (b - a) + a; l = (f(x) - (L(x - c) - r)).abs().mean(); q.zero_grad(); l.backward(); q.step()
    return dict(radius=r, A=float((L(S - c) - r).abs().mean()), error=float(l.detach()))


class Losses:
    """The project's three losses on fresh samples, with the switches."""

    def __init__(s, shape, on, S, g, cloud_true=True):
        s.on, s.S, s.g, s.w = on, S, g, 1.0 if "eik" in on else 0.05; s.a, s.b = box_of(S); s.O = outside(S, 40000, g)
        if "rays" in on:
            s.C = cameras()
            if cloud_true: V = visible(shape, S, s.C)
            else:                                                                # noisy cloud: the views of the nearest true point; a wrong point (more than 0.05 away) gets three random views
                T = cloud(shape, 5000, g); D = torch.cdist(S, T); V = visible(shape, T, s.C)[D.argmin(1)]; w = D.min(1).values > 0.05; V[w] = False; j = torch.randint(0, len(s.C), (int(w.sum()), 3), generator=g); V[torch.nonzero(w), j] = True
            s.I, s.J = torch.nonzero(V, as_tuple=True); s.seen = float(V.any(1).float().mean()); s.N = F.normalize((F.normalize(s.C[None] - S[:, None], dim=2) * V[..., None]).sum(1), dim=1)

    def __call__(s, f):
        R = lambda n, k: torch.randint(0, n, (k,), generator=s.g); p = s.S[R(len(s.S), NB)]; one = P["surface_zero_loss"](f.net, p, f.z)
        if "rays" in s.on:
            i = R(len(s.I), NB); q, c = s.S[s.I[i]], s.C[s.J[i]]; d = F.normalize(c - q, dim=1); t = torch.rand(NB, 1, generator=s.g) * (0.6 - MARGIN) + MARGIN; u = 0.01 + 0.04 * torch.rand(NB, 1, generator=s.g)
            if "sharp" in s.on: n = s.N[s.I[i]]; u2 = 0.01 + 0.04 * torch.rand(NB, 1, generator=s.g); two = (F.softplus(-f(q + t * d), beta=100).mean() + F.softplus(-f(q + u2 * n), beta=100).mean()) / 2 + F.softplus(f(q - u * n), beta=100).mean()
            else: two = P["outside_positive_loss"](f.net, q + t * d, f.z, margin=MARGIN) + F.softplus(MARGIN + f(q - u * d)).mean()
            o = torch.rand(NB, 2, generator=s.g) * (s.b - s.a) + s.a
        else: o = s.O[R(len(s.O), NB)]; two = P["outside_positive_loss"](f.net, o, f.z, margin=MARGIN)
        eik = P["eikonal_loss"](f.net, torch.cat([p + 0.01 * torch.randn(NB, 2, generator=s.g), o]), f.z); return one + (2.0 if "sharp" in s.on else 0.2) * two + s.w * eik, (one, two, eik)


def run(shape, variant, seed, steps=None, width=64):
    usual = 2000 if "strong" in variant else 6000; steps = steps or usual; tag = f"{shape}_{variant}_{seed}" + (f"_w{width}" if width != 64 else "") + (f"_l{os.environ['LATENT']}" if "LATENT" in os.environ else "") + (f"_s{steps}" if steps != usual else ""); D = f"{H}/out/flat"; os.makedirs(D, exist_ok=True)
    if os.path.exists(f"{D}/{tag}.json"): return
    g = torch.Generator().manual_seed(100 + seed); S = cloud(shape, 5000, g); on = set(variant.split("+")); f, lr, latent = field_for(on, seed, width); a, b = box_of(S); info = fit_start(f, S, a, b, g) if "start" in on else {}; M = Losses(shape, on, S, g); opt = torch.optim.Adam(f.net.parameters(), lr=lr, betas=(0.9, 0.99)); log = [dict(step=0, **measure(f, shape, S))]; t0 = time.time()
    for k in range(1, steps + 1):
        if "truth" in on: x = torch.rand(2 * NB, 2, generator=g) * (b - a) + a; loss = (f(x) - SHAPES[shape](x)).abs().mean(); parts = (loss,)
        else: loss, parts = M(f)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if k in (100, 250) or k % 500 == 0: log.append(dict(step=k, losses=[float(p.detach()) for p in parts], total=float(loss.detach()), **measure(f, shape, S)))
    X, _ = grid(); np.savez_compressed(f"{D}/{tag}.npz", value=evaluate(f, X).numpy().astype(np.float32)); torch.save(f.net.state_dict(), f"{D}/{tag}.pt"); json.dump(dict(shape=shape, variant=variant, seed=seed, steps=steps, latent=latent, lr=lr, info=info, log=log, seconds=time.time() - t0), open(f"{D}/{tag}.json", "w"))
    print(tag, round(time.time() - t0), "s", {q: round(v, 3) for q, v in log[-1].items() if isinstance(v, float)}, info and {q: round(v, 3) for q, v in info.items()}, flush=True)


if __name__ == "__main__":
    sh = list(SHAPES) if sys.argv[1] == "all" else sys.argv[1].split(","); va = ALL if sys.argv[2] == "all" else sys.argv[2].split(","); st = int(sys.argv[4]) if len(sys.argv) > 4 else None
    for s in map(int, sys.argv[3].split(",")):
        for h in sh:
            for v in va: run(h, v, s, st, int(os.environ.get("WIDTH", 64)))
