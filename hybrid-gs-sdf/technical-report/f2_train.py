#!/usr/bin/env python3
"""F2: train the project's decoder on one shape with one version of the losses.
Usage: GSSDF=... f2_train.py <shape> <variant> <seed> [steps]      -> out/f2/<shape>_<variant>_<seed>_....json (measures over time) and .npz (a slice of the field)
Variants = switches joined by "+"
  project   the script's losses and weights: |f| on the surface (1), softplus(margin - f) more than the margin away from the cloud (0.2), Eikonal term (0.05), random start, learning rate 1e-4, 256 inputs for the scene code
  eik       Eikonal weight 1
  start     the field starts as the distance to a sphere around the centre of the cloud, with the mean distance of the cloud's points as radius
  rays      the "outside" points come from the viewing rays: free space between a camera and a surface point that it sees (f > 0), and points 1 to 5 cm (of a one metre object) behind that surface point (f < 0)
  sharp     (with rays) only the sign counts. The project's softplus has the scale 1, so it pulls with a force of about one half at all distances in the scene; here it has the scale 0.01, no margin, and the weight 2. The points behind the surface, and as many
            in front of it, lie along the mean direction of all cameras that see the surface point, because a grazing ray leaves the object again after a short way
  strong    strong coordinates: no inputs for a scene code, start weights of the three coordinates five times larger, learning rate 1e-3
  truth     upper limit: the exact signed distance as target
  code      with a scene code of the size that the encoder gives. Without it the code is zero: for one scene it is only a bias, and without it the network learns faster
Environment, for single changes (they become part of the file name): F2_LATENT = number of inputs for the scene code, F2_GAIN = factor on the start weights of the coordinates, F2_LR = learning rate, F2_WE = Eikonal weight, F2_WO = weight of the outside or ray term;
F2_BATCH = points of each kind per step (default 256; the project uses 2,048), F2_WIDTH = units per layer (default 256 as in the project).
The weights of a linear layer start at a size of 1/sqrt(3 * number of inputs): with 256 code inputs beside 3 coordinates they are sqrt(259/3) = 9.3 times smaller than without."""
from field import *
shape, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 3000; on = set(variant.split("+")); strong, sharp = "strong" in on, "sharp" in on
E = os.environ; NB, WID = int(E.get("F2_BATCH", 256)), int(E.get("F2_WIDTH", 256)); LAT = int(E.get("F2_LATENT", 0 if strong else 256)); GAIN = float(E.get("F2_GAIN", 5 if strong else 1)); LR = float(E.get("F2_LR", 1e-3 if strong else 1e-4)); w_e = float(E.get("F2_WE", 1.0 if "eik" in on else 0.05)); w_o = float(E.get("F2_WO", 2.0 if sharp else 0.2))
tag = f"{shape}_{variant}_{seed}_w{WID}_b{NB}" + (f"_l{LAT}" if "F2_LATENT" in E else "") + (f"_g{E['F2_GAIN']}" if "F2_GAIN" in E else "") + "".join(f"_{k.lower()}{E['F2_' + k]}" for k in ("LR", "WE", "WO") if "F2_" + k in E); os.makedirs(f"{H}/out/f2", exist_ok=True)
g = torch.Generator().manual_seed(100 + seed); S = cloud(shape, 20000, g); f = Field(seed, code="code" in on, width=WID, latent=LAT); z = f.z; f.net.mlp[0].weight.data[:, :3] *= GAIN; O = outside(S, 60000, g); a, b = P["point_bbox"](S, expand=EXPAND); t0 = time.time(); R = lambda n, k: torch.randint(0, n, (k,), generator=g); U = lambda: torch.rand(NB, 1, generator=g)
info = {}
if "start" in on:                                                      # 1,200 steps towards the sphere
    c = S.mean(0); r = float(L(S - c).mean()); q = torch.optim.Adam(f.net.parameters(), lr=3e-4, betas=(0.9, 0.99)); info = dict(start_radius=r, start_distance_on_surface=float((L(S - c) - r).abs().mean()))
    for k in range(1200):
        if k == 900: q.param_groups[0]["lr"] = 5e-5
        x = torch.rand(2 * NB, 3, generator=g) * (b - a) + a; l = (f(x) - (L(x - c) - r)).abs().mean(); q.zero_grad(); l.backward(); q.step()
    info["start_error"] = float(l.detach())
if "rays" in on:
    C = cameras(); V = visible(shape, S, C); I, J = torch.nonzero(V, as_tuple=True); info.update(visible_pairs=len(I), points_seen=float(V.any(1).float().mean())); MEAN = F.normalize((F.normalize(C[None] - S[:, None], dim=2) * V[..., None]).sum(1), dim=1)      # mean direction from a point to the cameras that see it
opt = torch.optim.Adam(f.net.parameters(), lr=LR, betas=(0.9, 0.99)); log = [dict(step=0, **measure(f, shape, S))]; print(tag, info, {k: round(v, 3) for k, v in log[0].items() if isinstance(v, float)}, flush=True)
for k in range(1, STEPS + 1):
    if "truth" in on: x = torch.rand(2 * NB, 3, generator=g) * (b - a) + a; loss = (f(x) - SHAPES[shape](x)).abs().mean(); parts = [loss]
    else:
        s = S[R(len(S), NB)]; parts = [P["surface_zero_loss"](f.net, s, z)]
        if "rays" in on:
            i = R(len(I), NB); p, c = S[I[i]], C[J[i]]; d = F.normalize(c - p, dim=1); free = p + (U() * (0.6 - MARGIN) + MARGIN) * d; o = torch.rand(NB, 3, generator=g) * (b - a) + a
            if sharp: n = MEAN[I[i]]; front, back = p + (0.01 + 0.04 * U()) * n, p - (0.01 + 0.04 * U()) * n; parts += [(F.softplus(-f(free), beta=100).mean() + F.softplus(-f(front), beta=100).mean()) / 2 + F.softplus(f(back), beta=100).mean()]
            else: back = p - (0.01 + 0.04 * U()) * d; parts += [P["outside_positive_loss"](f.net, free, z, margin=MARGIN) + F.softplus(MARGIN + f(back)).mean()]
        else: o = O[R(len(O), NB)]; parts += [P["outside_positive_loss"](f.net, o, z, margin=MARGIN)]
        parts += [P["eikonal_loss"](f.net, torch.cat([s + 0.01 * torch.randn(NB, 3, generator=g), o]), z)]; loss = parts[0] + w_o * parts[1] + w_e * parts[2]
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if k in (100, 250, 500, 1000) or k % (STEPS // 12) == 0: log.append(dict(step=k, losses=[float(p.detach()) for p in parts], total=float(loss.detach()), **measure(f, shape, S))); print(tag, k, round(time.time() - t0), "s", [round(v, 4) for v in log[-1]["losses"]], {q: round(v, 3) for q, v in log[-1].items() if isinstance(v, float)}, flush=True)
json.dump(dict(shape=shape, variant=variant, seed=seed, steps=STEPS, batch=NB, width=WID, latent=LAT, gain=GAIN, lr=LR, w_eikonal=w_e, w_sign=w_o, info=info, log=log), open(f"{H}/out/f2/{tag}.json", "w"))
h = torch.linspace(-0.65, 0.65, 200); Y = dict(sphere="xz", torus="xz", box="xy", rods="xz")[shape]; A, B = torch.meshgrid(h, h, indexing="ij"); X = torch.stack([A, 0 * A, B] if Y == "xz" else [A, B, 0 * A], -1); np.savez_compressed(f"{H}/out/f2/{tag}.npz", value=values(f, X).numpy().astype(np.float32), true=SHAPES[shape](X).numpy().astype(np.float32)); os.makedirs(f"{H}/out/f2w", exist_ok=True); torch.save(dict(net=f.net.state_dict(), z=z), f"{H}/out/f2w/{tag}.pt"); print("DONE", tag)
