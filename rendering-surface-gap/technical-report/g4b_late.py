#!/usr/bin/env python3
"""G4b: can a finished model still repair its surface from the images? Usage: g4b_late.py <harmonic degree 0..3> <seed> [steps of phase 1] [steps of phase 2]   ->  out/g4b_<degree>_<seed>.json; with other steps than 4000 and 8000: out/g4b_<degree>_<seed>_<phase 1>_<phase 2>.json
Phase 1: the splats sit on a displaced surface and may not move; colour, opacity and size are trained until the images fit as well as they can (a finished model with a wrong surface).
Phase 2: everything is trained, positions with one tenth of the first learning rate of 3D Gaussian Splatting. How much of the displacement is repaired?"""
from flatland import *
torch.set_default_dtype(torch.float32); torch.set_num_threads(1); AMP = 0.6; HALF = 230.0; N = 230; STEPS = 12000; FROZEN = 4000; NOISE = 0.01; C0, C1, C2, C3 = 0.28209, 0.48860, 0.54627, 0.59004


from g1_law import S as S0
torch.set_default_dtype(torch.float32); torch.set_num_threads(1)


def exact(a, contrast, seed, noise, rng):  # images of the true painted curve
    from g1_law import S, DS
    a = a.numpy().astype(np.float64); C = np.stack([DIST * np.sin(a), DIST * np.cos(a)], 1); v = (np.arange(W) + 0.5 - W / 2) / F; p = (np.cos(a)[:, None] * v[None] - np.sin(a)[:, None]) / (np.sin(a)[:, None] * v[None] + np.cos(a)[:, None]); y = np.linspace(16, -16, 321)[:, None, None]
    x = C[None, :, :1] + p[None] * (C[None, :, 1:] - y); k = (y - S(x) <= 0).argmax(0); x = np.take_along_axis(x, k[None], 0)[0]
    for _ in range(12): f = x - C[:, :1] - p * (C[:, 1:] - S(x)); x = x - f / (1 + p * DS(x))
    I = texture(torch.as_tensor(x), contrast, seed).numpy(); return torch.tensor(I + noise * rng.standard_normal(I.shape), dtype=torch.float32), np.sin(a)[:, None] * (C[:, :1] - x) + np.cos(a)[:, None] * (C[:, 1:] - S(x))          # images and depths


def shot(P, a, C, q, depth=False):  # one camera: image of the splats, black background
    ca, sa = torch.cos(a), torch.sin(a); dx, dy = P["pos"][:, 0] - C[0], P["pos"][:, 1] - C[1]; X = ca * dx - sa * dy; Z = -(sa * dx + ca * dy); u = F * X / Z + W / 2; c, s = torch.cos(P["ang"][:, 0]), torch.sin(P["ang"][:, 0]); L2, T2 = torch.exp(2 * P["scale"][:, 0]), torch.exp(2 * P["scale"][:, 1])
    S00, S01, S11 = c * c * L2 + s * s * T2, c * s * (L2 - T2), s * s * L2 + c * c * T2; jx, jz = F / Z, F * X / Z ** 2; gx, gy = jx * ca + jz * sa, -jx * sa + jz * ca; var = gx ** 2 * S00 + 2 * gx * gy * S01 + gy ** 2 * S11 + 0.25
    col = 0.5 + C0 * P["dc"][:, 0]
    if q: r = torch.sqrt(dx * dx + dy * dy); sn, cn = -dx / r, -dy / r; b = [C1 * sn, C1 * cn, C2 * 2 * sn * cn, C2 * (cn * cn - sn * sn), C3 * (3 * sn - 4 * sn ** 3), C3 * (4 * cn ** 3 - 3 * cn)][:2 * q]; col = col + sum(P["rest"][:, i] * b[i] for i in range(2 * q))
    o = torch.argsort(Z.detach()); al = torch.sigmoid(P["op"][o, 0])[:, None] * torch.exp(-0.5 * (torch.arange(W) + 0.5 - u[o][:, None]) ** 2 / var[o][:, None]); T = torch.cumprod(torch.cat([torch.ones(1, W), 1 - al]), 0)
    if depth: w = T[:-1] * al; k = (T[1:] < 0.5).int().argmax(0); return (w * Z[o][:, None]).sum(0) / w.sum(0), Z[o][k]          # mean depth and median depth of every ray
    return (T[:-1] * al * col[o][:, None]).sum(0)


def start(kind, seed):
    from g1_law import S, DS
    r = np.random.default_rng(100 + seed); x = np.linspace(-HALF, HALF, N); d = sum(r.standard_normal() * np.sin(2 * np.pi * x / l + r.uniform(0, 6.28)) for l in (140, 200, 280, 400)); d = 4.0 * d / np.sqrt((d ** 2).mean()) if kind == "smooth" else np.full(N, 4.0)
    P = dict(pos=np.stack([x, S(x) + d], 1), scale=np.full((N, 2), np.log(2 * HALF / N)), ang=np.zeros((N, 1)), op=np.full((N, 1), -2.197), dc=np.zeros((N, 1)), rest=np.zeros((N, 6))); return {k: torch.tensor(v, dtype=torch.float32, requires_grad=True) for k, v in P.items()}, d


def geometry(P, a, C, Z):  # depth errors of all rays of the training cameras (positive: too near to the camera)
    m = slice(40, W - 40)
    with torch.no_grad(): e = np.stack([[Z[i][m] - z.numpy()[m] for z in shot(P, a[i], C[i], 0, True)] for i in range(len(a))])
    r = lambda v: dict(rms=float(np.sqrt((v ** 2).mean())), mad=float(np.median(np.abs(v))), mean=float(v.mean())); return dict(mean_depth=r(e[:, 0]), median_depth=r(e[:, 1])), e


if __name__ == "__main__":
    q, seed = int(sys.argv[1]), int(sys.argv[2]); tail = ""
    if len(sys.argv) > 4: FROZEN, STEPS = int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4]); tail = f"_{sys.argv[3]}_{sys.argv[4]}"
    contrast = 0.12; rng = np.random.default_rng(seed); t0 = time.time(); a, _ = cameras(15, 20); a = a.float(); at = (0.5 * (a[1:] + a[:-1])); cam = lambda v: torch.stack([DIST * torch.sin(v), DIST * torch.cos(v)], 1); (I, ZI), (It, _) = (exact(v, contrast, seed, n, rng) for v, n in ((a, NOISE), (at, 0.0)))
    P, d0 = start("shift", seed); extent = 1.1 * float((cam(a) - cam(a).mean(0)).norm(dim=1).max()); lr = dict(pos=1.6e-5 * extent, scale=0.005, ang=0.001, op=0.05, dc=0.0025, rest=0.000125); opt = torch.optim.Adam([dict(params=[P[k]], lr=lr[k], name=k) for k in P], eps=1e-15); C, Ct = cam(a), cam(at); log = []; order = []
    with torch.no_grad(): P["scale"][:, 1] = np.log(0.3); from g1_law import DS; P["ang"][:, 0] = torch.tensor(np.arctan(DS(P["pos"].numpy()[:, 0].astype(float))), dtype=torch.float32)
    def test(A, Q, J):
        with torch.no_grad(): m = slice(40, W - 40); return float(np.mean([-10 * np.log10(float(((shot(P, A[i], Q[i], q) - J[i])[m] ** 2).mean())) for i in range(len(A))]))
    for it in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = 0.0 if it <= FROZEN else lr["pos"]
        if not order: order = list(rng.permutation(len(a)))
        i = order.pop(); loss = (shot(P, a[i], C[i], q) - I[i]).abs().mean(); opt.zero_grad(set_to_none=True); loss.backward()
        if it <= FROZEN: P["pos"].grad = None; P["ang"].grad = None
        opt.step()
        if it in (100, 1000, FROZEN, FROZEN + 100, FROZEN + 300, FROZEN + 1000, FROZEN + 3000, FROZEN + 8000, FROZEN + 15000, FROZEN + 25000, STEPS): e, E = geometry(P, a, C, ZI); m = np.abs(P["pos"].detach().numpy()[:, 0]) < 120; h = (P["pos"].detach().numpy()[:, 1] - S0(P["pos"].detach().numpy()[:, 0].astype(float)))[m]; log.append(dict(step=it, **e, centre_mean=float(h.mean()), centre_rms=float(np.sqrt((h ** 2).mean())), train=test(a, C, I), heldout=test(at, Ct, It))); print(f"degree {q} seed {seed} step {it:5d} depth error typical {e['median_depth']['mad']:.2f} mean depth {e['mean_depth']['mean']:+.2f} | splat centres mean {h.mean():+.2f} mm | PSNR train {log[-1]['train']:.2f} between {log[-1]['heldout']:.2f}  {time.time()-t0:.0f} s", flush=True)
        if it == FROZEN: early = {k: v.detach().tolist() for k, v in P.items()}
    json.dump(dict(degree=q, seed=seed, log=log, extent=extent, frozen=early, params={k: v.detach().tolist() for k, v in P.items()}), open(f"{H}/out/g4b_{q}_{seed}{tail}.json", "w"))
