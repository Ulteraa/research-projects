#!/usr/bin/env python3
"""G10: why a layer of splats that reproduces the photographs best lies below the surface. Addition to the plan: out/plan_3d.txt.
Splats are blended from near to far. Where the splats of one layer overlap, those whose centres are nearer to the camera cover the others, so that every ray shows paint from centres that lie towards the camera, by a mean length `shift` along the surface.
This looks like a layer that lies further outside. Usage: g10_sink.py theory | test | lift | cause | learn <image width> <distance> <degree> [steps] | inner sorted|average | all        (environment as in g9_jar.py)
theory: shift of a layer of equal round splats by direct blending on a plane; for every place of the jar the displacement that balances it best for the cameras that see the place -> out/g10_theory.json
test:   splats with the true paint lie exactly on the surface of the jar; the smooth displacement and the colours are fitted to the photographs (as `photos` in G9) for several sizes and opacities of the splats, with the blur of the renderer (0.3 squared pixels) and almost without it -> out/g10_test.json
lift:   for the finished models of G9 the sink is calculated from the model and its cameras alone and taken away -> out/g10_lift.json
cause:  the test again with blending in no order, with an opacity that pays for the blur, with the inner pixels only and with images of twice the size -> out/g10_cause.json
learn:  splats start on the true surface and learn everything -> out/g10_learn_<width>_<distance>_<degree>.json
inner:  the same with the inner pixels only, in the usual order or in none -> out/g10_inner_<blend>_<distance>_<degree>.json"""
from train3d import *
from splat3d import Blend
O = f"{H}/out"; SIZES = (1.5, 2.0, 3.0, 4.5, 6.0); OPACITIES = (0.3, 0.6, 0.9, 0.99); READ = 252; t0 = time.time()


def shift(gap, opacity, rel=0.6, low=0.0, angle=0.0, n=4000, seed=0, mip=False):
    """Mean distance along the surface, towards the camera, between the point that a ray meets and the centres whose colour it shows; share of the light that the layer stops. low: blur of the ellipses in the image in mm (sd), angle: between ray and normal; mip: the opacity falls in the proportion in which the blur widens the ellipse."""
    r = np.random.default_rng(seed); s = rel * gap; m = int(np.ceil(6 * s / gap)) + 2; i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1)); G = np.stack([i.ravel(), j.ravel()], 1) * gap; out, w0 = 0.0, 0.0; c = np.cos(angle)
    for _ in range(n):
        f = r.uniform(0, 2 * np.pi); R = np.array([[np.cos(f), -np.sin(f)], [np.sin(f), np.cos(f)]]); P = (G + r.uniform(-0.5, 0.5, 2) * gap + r.normal(size=G.shape) * 0.15 * gap) @ R.T          # the camera stands on the side of positive x
        a, b = s * s + (low / c) ** 2, s * s + low ** 2; h = P[:, 0] ** 2 / a + P[:, 1] ** 2 / b; A = np.minimum(opacity * (s * s / np.sqrt(a * b) if mip else 1) * np.exp(-0.5 * h), 0.99); A[A < 1 / 255] = 0; k = np.argsort(-P[:, 0]); A, x = A[k], P[k, 0]; w = A * np.cumprod(np.r_[1, 1 - A[:-1]]); out += (w * x).sum(); w0 += w.sum()
    return out / w0, w0 / n


def balance(V, r, n=4000, seed=3):
    """For places of the jar: the displacement along the normal that balances the shifts of all cameras best when the paint does not depend on the view. r: shift as a function of the angle. Errors are counted in the image: a length on the surface
    appears shorter by the cosine, and an area covers fewer pixels by the cosine, so that the squares get the weight cos^3. Returns the displacements, the part of the squared shift that they remove, and the weights."""
    a, l = surface_points(1.5, 5); g = np.random.default_rng(seed); j = g.choice(len(a), n, replace=False); X, N = point(a[j], l[j]); K = [V.K[i] for i in V.train]; U = np.stack([(k.eye - X) / np.linalg.norm(k.eye - X, axis=1)[:, None] for k in K]); c = (U * N).sum(-1)
    free = np.stack([V.jar.scene.cast_rays(V.jar.T(np.concatenate([X + 0.3 * N, u], 1)))["t_hit"].numpy() for u in U]); M = np.isinf(free) & (c > 0.1); W = np.where(M, np.clip(c, 0.1, 1) ** 3, 0); P = (U - c[..., None] * N) / np.maximum(c, 0.1)[..., None]; T = P / np.linalg.norm(P, axis=-1, keepdims=True).clip(1e-9); use = M.sum(0) >= 17          # slope of the ray, and its direction along the surface
    T = T * r(np.arccos(np.clip(c, 0.1, 1)))[..., None]; m = lambda x: (W[..., None] * x).sum(0) / W.sum(0).clip(1e-9)[:, None]; s = lambda x: (W * x).sum(0) / W.sum(0).clip(1e-9); p, t = P - m(P), T - m(T); A, B, C = s((p * p).sum(-1)), s((p * t).sum(-1)), s((t * t).sum(-1)); return (-B / A.clip(1e-9))[use], (B ** 2 / (A * C).clip(1e-12))[use], W.sum(0)[use]


def theory():
    V = Views(); mm = 609.0 / V.K[0].f; G = np.radians([0, 25, 45, 60, 70, 78, 84]); R = dict(mm_per_pixel=mm, angles=np.degrees(G).round().tolist(), rows=[])
    for g, o in [(g, 0.9) for g in SIZES] + [(3.0, o) for o in OPACITIES if o != 0.9]:
        y = [shift(g, o, low=np.sqrt(LOW) * mm, angle=t, n=1500)[0] for t in G]; D, part, w = balance(V, lambda t: np.interp(t, G, y)); y0, stop = shift(g, o); D0 = balance(V, lambda t: 0 * t + y0)[0]
        ym = [shift(g, o, low=np.sqrt(LOW) * mm, angle=t, n=1500, mip=True)[0] for t in G]; Dm = balance(V, lambda t: np.interp(t, G, ym))[0]
        R["rows"].append(dict(gap=g, sd=0.6 * g, opacity=o, shift=y, shift_sharp=y0, stops=stop, sink=float(np.average(D, weights=w)), quartiles=np.percentile(D, [25, 50, 75]).tolist(), removed=float(np.average(part, weights=w)), sink_sharp=float(np.average(D0, weights=w)), sink_mip=float(np.average(Dm, weights=w)))); say({k: np.round(v, 2).tolist() for k, v in R["rows"][-1].items()})
    json.dump(R, open(f"{O}/g10_theory.json", "w"), indent=1)


def one(job):
    import splat3d
    g, o, low, blend, inside, size = (tuple(job) + ("sorted", 0, 200))[:6] if len(job) < 6 else job; splat3d.LOW = low; V = Views(size=(size, size * 3 // 4)); m = start(V, lambda a, l: 0 * a, gap=g, degree=0, grey=False, opacity=o); E = np.array([V.K[i].eye for i in V.train]); P, N = point(m.a, m.l); v = E[:, None] - P; w = (((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4).astype(float); k0 = measure(m, V, quick=True); path = []
    d, n, c = transfer(m, V, steps=READ, target="photos", blur=(4.0,), blend=blend, inside=inside, trace=lambda it, d: path.append((it, float(np.average(d, weights=w))))); m.x.data += torch.from_numpy((n * d[:, None]).astype(np.float32)); m.c0.data = (c - 0.5) / 0.28209479177387814; h = offsets(m, V)
    R = dict(gap=g, sd=0.6 * g, opacity=o, blur=low, blend=blend, inside=inside, size=size, splats=len(m.x), before=k0, after=measure(m, V, quick=True), mean=float(np.average(h, weights=w)), quartiles=np.percentile(h[w > 0], [25, 50, 75]).tolist(), path=path); say(f"[{round(time.time() - t0)}s]", R); return R


def test():
    import multiprocessing as mp
    jobs = [(g, 0.9, LOW) for g in SIZES] + [(3.0, o, LOW) for o in OPACITIES if o != 0.9] + [(g, 0.9, 0.01) for g in SIZES]; Views()
    with mp.get_context("fork").Pool(2) as p: R = p.map(one, jobs, chunksize=1)
    json.dump(R, open(f"{O}/g10_test.json", "w"), indent=1)


def cause():
    """Same test with the cause changed: blending in no order, opacity that pays for the blur, only the inner pixels, and images of twice the size."""
    import multiprocessing as mp
    jobs = [(g, 0.9, LOW, "average", 0, 200) for g in SIZES] + [(g, 0.9, LOW, "mip", 0, 200) for g in SIZES] + [(g, 0.9, LOW, "sorted", 9, 200) for g in (1.5, 3.0, 6.0)] + [(g, 0.9, 0.01, "sorted", 9, 200) for g in (1.5, 3.0, 6.0)] + [(g, 0.9, LOW, "average", 9, 200) for g in (1.5, 3.0, 6.0)] + [(1.5, 0.9, LOW, "sorted", 0, 400), (3.0, 0.9, LOW, "sorted", 0, 400)]; Views(); Views(size=(400, 300))
    with mp.get_context("fork").Pool(2) as p: R = p.map(one, jobs, chunksize=1)
    json.dump(R, open(f"{O}/g10_cause.json", "w"), indent=1)


def learn(size, gap, degree, steps=3000):
    """Splats with the true paint start exactly on the true surface; then everything learns with the usual rates. How deep do they sink, and what does the calculation from the finished model say?"""
    V = Views(size=(size, size * 3 // 4)); m = start(V, lambda a, l: 0 * a, gap=gap, degree=degree, grey=False, opacity=0.9); E = np.array([V.K[i].eye for i in V.train]); R = dict(size=size, gap=gap, degree=degree, mm_per_pixel=609.0 / V.K[0].f, splats=len(m.x), path=[]); done = 0
    for k in [k for k in (100, 300, 1000, 3000, 6000, 10000) if k <= steps]:
        fit(m, V, k - done, seed=k); done = k; P, N = point(m.a, m.l); v = E[:, None] - P; w = torch.sigmoid(m.o).detach().numpy() * (((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4); h = offsets(m, V); d, n, _ = sink_of(m, V, reach=15.0 * 200 / size); g = offsets(m, V, m.x.detach().numpy() - n * d[:, None]); s = lambda h: dict(mean=float(np.average(h, weights=w)), absolute=float(np.average(np.abs(h), weights=w)), rms=float(np.sqrt(np.average(h ** 2, weights=w))))
        R["path"].append(dict(steps=k, sink=float(np.average(d, weights=w)), before=s(h), after=s(g), **measure(m, V, quick=True))); say(f"[learn {size} {gap} {degree} {round(time.time() - t0)}s]", R["path"][-1])
    store(m, f"{W3}/learn_{size}_{gap:g}_{degree}.pt"); json.dump(R, open(f"{O}/g10_learn_{size}_{gap:g}_{degree}.json", "w"), indent=1); say("DONE")


def inner(blend, gap=3.0, degree=0, steps=3000, inside=9):
    """As learn, but only the pixels count that lie at least `inside` pixels from the outline of the jar, and the splats of a layer are blended in the usual order (sorted) or averaged with their weights in no order (average)."""
    import cv2, splat3d
    V = Views(); m = start(V, lambda a, l: 0 * a, gap=gap, degree=degree, grey=False, opacity=0.9); E = np.array([V.K[i].eye for i in V.train]); M = {i: torch.from_numpy(cv2.erode((V.M[i] > 0.999).astype(np.uint8), np.ones((2 * inside + 1,) * 2, np.uint8)).astype(np.float32))[..., None] for i in V.train}; o = Adam([g for g in m.groups(0.1 * V.extent) if m.on or g["name"] != "c1"]); r = np.random.default_rng(1000); order = []; R = dict(blend=blend, gap=gap, degree=degree, inside=inside, path=[]); one_ = torch.ones(len(m.x), 1)
    for it in range(1, steps + 1):
        if it % 100 == 1: n = torch.from_numpy(normals(m, V).astype(np.float32))
        if not order: order = list(r.permutation(V.train))
        i = order.pop(); c = V.K[i]; uv, S, z = m.project(c); col, op = m.colour(c), torch.sigmoid(m.o)
        if blend == "average": f = (((c.et - m.x.detach()) * n).sum(1) > 0).float(); cut = splat3d.CUT; splat3d.CUT = 1e-6; I = Blend.apply(uv, S, op * f * 2e-4, torch.cat([col, one_], 1), z, (c.w, c.h), (0, 0, 0, 0), 0.5, {}); splat3d.CUT = cut; I = I[..., :3] / I[..., 3:].clamp_min(1e-9)
        else: I = Blend.apply(uv, S, op, col, z, (c.w, c.h), (1, 1, 1), 0.5, {})
        loss = ((I - V.I[i]).abs() * M[i]).sum() / (3 * M[i].sum())
        for p in m.parameters(): p.grad = None
        loss.backward()
        for p in m.parameters(): p.grad = torch.zeros_like(p) if p.grad is None else p.grad
        o.step()
        if it in (100, 300, 1000, 3000, steps):
            P, N = point(m.a, m.l); v = E[:, None] - P; w = torch.sigmoid(m.o).detach().numpy() * (((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4); h = offsets(m, V); d, _, _ = sink_of(m, V); s = lambda h: dict(mean=float(np.average(h, weights=w)), absolute=float(np.average(np.abs(h), weights=w)), rms=float(np.sqrt(np.average(h ** 2, weights=w))))
            R["path"].append(dict(steps=it, loss=float(loss), sink=float(np.average(d, weights=w)), before=s(h))); say(f"[inner {blend} {round(time.time() - t0)}s]", R["path"][-1])
    store(m, f"{W3}/inner_{blend}_{gap:g}_{degree}.pt"); json.dump(R, open(f"{O}/g10_inner_{blend}_{gap:g}_{degree}.json", "w"), indent=1); say("DONE")


def sink_of(m, V, smooth=10.0, reach=15.0):
    """Sink of a finished model from the model and its cameras alone: displacement along its own normals for every splat (negative: the layer lies too deep), and the number of cameras used."""
    from scipy.spatial import cKDTree
    from splat3d import Blend, rotation
    n = normals(m, V); x = m.x.detach(); X = x.numpy().astype(float); R_, P_, W_ = [], [], []; mid = x.mean(0)
    for i in V.train:
        c = V.K[i]; p = (x - c.et) @ c.Rt.T; z = p[:, 2].clamp_min(1e-3); uv = torch.stack([c.f * p[:, 0] / z + c.cx, c.f * p[:, 1] / z + c.cy], 1); O_ = torch.zeros_like(z); J = torch.stack([c.f / z, O_, -c.f * p[:, 0] / z ** 2, O_, c.f / z, -c.f * p[:, 1] / z ** 2], 1).view(-1, 2, 3); A = J @ c.Rt @ (rotation(m.quat.detach()) * m.size.detach().exp()[:, None])
        a, b, e = (A[:, 0] ** 2).sum(1) + LOW, (A[:, 0] * A[:, 1]).sum(1), (A[:, 1] ** 2).sum(1) + LOW; k = a * e - b * b; keep = {}; I = Blend.apply(uv, torch.stack([e / k, -b / k, a / k], 1), torch.sigmoid(m.o.detach()), x - mid, z, (c.w, c.h), (0, 0, 0), 0.5, keep).numpy(); T = np.asarray(keep["passes"]); u = uv.numpy()
        s = np.round(u - 0.5).astype(int); ok = (s[:, 0] >= 0) & (s[:, 0] < c.w) & (s[:, 1] >= 0) & (s[:, 1] < c.h) & (z.numpy() > 1); q = np.zeros((len(X), 3)); g = np.zeros(len(X)); q[ok] = I[s[ok, 1], s[ok, 0]]; g[ok] = 1 - T[s[ok, 1], s[ok, 0]]
        d = np.zeros((len(X), 3)); ray = np.stack([(s[:, 0] + 0.5 - c.cx) / c.f, (s[:, 1] + 0.5 - c.cy) / c.f, np.ones(len(X))], 1) @ c.R; t = ((X - c.eye) * n).sum(1) / np.where(np.abs((ray * n).sum(1)) < 1e-9, 1e-9, (ray * n).sum(1)); hit = c.eye + ray * t[:, None]          # where the ray of the pixel meets the layer
        v = c.eye - X; v /= np.linalg.norm(v, axis=1)[:, None]; cs = (v * n).sum(1); d = q / np.maximum(g, 1e-6)[:, None] + mid.numpy() - hit; r = d - (d * n).sum(1)[:, None] * n; use = ok & (cs > 0.1) & (g > 0.8) & (np.linalg.norm(d, axis=1) < reach)
        R_.append(r); P_.append((v - cs[:, None] * n) / np.maximum(cs, 0.1)[:, None]); W_.append(np.where(use, np.clip(cs, 0, 1) ** 3, 0))
    R_, P_, W_ = np.stack(R_), np.stack(P_), np.stack(W_); w = W_.sum(0).clip(1e-9); m0 = lambda y: (W_[..., None] * y).sum(0) / w[:, None]; r, p = R_ - m0(R_), P_ - m0(P_); A, B = (W_ * (p * p).sum(-1)).sum(0), (W_ * (p * r).sum(-1)).sum(0); o = torch.sigmoid(m.o.detach()).numpy()
    D, j = cKDTree(X).query(X, 48); k = np.exp(-0.5 * (D / (smooth / 2)) ** 2) * (n[:, None] * n[j]).sum(-1).clip(0) * o[j]; return -(k * B[j]).sum(1) / (k * A[j]).sum(1).clip(1e-9), n, (W_ > 0).sum(0)


def lift():
    import glob
    V = Views(); out = []
    for f in sorted(glob.glob(f"{W3}/end_*.pt")):
        m = load(f); w = np.zeros(1); E = np.array([V.K[i].eye for i in V.train]); P, N = point(m.a, m.l); v = E[:, None] - P; w = torch.sigmoid(m.o).detach().numpy() * (((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4); h = offsets(m, V); d, n, k = sink_of(m, V)
        y = m.x.detach().numpy() - n * d[:, None]; g = offsets(m, V, y); s = lambda h: dict(mean=float(np.average(h, weights=w)), absolute=float(np.average(np.abs(h), weights=w)), rms=float(np.sqrt(np.average(h ** 2, weights=w)))); out.append(dict(model=f.rsplit("/", 1)[1][4:-3], sink=float(np.average(d, weights=w)), before=s(h), after=s(g))); say(out[-1]["model"], {a: {b: round(c, 2) for b, c in z.items()} if isinstance(z, dict) else round(z, 2) for a, z in out[-1].items() if a != "model"})
    json.dump(out, open(f"{O}/g10_lift.json", "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("theory", "all"): theory()
    if c in ("test", "all"): test()
    if c in ("lift", "all"): lift()
    if c in ("cause", "all"): cause()
    if c == "inner": inner(sys.argv[2])
    if c == "learn": learn(int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 3000)
    sys.stdout.flush(); os._exit(0)
