#!/usr/bin/env python3
"""G14: the tests of the jar repeated with a second object, a painted bird without an axis of rotation (bird3d.py). Ninth addition to the plan: out/plan_3d.txt.
Same cameras, light, noise, learning rates and numbers of steps as for the jar. Usage: g14_bird.py photos <width> | learn <width> <distance> <degree> [steps] | hold <displacement> <degree> | read <name> | all        (environment as in g9_jar.py)
learn: splats with the true paint start on the true surface and learn everything -> out/g14_learn_<width>_<distance>_<degree>.json; hold: splats are held at a displacement along the normal, the colours and shapes learn -> out/g14_hold_<displacement>_<degree>.json
read:  stereo on the model's own renderings, as in g11_read.py -> out/g14_read_<name>.json"""
from train3d import *
from bird3d import Bird
O = f"{H}/out"; t0 = time.time()


class BirdViews(Views):
    def __init__(s, size=(200, 150), noise=0.01, seed=0):
        s.K, s.train = cameras(CAM, size); s.test = [i for i in range(len(s.K)) if i not in s.train]; f = f"{W3}/birds_{size[0]}.npz"; s.jar = Bird()
        if not os.path.exists(f): x = [s.jar.photo(k, over=4 if size[0] < 300 else 3) for k in s.K]; np.savez(f[:-4] + "_part.npz", I=np.stack([v[0] for v in x]), M=np.stack([v[1] for v in x]), Z=np.stack([v[2] for v in x])); os.replace(f[:-4] + "_part.npz", f)
        z = np.load(f); r = np.random.default_rng(seed); s.clean, s.M, s.Z = z["I"], z["M"], z["Z"]; s.I = torch.from_numpy((s.clean + noise * r.standard_normal(s.clean.shape) * (s.M[..., None] > 0)).astype(np.float32)); s.extent = 1.1 * float(np.linalg.norm([s.K[i].eye - np.mean([s.K[j].eye for j in s.train], 0) for i in s.train], axis=1).max())

    def seen(s, X, N, least=0.15):
        """Cosine between normal and ray for the training cameras that see the places X; 0: hidden."""
        E = np.array([s.K[i].eye for i in s.train]); v = E[:, None] - X; c = (v * N).sum(-1) / np.linalg.norm(v, axis=-1); free = np.stack([np.isinf(s.jar.scene.cast_rays(s.jar.T(np.concatenate([X + 0.3 * N, u / np.linalg.norm(u, axis=1)[:, None]], 1)))["t_hit"].numpy()) for u in v]); return np.where(free & (c > least), c, 0)


def begin(V, D=0.0, gap=3.0, degree=3, seed=0, opacity=0.9, paint=True):
    X, N, C = V.jar.places(gap, seed); m = (V.seen(X, N) > 0).sum(0) >= 4; X, N, C = X[m], N[m], C[m]; m = Splats(X + D * N, np.tile([0.6 * gap, 0.6 * gap, 0.4], (len(X), 1)), quat_to(N), opacity, np.clip(C, 0.05, 0.95) if paint else None, degree); m.a, m.l, m.d0 = X, N, np.full(len(X), D); return m


def weight(m, V): return torch.sigmoid(m.o).detach().numpy() * ((V.seen(m.a, m.l) > 0.2).mean(0) >= 0.4)


S_ = lambda h, w: dict(mean=float(np.average(h, weights=w)), absolute=float(np.average(np.abs(h), weights=w)), rms=float(np.sqrt(np.average(h ** 2, weights=w))))


def learn(size, gap, degree, steps=6000):
    V = BirdViews((size, size * 3 // 4)); m = begin(V, 0.0, gap, degree); R = dict(size=size, gap=gap, degree=degree, mm_per_pixel=609.0 / V.K[0].f, splats=len(m.x), path=[]); done = 0
    for k in [k for k in (100, 300, 1000, 3000, 6000) if k <= steps]: fit(m, V, k - done, seed=k); done = k; R["path"].append(dict(steps=k, before=S_(offsets(m, V), weight(m, V)), **measure(m, V, quick=True))); say(f"[bird {size} {gap} {degree} {round(time.time() - t0)}s]", R["path"][-1]); store(m, f"{W3}/bird_{size}_{gap:g}_{degree}.pt"); json.dump(R, open(f"{O}/g14_learn_{size}_{gap:g}_{degree}.json", "w"), indent=1)


def hold(D, degree, steps=3000):
    V = BirdViews(); m = begin(V, D, 3.0, degree, opacity=0.1, paint=False); fit(m, V, steps, seed=1, frozen=("x",)); R = dict(D=D, degree=degree, splats=len(m.x), before=S_(offsets(m, V), weight(m, V)), **measure(m, V)); store(m, f"{W3}/birdhold_{D:g}_{degree}.pt"); json.dump(R, open(f"{O}/g14_hold_{D:g}_{degree}.json", "w"), indent=1); say(R)


def reading(name):
    import g11_read as g
    V = BirdViews(); m = load(f"{W3}/{name}.pt"); w = weight(m, V); d, n, X, ok = g.read(m, V, "own"); h, a, b = offsets(m, V), offsets(m, V, X), offsets(m, V, X + n * d[:, None]); R = dict(model=name, before=S_(h, w), layer=S_(a, w), after=S_(b, w), median_error=measure(m, V)["error"], best_shift=min(float(np.average(np.abs(offsets(m, V, X + n * s)), weights=w)) for s in np.arange(-1, 5.01, 0.25))); np.savez_compressed(f"{W3}/read_{name}.npz", d=d, n=n, X=X, h=h, a=a, g=b, w=w); json.dump(R, open(f"{O}/g14_read_{name}.json", "w"), indent=1); say(R)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "photos": V = BirdViews((int(sys.argv[2]), int(sys.argv[2]) * 3 // 4)); say("photos", V.clean.shape, "share of the bird", float(V.M.mean()), round(time.time() - t0), "s")
    if c == "learn": learn(int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 6000)
    if c == "hold": hold(float(sys.argv[2]), int(sys.argv[3]))
    if c == "read": reading(sys.argv[2])
    sys.stdout.flush(); os._exit(0)
