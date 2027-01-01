#!/usr/bin/env python3
"""G9: the law, and the way from the paint back to the surface, on 3D Gaussian splats. Plan: out/plan_3d.txt.
Usage: g9_jar.py ceiling [width of the images]  |  g9_jar.py hold <case> <degree> <gloss>  |  g9_jar.py repair <case> <degree> <gloss>  |  g9_jar.py many <workers> law|repair|gloss        (environment: WORK3D, JAR_CACHE, DTU_CAMERAS = cameras.json of the archived run vp0)
ceiling: the image error that the best paint leaves on a displaced surface, without any splats: for 6,000 places of the surface, the colours that the photographs show there, and a least-squares fit of each degree -> out/g9/ceiling.json (images of 200 x 150 pixels), out/g9/ceiling_600.json (600 x 450)
hold:   splats stay on a given surface; colour, opacity and size learn for 15,000 steps -> out/g9/hold_<case>_<degree>_<gloss>.json and the model in WORK3D.
        Cases: d0, d1, d2, d4: the surface of the jar moved outwards by so many millimetres; in: 2 mm inwards; wave1, wave2: smooth waves with an error of 2 mm in the mean square
repair: continues from the same model in four ways: (on) everything learns for 3,000 steps, (reset) the colours lose their dependence on the view, then everything learns for 3,000 steps, (own) the displacement is read from the model alone and applied, and
        everything learns for the rest of the 3,000 steps, (photos) as own, but read from the photographs -> out/g9/repair_<case>_<degree>_<gloss>.json"""
from train3d import *
O = f"{H}/out/g9"; HOLD = 15000; REST = 3000; READ = 252; BLUR = (4.0,); MARKS = (1000, 3000, 6000, 10000, 15000); t0 = time.time(); log = lambda *a: say(f"[{' '.join(sys.argv[1:])} {round(time.time() - t0)}s]", *a)


def surface(case):
    """Displacement of the imposed surface as a function of the angle and the length along the profile."""
    if case[0] in "di": return lambda a, l: 0 * a + (-2.0 if case == "in" else float(case[1:]))
    r = np.random.default_rng(int(case[4:])); k = [(int(r.integers(1, 5)), r.uniform(0.02, 0.075), r.uniform(0, 6.28), r.uniform(0, 6.28), r.normal()) for _ in range(6)]; f = lambda a, l: sum(c * np.sin(m * a + p) * np.cos(w * l + q) for m, w, p, q, c in k); a, l = np.meshgrid(np.linspace(0, 6.28, 200), np.linspace(20, LEN - 20, 200)); s = 2.0 / np.sqrt((f(a, l) ** 2).mean()); return lambda a, l: s * f(a, l)


def seen(m, V):
    """Weight of every splat in the mean errors: its opacity, if at least 40% of the training cameras see its front (angle to the normal below 78 degrees)."""
    E = np.array([V.K[i].eye for i in V.train]); P, N = point(m.a, m.l); v = E[:, None] - P; f = ((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4; return torch.sigmoid(m.o).detach().numpy() * f


def state(m, V): w = seen(m, V); h = offsets(m, V); k = measure(m, V); k.update(offset=float(np.average(np.abs(h), weights=w)), mean=float(np.average(h, weights=w)), rms=float(np.sqrt(np.average(h ** 2, weights=w)))); return k


def hold(case, q, gloss=0.0):
    V = Views(gloss=gloss); m = start(V, surface(case), degree=q); R = dict(case=case, degree=q, gloss=gloss, splats=len(m.x), path=[]); done = 0
    for k in MARKS: fit(m, V, k - done, seed=k, frozen=("x", "quat")); done = k; R["path"].append(dict(steps=k, **measure(m, V, quick=True))); log(R["path"][-1])
    R["end"] = state(m, V); store(m, f"{W3}/hold_{case}_{q}_{gloss:g}.pt"); json.dump(R, open(f"{O}/hold_{case}_{q}_{gloss:g}.json", "w"), indent=1); log("DONE", R["end"])


def ceiling(width=200, n=6000, degrees=(0, 1, 2, 3)):
    """The best image that any paint of a degree can give on the displaced surface. Every place is weighted with the number of pixels that it covers in a camera; places at the rim of the jar, where a pixel also shows the background, are left out."""
    import cv2
    V = Views(size=(width, 3 * width // 4)); K = [V.K[i] for i in V.train]; r = np.random.default_rng(3); out = []
    for D in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        a, l = surface_points(1.5, 5); j = r.choice(len(a), n, replace=False); a, l = a[j], l[j]; X, N = point(a, l, 0 * a + D); N = point(a, l)[1]; J = Jar(D=(lambda a, l: 0 * a + D)) if D else V.jar; W_, C = np.zeros((len(K), n)), np.zeros((len(K), n, 3)); U = np.zeros((len(K), n, 3))
        for k, (c, i) in enumerate(zip(K, V.train)):
            v = X - c.eye; d = np.linalg.norm(v, axis=1); cs = -(v * N).sum(1) / d; t = J.scene.cast_rays(J.T(np.concatenate([np.broadcast_to(c.eye, X.shape), v], 1)))["t_hit"].numpy(); q = v @ c.R.T; u = np.stack([c.f * q[:, 0] / q[:, 2] + c.cx - 0.5, c.f * q[:, 1] / q[:, 2] + c.cy - 0.5], 1).astype(np.float32); I = cv2.remap(V.clean[i], u[:, :1], u[:, 1:], cv2.INTER_LINEAR)[:, 0]; M = cv2.remap(cv2.erode(V.M[i], np.ones((3, 3))), u[:, :1], u[:, 1:], cv2.INTER_LINEAR)[:, 0]
            W_[k] = np.where((t > 1 - 1.5 / d) & (cs > 0.1) & (M > 0.999), cs / d ** 2, 0); C[k] = I; U[k] = v / d[:, None]
        use = (W_ > 0).sum(0) >= 17; B = harmonics(torch.from_numpy(U.reshape(-1, 3)), 3).numpy().reshape(len(K), n, 16); R = {}
        for q in degrees:
            m = (q + 1) ** 2; A = B[:, use, :m].transpose(1, 0, 2); w = W_[:, use].T; y = C[:, use].transpose(1, 0, 2); G = np.einsum("nki,nk,nkj->nij", A, w, A) + 1e-12 * np.eye(m) * w.sum(1)[:, None, None]; x = np.linalg.solve(G, np.einsum("nki,nk,nkc->nic", A, w, y)); e = ((A @ x - y) ** 2).mean(-1); R[q] = float(np.sqrt((e * w).sum() / w.sum()))
        out.append(dict(D=D, places=int(use.sum()), cameras=float((W_[:, use] > 0).sum(0).mean()), error=R)); log(D, int(use.sum()), {q: round(-20 * np.log10(max(v, 1e-9)), 2) for q, v in R.items()})
    json.dump(out, open(f"{O}/ceiling{'' if width == 200 else f'_{width}'}.json", "w"), indent=1)


def repair(case, q, gloss=0.0):
    first = f"{W3}/hold_{case}_{q}_{gloss:g}.pt"; os.path.exists(first) or hold(case, q, gloss); V = Views(gloss=gloss); m = load(first); R = dict(case=case, degree=q, gloss=gloss, splats=len(m.x), hold=state(m, V)); w = seen(m, V); h = offsets(m, V)
    for way in ("on", "reset", "own", "photos"):
        m = load(first); rest = REST
        if way == "reset": c = mean_colours(m, V, normals(m, V)); m.c0.data = (c - 0.5) / 0.28209479177387814; m.c1.data[:] = 0
        elif way != "on":
            path = []; d, n, c = transfer(m, V, steps=READ, target=way, blur=BLUR, trace=lambda it, d: path.append((it, float(np.average(np.abs(h + d), weights=w))))); m.x.data += torch.from_numpy((n * d[:, None]).astype(np.float32)); m.c0.data = (c - 0.5) / 0.28209479177387814; m.c1.data[:] = 0; rest = REST - READ; use = w > 0.1
            R[way + "_read"] = dict(mean_read=float(np.average(d, weights=w)), mean_true=float(np.average(-h, weights=w)), before=float(np.average(np.abs(h), weights=w)), after=float(np.average(np.abs(h + d), weights=w)), correlation=float(np.corrcoef(d[use], -h[use])[0, 1]) if h[use].std() > 0.05 else None, path=path); log(way, R[way + "_read"]); np.savez_compressed(f"{W3}/read_{case}_{q}_{gloss:g}_{way}.npz", d=d, h=h, w=w, a=m.a, l=m.l)
        fit(m, V, rest, seed=1); R[way] = state(m, V); store(m, f"{W3}/end_{case}_{q}_{gloss:g}_{way}.pt"); log(way, R[way])
    json.dump(R, open(f"{O}/repair_{case}_{q}_{gloss:g}.json", "w"), indent=1); log("DONE")


def many(workers, what):
    import multiprocessing as mp
    Q = dict(law=[("hold", c, q) for c in ("d2", "d0", "d4", "d1") for q in (3, 0, 1)], repair=[("repair", c, 3) for c in ("d2", "wave1", "in", "wave2", "d0")] + [("repair", c, q) for c in ("d2", "wave1") for q in (1, 0)], gloss=[("repair", c, 3, 1.0) for c in ("d0", "d2", "wave1")])[what]; Q = [j for j in Q if not os.path.exists(f"{O}/{j[0]}_{j[1]}_{j[2]}_{(j + (0.0,))[3]:g}.json")]; Views(gloss=1.0 if what == "gloss" else 0.0); ctx = mp.get_context("fork"); k = ctx.Value("i", 0)

    def work():
        while True:
            with k.get_lock(): i = k.value; k.value += 1
            if i >= len(Q): sys.stdout.flush(); os._exit(0)
            sys.argv[1:] = list(map(str, Q[i])); globals()[Q[i][0]](*Q[i][1:])
    P = [ctx.Process(target=work) for _ in range(workers)]; [p.start() for p in P]; [p.join() for p in P]; log("ALL DONE", what)


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); c = sys.argv[1]
    if c == "many": many(int(sys.argv[2]), sys.argv[3])
    elif c == "ceiling": ceiling(*map(int, sys.argv[2:3]))
    else: globals()[c](sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
    sys.stdout.flush(); os._exit(0)
