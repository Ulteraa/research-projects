#!/usr/bin/env python3
"""G13: what a wrong optical centre does to the images and to the surface. Eighth addition to the plan: out/plan_3d.txt.
In the calibration of DTU the optical centre lies at the pixel (823.2, 619.1) of 1600 x 1200, and not in the middle of the image. Programs that read only the field of view assume the middle. Here the photographs of the jar are made with the real centre, and splats are trained with cameras that know it (right) or assume the middle (middle).
The views that are held out are those of the study (images 0, 8, ..., 48). The camera file lists them first, so they are chosen by their names and not by their places in the file.
Usage: g13_centre.py theory | train <right|middle> <degree> [width] [steps] | views <results/raw>        (environment as in g9_jar.py)
theory: for places of the jar, the place that fits the images of all cameras that see it best, without any training -> out/g13_theory.json
train:  splats with the true paint start on the true surface and learn everything -> out/g13_<way>_<degree>_<width>.json
views:  the shift of every held-out view that the calculation gives, against the recorded PSNR of this view inside the object -> out/g13_views.json"""
import copy
import cv2
from train3d import *
from scipy.spatial import cKDTree
O = f"{H}/out"; t0 = time.time(); CENTRE = (823.205, 619.071)          # DTU calibration, pixels of a 1600 x 1200 image
NAMES = [int(x["img_name"]) for x in json.load(open(CAM))]


def moved(K):
    """The same cameras with the optical centre of the DTU calibration."""
    out = []
    for k in K: c = copy.copy(k); c.cx, c.cy = CENTRE[0] * k.w / 1600, CENTRE[1] * k.h / 1200; c.sync(); out.append(c)
    return out


class Shifted(Views):
    """Photographs with the real optical centre. s.K: the cameras that the training uses; s.true: the cameras that took the photographs."""
    def __init__(s, way="middle", size=(200, 150), noise=0.01, seed=0):
        Views.__init__(s, size=size); s.assumed = s.K; s.true = moved(s.K); f = f"{W3}/centre_{size[0]}.npz"
        if not os.path.exists(f): x = [s.jar.photo(k) for k in s.true]; np.savez(f, I=np.stack([v[0] for v in x]), M=np.stack([v[1] for v in x]), Z=np.stack([v[2] for v in x]))
        z = np.load(f); r = np.random.default_rng(seed); s.clean, s.M, s.Z = z["I"], z["M"], z["Z"]; s.I = torch.from_numpy((s.clean + noise * r.standard_normal(s.clean.shape) * (s.M[..., None] > 0)).astype(np.float32)); s.K = s.true if way == "right" else s.assumed
        s.test = [NAMES.index(n) for n in range(0, 49, 8)]; s.train = [i for i in range(49) if i not in s.test]; s.extent = 1.1 * float(np.linalg.norm([s.K[i].eye - np.mean([s.K[j].eye for j in s.train], 0) for i in s.train], axis=1).max())


def best_move(P, jar, rounds=25):
    """The one move of all points P after which they lie nearest to the true surface (sum of the distances, by weighted least squares along the normals)."""
    t = np.zeros(3)
    for _ in range(rounds):
        q = jar.scene.compute_closest_points(jar.T(P + t)); n = q["primitive_normals"].numpy().astype(float); e = ((P + t - q["points"].numpy()) * n).sum(1); g = np.abs(e) < 8; w = 1 / np.maximum(np.abs(e[g]), 0.3); A = (n[g] * w[:, None]).T @ n[g]; t = t - np.linalg.solve(A, (n[g] * w[:, None]).T @ e[g])
    return t


def best_point(X, seen, A, B, steps=4):
    """For every point X: the place that the cameras B see best at the pixels where the cameras A see X (least squares in pixels). seen: cameras x points. Returns the places and the error that is left in pixels."""
    Y = X.copy(); uv = np.stack([project(a, X) for a in A])
    for _ in range(steps):
        N = np.zeros((len(X), 3, 3)); g = np.zeros((len(X), 3))
        for b, u, w in zip(B, uv, seen):
            p = (Y - b.eye) @ b.R.T; z = p[:, 2:]; e = b.f * p[:, :2] / z + (b.cx, b.cy) - u; J = b.f / z[..., None] * (b.R[None, :2] - (p[:, :2] / z)[..., None] * b.R[None, 2:]); N += w[:, None, None] * np.einsum("nki,nkj->nij", J, J); g += w[:, None] * np.einsum("nki,nk->ni", J, e)
        Y -= np.linalg.solve(N + 1e-9 * np.eye(3), g[..., None])[..., 0]
    e = np.stack([((project(b, Y) - u) ** 2).sum(1) for b, u in zip(B, uv)]); return Y, np.sqrt((seen * e).sum(0) / seen.sum(0))


def project(c, X): p = (X - c.eye) @ c.R.T; return c.f * p[:, :2] / p[:, 2:] + (c.cx, c.cy)


def theory(n=4000):
    V = Shifted(size=(200, 150)); a, l = surface_points(1.5, 5); j = np.random.default_rng(3).choice(len(a), n, replace=False); X, N = point(a[j], l[j]); k = 4.0          # pixels of an 800 x 600 image
    def weights(T): K = [V.assumed[i] for i in T]; U = np.stack([(c.eye - X) / np.linalg.norm(c.eye - X, axis=1)[:, None] for c in K]); c = (U * N).sum(-1); free = np.stack([np.isinf(V.jar.scene.cast_rays(V.jar.T(np.concatenate([X + 0.3 * N, u], 1)))["t_hit"].numpy()) for u in U]); return np.where(free & (c > 0.1), c, 0)
    W = weights(V.train); ok = (W > 0).sum(0) >= 4; Y, left = best_point(X, W, [V.true[i] for i in V.train], [V.assumed[i] for i in V.train]); D = Y - X; h = (D * N).sum(1); q = V.jar.scene.compute_distance(V.jar.T(Y)).numpy(); R = dict(shift_px=[CENTRE[0] - 800, CENTRE[1] - 600], mm_on_the_object=float(np.hypot(CENTRE[0] - 800, CENTRE[1] - 600) * 609.0 / (V.K[0].f * 8)), places=int(ok.sum()), displacement=float(np.linalg.norm(D[ok], axis=1).mean()), along_normal=float(h[ok].mean()), normal_quartiles=np.percentile(h[ok], [25, 50, 75]).tolist(), distance_to_surface=float(q[ok].mean()), left_px_800=float(np.sqrt((left[ok] ** 2).mean()) * k), views={}, local={}, angle={})
    t = best_move(Y[ok], V.jar); R["common_move"] = dict(vector=(-t).tolist(), length=float(np.linalg.norm(t)), distance_to_surface_without_it=float(V.jar.scene.compute_distance(V.jar.T(Y[ok] + t)).numpy().mean())); z = np.mean([c.R[2] for c in V.K], 0); z /= np.linalg.norm(z)
    for i in V.test: w = weights([i])[0] > 0; s = (project(V.assumed[i], Y) - project(V.true[i], X))[w & ok] * k; R["views"][NAMES[i]] = s.mean(0).tolist(); R["local"][NAMES[i]] = float(np.sqrt((s ** 2).sum(1).mean())); R["angle"][NAMES[i]] = float(np.degrees(np.arccos(V.K[i].R[2] @ z)))
    say(json.dumps(R, indent=1)); json.dump(R, open(f"{O}/g13_theory.json", "w"), indent=1)


def shift_of(A, B, M):
    """Shift of the image B against the image A inside the mask M, in pixels (enhanced correlation)."""
    g = lambda I: cv2.cvtColor(np.clip(I, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY); T = np.eye(2, 3, dtype=np.float32); M = cv2.erode(M.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
    try: _, T = cv2.findTransformECC(g(A), g(B), T, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), M, 5)
    except cv2.error: return [float("nan")] * 2
    return T[:, 2].tolist()


def judge(m, V, limit=20.0):
    """Images and surface of a model as the program sees them: PSNR inside the object for training and test views; points of the median depth of the training views against the true surface, as in the DTU evaluation (distances above 20 mm are left out)."""
    with torch.no_grad():
        I = {i: (lambda r: (r[0].numpy(), np.asarray(r[1]["depth"])))(m(V.K[i])) for i in range(len(V.K))}; f = lambda T: [psnr(I[i][0], V.clean[i], V.M[i] > 0.5) for i in T]; P = []
        for i in V.train: z = I[i][1]; ok = (z > 0) & (V.M[i] > 0.5); P.append(V.K[i].eye + V.K[i].rays()[ok] * z[ok][:, None])
    P = np.concatenate(P); d = V.jar.scene.compute_distance(V.jar.T(P)).numpy(); a, l = surface_points(2.0, 9, V.assumed, V.train, least=8); X, _ = point(a, l); c = cKDTree(P[::3]).query(X)[0]; mean = lambda v: float(v[v < limit].mean()); acc, comp = mean(d), mean(c); k = 800 / V.K[0].w
    t = best_move(P[::7], V.jar); d1, c1 = V.jar.scene.compute_distance(V.jar.T(P + t)).numpy(), cKDTree(P[::3] + t).query(X)[0]; aligned = dict(move=(-t).tolist(), length=float(np.linalg.norm(t)), accuracy=mean(d1), completeness=mean(c1), chamfer=(mean(d1) + mean(c1)) / 2)
    return dict(aligned=aligned, train=float(np.mean(f(V.train))), test=float(np.mean(f(V.test))), per_test=dict(zip([NAMES[i] for i in V.test], f(V.test))), accuracy=acc, completeness=comp, chamfer=(acc + comp) / 2, median=float(np.median(d)), shift_800={NAMES[i]: [k * s for s in shift_of(V.clean[i], I[i][0], V.M[i] > 0.5)] for i in V.test})


def train(way, degree, size=200, steps=6000):
    V = Shifted(way, size=(size, size * 3 // 4)); m = start(V, lambda a, l: 0 * a, gap=3.0, degree=degree, grey=False, opacity=0.1); R = dict(way=way, degree=degree, size=size, splats=len(m.x), path=[]); done = 0
    for k in [k for k in (300, 1000, 3000, 6000, 12000, 20000) if k <= steps]: fit(m, V, k - done, seed=k); done = k; R["path"].append(dict(steps=k, **judge(m, V))); say(f"[{way} {degree} {size} {round(time.time() - t0)}s]", {a: (round(b, 2) if isinstance(b, float) else b) for a, b in R["path"][-1].items() if a not in ("per_test", "shift_800", "aligned")}, "| after the best move of", round(R["path"][-1]["aligned"]["length"], 1), "mm:", round(R["path"][-1]["aligned"]["chamfer"], 2), "shift in view 0 and 24:", [np.round(R["path"][-1]["shift_800"][i], 1).tolist() for i in (0, 24)]); store(m, f"{W3}/centre_{way}_{degree}_{size}" + (f"_{k}" if k > 6000 else "") + ".pt"); json.dump(R, open(f"{O}/g13_{way}_{degree}_{size}.json", "w"), indent=1)
    say("DONE")


def views(raw):
    """Rank correlation, over the seven held-out views, between the shift that the calculation gives and the recorded PSNR inside the object; p: share of all orders that are at least as far from zero."""
    from itertools import permutations
    T = json.load(open(f"{O}/g13_theory.json")); N = [str(n) for n in range(0, 49, 8)]; L = np.array([np.hypot(*T["views"][n]) for n in N]); Q = np.array([T["local"][n] for n in N]); rank = lambda v: np.argsort(np.argsort(v)).astype(float); rho = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1]); allp = np.array(list(permutations(range(7)))); R = dict(views=[int(n) for n in N], shift_px_800=L.tolist(), local_shift_px_800=Q.tolist(), systems={})
    def fg(f):
        v = json.load(open(f"{raw}/{f}"))["per_view"]
        return np.array([v[f"{int(n):06d}"] for n in N] if isinstance(v, dict) else [next(x for x in v if x.get("mask", x.get("name")) == f"{int(n):06d}.png")["foreground_psnr"] for n in N])
    sim = {w: np.array([next(r for r in json.load(open(f"{O}/g13_{w}_3_200.json"))["path"] if r["steps"] == 6000)["per_test"][n] for n in N]) for w in ("right", "middle")}; lost = sim["right"] - sim["middle"]; R["simulated"] = dict(right=sim["right"].tolist(), middle=sim["middle"].tolist(), rho_loss_and_shift=rho(lost, L), rho_loss_and_local_shift=rho(lost, Q), rho_right_and_shift=rho(sim["right"], L), rho_middle_and_shift=rho(sim["middle"], L))
    S = {"2DGS": np.array([next(x for x in json.load(open(f"{raw}/vp0/preflight/vp0_preflight.json"))["exact_render_reproduction"]["per_view"] if x["camera_name"] == f"{int(n):06d}")["foreground_psnr"] for n in N])} | dict(PGSR=fg("rayot/models/pgsr_control_42_7/foreground_metrics.json"), MILo=fg("tracesplat/models/milo_control_42_7/heldout_metrics.json"), TSGS=fg("tsgs/work/models/dtu_scan24/official_v13_s42/foreground_metrics.json"))
    for n, v in S.items():
        d = S["TSGS"] - v; R["systems"][n] = dict(psnr=v.tolist())
        for k, x, y in (("shift", L, v), ("shift_without_view_0", L[1:], v[1:]), ("local_shift", Q, v), ("simulated_psnr", sim["right" if n == "TSGS" else "middle"], v)) + ((("loss_and_shift", L, d), ("loss_and_local_shift", Q, d), ("loss_and_simulated_loss", lost, d)) if n != "TSGS" else ()):
            o = np.array(list(permutations(range(len(x))))); u, w = rank(x), rank(y); q = np.array([np.corrcoef(u, w[p])[0, 1] for p in o]); R["systems"][n][k] = dict(rho=rho(x, y), p=float((np.abs(q) >= abs(rho(x, y)) - 1e-9).mean()))
    print(json.dumps(R, indent=1)); json.dump(R, open(f"{O}/g13_views.json", "w"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "theory": theory()
    if c == "views": views(sys.argv[2])
    if c == "train": train(sys.argv[2], int(sys.argv[3]), *(int(x) for x in sys.argv[4:]))
    sys.stdout.flush(); os._exit(0)
