"""Training of 3D Gaussian splats on the painted jar, and the measures of the tests. The learning rates and the start of the opacities are those of 3D Gaussian Splatting; the loss is the absolute error, and the number of splats is fixed."""
import json, os, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", os.environ.get("SPLAT_THREADS", "3"))
import numpy as np
import torch
import torch.nn.functional as Fn
from splat3d import *
from world3d import *
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2"))); W3 = os.environ.get("WORK3D", "/tmp/work3d"); CAM = os.environ.get("DTU_CAMERAS", ""); say = lambda *a: print(*a, flush=True)


class Views:
    """The photographs of the jar: 42 for training, 7 for testing; true depths."""
    def __init__(s, gloss=0.0, size=(200, 150), noise=0.01, seed=0):
        s.K, s.train = cameras(CAM, size); s.test = [i for i in range(len(s.K)) if i not in s.train]; f = f"{W3}/photos_{gloss:g}_{size[0]}.npz"; os.makedirs(W3, exist_ok=True); s.jar = Jar(gloss=gloss).bake()
        if not os.path.exists(f): x = [s.jar.photo(k) for k in s.K]; np.savez(f, I=np.stack([v[0] for v in x]), M=np.stack([v[1] for v in x]), Z=np.stack([v[2] for v in x]))
        z = np.load(f); r = np.random.default_rng(seed); s.clean = z["I"]; s.M, s.Z = z["M"], z["Z"]; s.I = torch.from_numpy((s.clean + noise * r.standard_normal(s.clean.shape) * (s.M[..., None] > 0)).astype(np.float32)); s.extent = 1.1 * float(np.linalg.norm([s.K[i].eye - np.mean([s.K[j].eye for j in s.train], 0) for i in s.train], axis=1).max())


def surface_points(gap, seed=0, K=None, train=None, least=4):
    """Points of the jar with about equal distances, seen by at least `least` training cameras: angle and length."""
    r = np.random.default_rng(seed); A, L = [], []
    for l in np.arange(2, LEN - 1, gap): R = float(_radius(l)); n = max(int(2 * np.pi * R / gap), 1); a = (np.arange(n) + r.random()) * 2 * np.pi / n; A.append(a); L.append(np.full(n, l))
    a, l = np.concatenate(A), np.concatenate(L); a += r.normal(size=len(a)) * 0.15 * gap / np.maximum(_radius(l), 4); l = np.clip(l + r.normal(size=len(l)) * 0.15 * gap, 1, LEN - 1)
    if K is not None: X, N = point(a, l); E = np.array([K[i].eye for i in train]); v = E[:, None] - X; c = (v * N).sum(-1) / np.linalg.norm(v, axis=-1); m = (c > 0.15).sum(0) >= least; a, l = a[m], l[m]
    return a, l


def _radius(l):
    from world3d import _f
    return _f(l)[..., 0]


def start(V, D, gap=3.0, degree=3, seed=0, opacity=0.1, noise=0.0, grey=True):
    """Splats on the surface that is displaced by the function D(angle, length); noise: random displacement of every splat along the normal (sd in mm) and sideways."""
    a, l = surface_points(gap, seed, V.K, V.train); r = np.random.default_rng(50 + seed); d = D(a, l); X, N = point(a, l, d + noise * r.normal(size=len(a))); X = X + noise * 0.5 * r.normal(size=X.shape); n = point(a, l)[1]; m = Splats(X, np.tile([0.6 * gap, 0.6 * gap, 0.4], (len(a), 1)), quat_to(n), opacity, None if grey else np.clip(look_up(V.jar.tex, a, l), 0.05, 0.95), degree); m.a, m.l, m.d0 = a, l, d; return m


def fit(m, V, steps, seed=0, frozen=(), scale=0.1, rounds=None, log=None, target=None, show=0, views=None, colour=1.0):
    """Adam with the learning rates of 3D Gaussian Splatting; positions with `scale` times the first rate. frozen: names of parameters that stay. target: images to fit instead of the photographs."""
    r = np.random.default_rng(1000 + seed); I = V.I.numpy() if target is None else target; o = Adam([g for g in m.groups(scale * V.extent, colour=2.5e-3 * colour) if g["name"] not in frozen and (m.on or g["name"] != "c1")]); order = []; T = list(V.train if views is None else views)
    for it in range(1, steps + 1):
        if not order: order = list(r.permutation(T))
        i = order.pop(); m.step_l1(V.K[i], I[i]); o.step()
        if log is not None and (it in log or it == steps): say(f"   step {it}", measure(m, V, quick=True))
    return m


def measure(m, V, quick=False, base=False):
    """PSNR on the pixels of the jar against the clean images (training views, test views); distance of the surface of the model (median depth) to the true surface."""
    with torch.no_grad():
        f = lambda T: float(np.mean([psnr(m(V.K[i], base=base)[0].numpy(), V.clean[i], V.M[i] > 0.5) for i in T])); P, S = [], []
        for i in V.train[:: 4 if quick else 1]: k = m(V.K[i])[1]; z = k["depth"]; ok = (z > 0) & np.isfinite(V.Z[i]); d = V.K[i].rays()[ok]; P.append((V.K[i].eye + d * z[ok][:, None])[:: 5 if quick else 2]); S.append(np.sign(V.Z[i][ok] - z[ok])[:: 5 if quick else 2])
        e = V.jar.scene.compute_distance(V.jar.T(np.concatenate(P))).numpy(); s = np.concatenate(S); return dict(train=round(f(V.train[:: 4 if quick else 1]), 2), test=round(f(V.test), 2), error=round(float(e.mean()), 3), median=round(float(np.median(e)), 3), signed=round(float((e * s).mean()), 3))


def normals(m, V, k=20):
    """Normals of the surface that the splats form, from the model alone: plane through the neighbours of every splat, turned towards the cameras."""
    from scipy.spatial import cKDTree
    x = m.x.detach().numpy().astype(float); o = torch.sigmoid(m.o).detach().numpy(); j = cKDTree(x).query(x, k)[1]; w = o[j] + 1e-3; c = (w[..., None] * x[j]).sum(1) / w.sum(1)[:, None]; y = x[j] - c[:, None]; n = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", w, y, y))[1][:, :, 0]; E = np.array([V.K[i].eye for i in V.train]); v = E[:, None] - x; v = v / np.linalg.norm(v, axis=-1, keepdims=True); s = np.einsum("cni,ni->cn", v, n); return n * np.where((s > 0).mean(0) >= 0.5, 1, -1)[:, None]


def mean_colours(m, V, n):
    """Mean colour of every splat over the training cameras that see its front."""
    with torch.no_grad(): C = torch.stack([m.colour(V.K[i]) for i in V.train]); v = np.array([V.K[i].eye for i in V.train])[:, None] - m.x.numpy(); w = torch.from_numpy(((v * n).sum(-1) / np.linalg.norm(v, axis=-1) > 0.1).astype(np.float32))[..., None] + 1e-6; return (C * w).sum(0) / w.sum(0)


def transfer(m, V, steps=252, target="own", width=14.0, rate=0.15, seed=0, blur=(2.0, 1.0, 0.0), trace=None, blend="sorted", inside=0):
    """From the paint to the surface. The colours of the splats become independent of the view and the splats may only move along their normals, by a smooth field; the target are the images of the finished model itself (own) or the photographs.
    blend: how the splats of one layer are put together (see _image). inside: with a number of pixels, only the pixels count that are at least so far from the outline of the object. Returns the displacement of every splat and its new colour."""
    from scipy.spatial import cKDTree
    n = normals(m, V); x = m.x.detach().numpy().astype(float); r = np.random.default_rng(seed); q = [0]; d2 = ((x - x[0]) ** 2).sum(1)
    while d2.max() > (0.75 * width) ** 2: q.append(int(d2.argmax())); d2 = np.minimum(d2, ((x - x[q[-1]]) ** 2).sum(1))
    dist, j = cKDTree(x[q]).query(x, 8); w = np.exp(-0.5 * (dist / (0.6 * width)) ** 2); w /= w.sum(1, keepdims=True); w, j = torch.from_numpy(w.astype(np.float32)), torch.from_numpy(j); N, X = torch.from_numpy(n.astype(np.float32)), m.x.detach().clone(); field = lambda d: (d[j] * w).sum(1)
    with torch.no_grad(): T = {i: (m(V.K[i])[0].detach() if target == "own" else V.I[i]) for i in V.train}
    c = mean_colours(m, V, n).clone().requires_grad_(True); d = torch.zeros(len(q), requires_grad=True); o = torch.optim.Adam([dict(params=[d], lr=rate, betas=(0.9, 0.99)), dict(params=[c], lr=0.01, betas=(0.9, 0.99))]); order = []; part = steps // len(blur); uS = m.size.detach(), m.quat.detach(), m.o.detach()
    def soften(I, s):
        if s == 0: return I
        k = torch.exp(-0.5 * (torch.arange(-6, 7) / s) ** 2); k = k / k.sum(); return Fn.conv2d(Fn.conv2d(Fn.pad(I.permute(2, 0, 1)[None], (6, 6, 6, 6), mode="replicate"), k.view(1, 1, 1, 13).expand(3, 1, 1, 13), groups=3), k.view(1, 1, 13, 1).expand(3, 1, 13, 1), groups=3)[0].permute(1, 2, 0)
    keep = m.x.data.clone(); p = m.x.requires_grad; m.x.requires_grad_(False); S = blur
    if inside: import cv2; cover = {i: (V.M[i] > 0.999 if target != "own" else 1 - np.asarray(m(V.K[i])[1]["passes"]) > 0.98) for i in V.train}; inner = {i: torch.from_numpy(cv2.erode(cover[i].astype(np.uint8), np.ones((2 * inside + 1,) * 2, np.uint8)).astype(np.float32))[..., None] for i in V.train}
    for it in range(steps):
        if not order: order = list(r.permutation(V.train))
        i = order.pop(); s = S[min(it // part, len(S) - 1)]; o.param_groups[0]["lr"] = rate * (1 - 0.9 * it / steps); y = X + N * field(d)[:, None]; J = _image(m, y, c, V.K[i], blend, N); E2 = (soften(J, s) - soften(T[i], s)) ** 2; loss = (E2 if not inside else E2 * inner[i]).mean() * 100 + 1e-4 * (d[1:] * 0).sum(); o.zero_grad(set_to_none=True); loss.backward(); o.step()
        if trace is not None and (it + 1) % 42 == 0: trace(it + 1, field(d).detach().numpy())
    m.x.data = keep; m.x.requires_grad_(p); return field(d).detach().numpy(), n, c.detach()


def _image(m, x, c, cam, blend="sorted", n=None):
    """Image with the places x and the view-independent colours c; sizes, rotations and opacities are those of the model. blend: sorted (from near to far, as usual), mip (as sorted, but a splat that the blur of the renderer widens loses opacity in the same
    proportion), average (the splats that face the camera, normals n, are averaged with their weights, in no order; only the outline comes from the usual blending)."""
    from splat3d import Blend, rotation, LOW
    p = (x - cam.et) @ cam.Rt.T; z = p[:, 2].clamp_min(1e-3); uv = torch.stack([cam.f * p[:, 0] / z + cam.cx, cam.f * p[:, 1] / z + cam.cy], 1)
    with torch.no_grad(): O = torch.zeros_like(z); J = torch.stack([cam.f / z, O, -cam.f * p[:, 0] / z ** 2, O, cam.f / z, -cam.f * p[:, 1] / z ** 2], 1).view(-1, 2, 3); A = J @ cam.Rt @ (rotation(m.quat) * m.size.exp()[:, None]); a, b, e = (A[:, 0] ** 2).sum(1) + LOW, (A[:, 0] * A[:, 1]).sum(1), (A[:, 1] ** 2).sum(1) + LOW; k = a * e - b * b; S = torch.stack([e / k, -b / k, a / k], 1); op = torch.sigmoid(m.o); op = op * (((a - LOW) * (e - LOW) - b * b).clamp_min(0) / k).sqrt() if blend == "mip" else op
    if blend == "average":
        import splat3d; o1 = torch.ones(len(x), 1); op = op * (((cam.et - x.detach()) * n).sum(1) > 0); cut = splat3d.CUT; splat3d.CUT = 1e-6; I = Blend.apply(uv, S, op * 2e-4, torch.cat([c, o1], 1), z, (cam.w, cam.h), (0, 0, 0, 0), 0.5, {}); splat3d.CUT = cut; A = Blend.apply(uv, S, op, o1, z, (cam.w, cam.h), (0,), 0.5, {}); return A * I[..., :3] / I[..., 3:].clamp_min(1e-9) + 1 - A
    return Blend.apply(uv, S, op, c, z, (cam.w, cam.h), (1, 1, 1), 0.5, {})


def load(file): z = torch.load(file, weights_only=False); s = z["state"]; m = Splats(s["x"], np.exp(s["size"].numpy()), s["quat"], 0.5, None, z["degree"]); m.load_state_dict(s); m.a, m.l, m.d0 = z["a"], z["l"], z["d0"]; return m
def store(m, file, **k): torch.save(dict(state=m.state_dict(), a=m.a, l=m.l, d0=m.d0, degree=m.degree, **k), file)


def offsets(m, V, x=None):
    """Signed distance of the splats to the true surface along its normal (positive: outside), for the splats that count."""
    x = (m.x.detach().numpy() if x is None else x).astype(np.float32); h = V.jar.scene.compute_closest_points(V.jar.T(x)); q = h["points"].numpy(); f = h["primitive_ids"].numpy(); t = V.jar.V[V.jar.F[f]]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); c = V.jar.V - (0, 0, TOP / 2); d = ((x - q) * n).sum(1); return np.sign(d) * np.linalg.norm(x - q, axis=1)
