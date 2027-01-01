#!/usr/bin/env python3
"""G11: the surface read from the images of a finished model by plain multi-view stereo. Sixth addition to the plan: out/plan_3d.txt. Usage: g11_read.py <workers>   ->  out/g11_read.json; g11_read.py <workers> gloss   ->  out/g11_gloss.json (the models of the glossy jar)        (environment as in g9_jar.py; uses the models that G9 and G10 have stored in WORK3D)
Every centre is put into the plane through its neighbours and moved along the normal. Every training camera that sees it gives the colour of its image at the projected point. The place with the smallest variance of these colours is taken; the variance is first averaged over the neighbours. The images are the renderings of the finished model itself (own) or the photographs (photos).
Nothing in this reading knows the true surface."""
import glob
import cv2
from train3d import *
from scipy.spatial import cKDTree
O = f"{H}/out"; t0 = time.time(); GRID = np.arange(-6, 6.01, 0.25)


def layer(m, V, k=24):
    """The layer that the centres form: every centre moved into the plane through its neighbours, and the normal of this plane."""
    n = normals(m, V); x = m.x.detach().numpy().astype(float); o = torch.sigmoid(m.o).detach().numpy(); j = cKDTree(x).query(x, k)[1]; w = o[j] + 1e-3; c = (w[..., None] * x[j]).sum(1) / w.sum(1)[:, None]; return x - ((x - c) * n).sum(1)[:, None] * n, n


def read(m, V, target="own", width=7.0, edge=2, near=8.0, least=10, cameras=None):
    """Distance along the normal to the place where the images agree, for every centre. Returns this distance, the normals, the starting points and the places that are seen by enough cameras."""
    X, n = layer(m, V); N_ = len(X); S0, S1, S2, cnt = np.zeros(N_), np.zeros((len(GRID), N_, 3)), np.zeros((len(GRID), N_)), np.zeros(N_)
    for i in cameras or V.train:
        c = V.K[i]
        with torch.no_grad(): I, k = m(c)
        cov = 1 - np.asarray(k["passes"]); z = np.asarray(k["depth"]).astype(np.float32); I = I.numpy() if target == "own" else V.I[i].numpy(); M = cv2.erode(((cov > 0.8) if target == "own" else (V.M[i] > 0.999)).astype(np.uint8), np.ones((2 * edge + 1,) * 2, np.uint8)).astype(np.float32); v = c.eye - X; cs = (v * n).sum(1) / np.linalg.norm(v, axis=1)

        def at(D, F, how=cv2.INTER_LINEAR):
            p = (X + D * n - c.eye) @ c.R.T; u = np.stack([c.f * p[:, 0] / p[:, 2] + c.cx - 0.5, c.f * p[:, 1] / p[:, 2] + c.cy - 0.5], 1).astype(np.float32); return cv2.remap(F, u[:, :1], u[:, 1:], how)[:, 0], p[:, 2]
        q, pz = at(0, z, cv2.INTER_NEAREST); w = np.where((cs > 0.15) & (np.abs(q - pz) < near) & (np.min([at(D, M)[0] for D in (-4, 0, 4)], 0) > 0.99), cs, 0); S0 += w; cnt += w > 0
        for g, D in enumerate(GRID): C = at(D, I)[0]; S1[g] += w[:, None] * C; S2[g] += w * (C ** 2).sum(1)
    e = S2 / S0.clip(1e-9) - (S1 ** 2).sum(-1) / S0.clip(1e-9) ** 2; ok = cnt >= least; dist, j = cKDTree(X[ok]).query(X, 40); w = np.exp(-0.5 * (dist / width) ** 2) * (n[:, None] * n[ok][j]).sum(-1).clip(0) * S0[ok][j]
    E = np.stack([(w * r[ok][j]).sum(1) / w.sum(1).clip(1e-12) for r in e]); b = E.argmin(0).clip(1, len(GRID) - 2); i = np.arange(N_); a0, a1, a2 = E[b - 1, i], E[b, i], E[b + 1, i]; D = GRID[b] + 0.125 * (a0 - a2) / (a0 - 2 * a1 + a2).clip(1e-12); return np.clip(D, GRID[0], GRID[-1]), n, X, ok


glossy = lambda f: f.startswith(("hold_", "end_")) and f.split("_")[3] == "1"


def one(job):
    f, way = job; V = Views(gloss=float(glossy(f))); m = load(f"{W3}/{f}.pt"); E = np.array([V.K[i].eye for i in V.train]); P, N = point(m.a, m.l); v = E[:, None] - P; w = torch.sigmoid(m.o).detach().numpy() * (((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4); h = offsets(m, V)
    d, n, X, ok = read(m, V, way); g = offsets(m, V, X + n * d[:, None]); a = offsets(m, V, X); s = lambda h: dict(mean=float(np.average(h, weights=w)), absolute=float(np.average(np.abs(h), weights=w)), rms=float(np.sqrt(np.average(h ** 2, weights=w)))); u = w > 0.1; k = w[u]; x, y = -a[u], d[u]; mx, my = np.average(x, weights=k), np.average(y, weights=k); q = w * ok
    np.savez_compressed(f"{W3}/read_{f}_{way}.npz", d=d, h=h, a=a, g=g, w=w, ok=ok); R = dict(model=f, way=way, before=s(h), layer=s(a), after=s(g), seen=dict(share=float(q.sum() / w.sum()), mean=float(np.average(g, weights=q)), absolute=float(np.average(np.abs(g), weights=q))), read=float(np.average(d, weights=w)), slope=float((k * (x - mx) * (y - my)).sum() / (k * (x - mx) ** 2).sum()), correlation=float((k * (x - mx) * (y - my)).sum() / np.sqrt((k * (x - mx) ** 2).sum() * (k * (y - my) ** 2).sum())), error=measure(m, V, quick=True)["error"])
    say(f"[{round(time.time() - t0)}s] {f:22s} {way:6s} offset mean {R['before']['mean']:+.2f} -> {R['after']['mean']:+.2f}, absolute {R['before']['absolute']:.2f} -> {R['after']['absolute']:.2f} (where seen {R['seen']['absolute']:.2f}) | correlation {R['correlation']:.2f} slope {R['slope']:.2f}"); return R


if __name__ == "__main__":
    import multiprocessing as mp
    shiny = "gloss" in sys.argv[2:]; file = f"{O}/g11_{'gloss' if shiny else 'read'}.json"; F = [f for f in sorted(os.path.basename(f)[:-3] for k in ("hold_*", "end_*", "learn_*", "inner_*") for f in glob.glob(f"{W3}/{k}.pt")) if glossy(f) == shiny]; old = json.load(open(file)) if os.path.exists(file) else []; done = {(r["model"], r["way"]) for r in old}; jobs = [(f, w) for w in ("own", "photos") for f in F if (f, w) not in done and "_400_" not in f]; Views(gloss=float(shiny))
    with mp.get_context("fork").Pool(int(sys.argv[1])) as p:
        for r in p.imap_unordered(one, jobs, chunksize=1): old.append(r); json.dump(old, open(file, "w"), indent=1)
    say("ALL DONE"); sys.stdout.flush(); os._exit(0)
