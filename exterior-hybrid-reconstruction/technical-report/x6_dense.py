#!/usr/bin/env python3
"""X6: what limits the dense result? Usage: x6_dense.py <scene> <set>      (needs X2 and X4; writes out/x6_<scene>_<set>.json)

The depth maps of the network are placed with five kinds of cameras and scales:
  network    cameras of the network, one scale for the whole scene (from the camera centres)
  refined    cameras after the refinement of X4, one scale (the design of the project)
  refined1   the same cameras, one scale for the scene from the depth of the triangulated points of the refinement
  refined+   the same cameras, one such scale for every photo
  reference  reference cameras, one scale per photo from the laser scan (an oracle: the limit of the depth maps themselves)
Each result is fused without a filter and with the multi-view filter of the project at the shares 0.33, 0.50 and 0.67; "0.33u" keeps every point that no other view can test.
Judged against the laser scan on pixels for which the scan gives a depth: distance of the fused points to the scan, and of the visible scan points to the result."""
import time
from exlib import *
from scipy.spatial import cKDTree
from x4_hybrid import database, tracks, triangulate
STRIDE = 2; VOX = 0.05; TH = (0.05, 0.10, 0.20); ABS, REL, QT, QU = 0.02, 0.01, 0.25, 0.50; SHARES = (0.33, 0.50, 0.67)


def laser(S):
    f = f"{WORK}/scan/{S.name}.npy"; os.makedirs(f"{WORK}/scan", exist_ok=True)
    if not os.path.exists(f): np.save(f, S.scan(voxel=0.01).astype(np.float32))
    return np.load(f)


def grid_K(K, size, w, h): Q = K.copy(); Q[0] *= w / size[0]; Q[1] *= h / size[1]; return Q


def refdepth(X, R, t, K, w, h):  # nearest laser point per pixel; pixels next to a much nearer point are dropped
    from scipy.ndimage import minimum_filter
    u, v, z = project(X, R, t, K); m = (z > 0.1) & (u >= 0) & (v >= 0) & (u < w) & (v < h); d = np.full(w * h, np.inf); np.minimum.at(d, v[m].astype(int) * w + u[m].astype(int), z[m]); d = d.reshape(h, w); lo = minimum_filter(d, 3); d[(d > lo * 1.05) | ~np.isfinite(d)] = np.nan; return d


def bilinear(D, x, y):
    h, w = D.shape; ok = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1); x0 = np.clip(np.floor(x), 0, w - 2).astype(int); y0 = np.clip(np.floor(y), 0, h - 2).astype(int); a, b = x - x0, y - y0
    return D[y0, x0] * (1 - a) * (1 - b) + D[y0, x0 + 1] * a * (1 - b) + D[y0 + 1, x0] * (1 - a) * b + D[y0 + 1, x0 + 1] * a * b, ok


def unproject(d, K, R, t, k1=0.0):  # world points of the pixels of a stride grid
    h, w = d.shape; y, x = np.mgrid[0:h:STRIDE, 0:w:STRIDE]; z = d[y, x].ravel(); m = np.stack([(x.ravel() - K[0, 2]) / K[0, 0], (y.ravel() - K[1, 2]) / K[1, 1]], 1); m = m / (1 + k1 * (m ** 2).sum(1))[:, None]; return (np.c_[m * z[:, None], z] - t) @ R, y.ravel(), x.ravel()


def counts(D, C, K, R, t, metric):  # support and conflict of every point in the other views, the rule of the project; metric = metres per unit
    n = len(D); q = [np.quantile(c, QT) for c in C]; out = []
    for i in range(n):
        X, y, x = unproject(D[i], K[i], R[i], t[i]); s, f = np.zeros(len(X), int), np.zeros(len(X), int)
        for j in range(n):
            if j == i: continue
            u, v, z = project(X, R[j], t[j], K[j]); u, v = np.where(np.isfinite(u), u, -1), np.where(np.isfinite(v), v, -1); dj, ok = bilinear(D[j], u, v); cj, _ = bilinear(C[j], u, v); ok &= (z > 0) & (cj >= q[j]); e = (z - dj) * metric; tol = ABS + REL * dj * metric; s += ok & (np.abs(e) <= tol); f += ok & (e < -tol)
        out.append((X, C[i][y, x], s, f, C[i][y, x] >= np.quantile(C[i], QU), y, x))
    return out


def fuse(X, w, vox):  # confidence-weighted mean per voxel
    k = np.floor(X / vox).astype(np.int64); _, inv = np.unique(k, axis=0, return_inverse=True); inv = inv.ravel(); W = np.bincount(inv, w); return np.stack([np.bincount(inv, w * X[:, a]) / W for a in range(3)], 1)


def score(P, tree, G):
    d = tree.query(P, workers=2)[0]; g = cKDTree(P).query(G, workers=2)[0]; r = dict(points=len(P), median=float(np.median(d)), mean=float(d.mean()))
    for a in TH: p, c = float((d <= a).mean()), float((g <= a).mean()); r[f"{100*a:.0f}"] = dict(precision=p, recall=c, f1=2 * p * c / max(p + c, 1e-9))
    return r


if __name__ == "__main__":
    name, tag = sys.argv[1:3]; T0 = time.time(); S = Scene(name); d = dict(np.load(f"{WORK}/vggt/{name}_{tag}.npz")); ix = d["index"]; n = len(ix); h, w = d["depth"].shape[1:]; X4 = json.load(open(f"{H}/out/x4_{name}.json"))[tag]; C = [c.astype(float) for c in d["conf"]]; D = [x.astype(float) for x in d["depth"]]
    Xs = laser(S).astype(float); Kg = [grid_K(S.K[i], S.size[i], w, h) for i in ix]; ref = [refdepth(Xs, S.R[i], S.t[i], Kg[k], w, h) for k, i in enumerate(ix)]; cover = [float(np.isfinite(r).mean()) for r in ref]
    G = np.concatenate([(lambda q: q[0][np.isfinite(ref[k][q[1], q[2]])])(unproject(ref[k], Kg[k], S.R[i], S.t[i])) for k, i in enumerate(ix)]); G = fuse(G, np.ones(len(G)), VOX); near = Xs[cKDTree(G).query(Xs, distance_upper_bound=1.0, workers=2)[0] < 1.0]; tree = cKDTree(near)
    ratio = [ref[k] / D[k] for k in range(n)]; oracle = np.array([np.nanmedian(r) if np.isfinite(r).sum() > 200 else np.nan for r in ratio]); one = float(np.nanmedian(np.concatenate([r.ravel() for r in ratio]))); oracle = np.where(np.isfinite(oracle), oracle, one)
    # cameras in three frames
    En = d["extrinsic"]; Rn, tn = En[:, :, :3], En[:, :, 3]; Kn = [k.copy() for k in d["intrinsic"]]; Rh, th = np.array(X4["R"]), np.array(X4["t"]); Kh = [grid_K(np.array([[X4["focal"][k], 0, S.size[i][0] / 2], [0, X4["focal"][k], S.size[i][1] / 2], [0, 0, 1.0]]), S.size[i], w, h) for k, i in enumerate(ix)]; Cg = S.C[ix]
    Al = {k: sim3(np.stack([-r.T @ t for r, t in zip(R, t_)]), Cg) for k, R, t_ in (("network", Rn, tn), ("refined", Rh, th))}
    # per-photo scale from the triangulated points of the refined cameras
    kp, M = database(f"{WORK}/colmap/{name}/db.db", [S.names[i] for i in ix]); cams = np.stack([[X4["focal"][k], S.size[i][0] / 2, S.size[i][1] / 2, 0.0] for k, i in enumerate(ix)]); P = triangulate(tracks(M), kp, cams, Rh, th, 6.0); z = [[] for _ in ix]
    for X, g, _ in P:
        for a, j in g: uv = kp[a][j]; q, ok = bilinear(D[a], np.array([uv[0] * w / S.size[ix[a]][0] - 0.5]), np.array([uv[1] * h / S.size[ix[a]][1] - 0.5])); z[a].append((Rh[a][2] @ X + th[a][2]) / q[0]) if ok[0] else None
    allr = np.concatenate([np.array(v) for v in z if v]) if any(z) else np.ones(1); glob = float(np.median(allr)); photo = np.array([np.median(v) if len(v) >= 30 else glob for v in z])
    # depth error of the maps themselves (reference cameras are not needed for this: depth against depth)
    e = lambda s: np.concatenate([(np.abs(s[k] * D[k] - ref[k]) / ref[k])[np.isfinite(ref[k])] for k in range(n)]); sr = Al["refined"][0]; sn = Al["network"][0]
    depth = {k: float(np.median(e(v))) for k, v in dict(one_scale_cameras=np.full(n, sn), one_scale_refined=np.full(n, sr), one_scale_tracks=np.full(n, glob * sr), per_photo_tracks=photo * sr, one_scale_best=np.full(n, one), per_photo_best=oracle).items()}; med = float(np.nanmedian(np.concatenate([r.ravel() for r in ref])))
    print(f"{name} {tag}: laser cover {np.mean(cover):.2f}, median distance {med:.1f} m | median relative depth error " + " ".join(f"{k} {100*v:.2f}%" for k, v in depth.items()) + f" | track points {len(P)}, per photo {[len(v) for v in z]} | {time.time()-T0:.0f} s", flush=True)
    res = {}
    for v, (R, t, K, s, al) in {"network": (Rn, tn, Kn, np.ones(n), Al["network"]), "refined": (Rh, th, Kh, np.ones(n), Al["refined"]), "refined1": (Rh, th, Kh, np.full(n, glob), Al["refined"]), "refined+": (Rh, th, Kh, photo, Al["refined"]), "reference": (S.R[ix], S.t[ix], Kg, oracle, (1.0, np.eye(3), np.zeros(3)))}.items():
        c = counts([s[k] * D[k] for k in range(n)], C, K, R, t, al[0]); X = np.concatenate([al[0] * q[0] @ al[1].T + al[2] for q in c]); cf = np.concatenate([q[1] for q in c]); sp, cn = np.concatenate([q[2] for q in c]), np.concatenate([q[3] for q in c]); un = np.concatenate([q[4] for q in c]); seen = np.concatenate([np.isfinite(ref[k][q[5], q[6]]) for k, q in enumerate(c)]); tested = sp + cn > 0; share = sp / np.maximum(sp + cn, 1); r = dict(all=score(fuse(X[seen], cf[seen], VOX), tree, G)); dist = np.full(len(X), np.nan); dist[seen] = tree.query(X[seen], workers=2)[0]; good = dist <= 0.10
        for a, keep in [(f"{a:.2f}", np.where(tested, share >= a, un)) for a in SHARES] + [("0.33u", ~tested | (share >= 0.33))]:
            k = seen & keep; r[a] = score(fuse(X[k], cf[k], VOX), tree, G); r[a]["kept"] = float(k.sum() / seen.sum()); r[a]["lost"] = {f"{x} {y}": float((seen & ~keep & gx & ty).sum() / max(1, (seen & gx).sum())) for x, gx in (("right", good), ("wrong", ~good)) for y, ty in (("tested", tested), ("untested", ~tested))}
        res[v] = r; print(f"   {v:10s} " + " | ".join(f"{k}: median {100*q['median']:.1f} cm, P/R/F at 10 cm {100*q['10']['precision']:.1f}/{100*q['10']['recall']:.1f}/{100*q['10']['f1']:.1f}, F20 {100*q['20']['f1']:.1f}" for k, q in r.items() if k in ("all", "0.33", "0.33u")) + " | lost " + " ".join(f"{a} {100*b:.0f}%" for a, b in r["0.33"]["lost"].items()) + f"  {time.time()-T0:.0f} s", flush=True)
    json.dump(dict(scene=name, set=tag, cover=cover, median_distance=med, depth=depth, photo_scale=photo.tolist(), oracle_scale=(oracle / sr).tolist(), scales=dict(network=sn, refined=sr, best=one), track_points=len(P), results=res, seconds=time.time() - T0), open(f"{H}/out/x6_{name}_{tag}.json", "w"), indent=1)
