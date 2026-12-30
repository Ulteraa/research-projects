#!/usr/bin/env python3
"""X15: two checks of choices in X6 and X8. Usage: x15_checks.py focal [scene ...] | x15_checks.py protocol        (needs X2 to X4)
focal     X6 places the pixels of the refined variants with the refined focal lengths, the project and X8 with those of the network. Here the three refined variants of X6
          are repeated with the focal lengths of the network, without a filter. Writes out/x15_focal_<scene>.json.
protocol  X8 uses the whole laser scan and the confidence as weight in a voxel. The project used at most 1,000,000 evenly spaced points of each scan and the weight
          clip(log(1+c) / median, 0.25, 4) * (1 + support). Here X8 is repeated with these two choices. Writes out/x15_protocol.json."""
import time
from exlib import *
from scipy.spatial import cKDTree
from x4_hybrid import database, tracks, triangulate
from x6_dense import counts, fuse, grid_K, bilinear, laser, unproject, refdepth, score as score6, VOX
from concurrent.futures import ProcessPoolExecutor


def point_scales(name, ix, X4, S, D, w, h):          # ratio of triangulated and predicted depth: one value for all, one per photo
    n = len(ix); Rh, th = np.array(X4["R"]), np.array(X4["t"]); kp, M = database(f"{WORK}/colmap/{name}/db.db", [S.names[i] for i in ix]); cams = np.stack([[X4["focal"][k], S.size[i][0] / 2, S.size[i][1] / 2, 0.0] for k, i in enumerate(ix)]); z = [[] for _ in ix]
    for X, g, _ in triangulate(tracks(M), kp, cams, Rh, th, 6.0):
        for a, j in g: q, ok = bilinear(D[a], np.array([kp[a][j][0] * w / S.size[ix[a]][0] - 0.5]), np.array([kp[a][j][1] * h / S.size[ix[a]][1] - 0.5])); z[a].append((Rh[a][2] @ X + th[a][2]) / q[0]) if ok[0] else None
    one = float(np.median(np.concatenate([v for v in z if v]))); return one, np.array([np.median(v) if len(v) >= 30 else one for v in z])


def focal(name):
    T0 = time.time(); S = Scene(name); d = dict(np.load(f"{WORK}/vggt/{name}_c12.npz")); ix = d["index"]; n = len(ix); h, w = d["depth"].shape[1:]; X4 = json.load(open(f"{H}/out/x4_{name}.json"))["c12"]; D = [x.astype(float) for x in d["depth"]]; C = [c.astype(float) for c in d["conf"]]; old = json.load(open(f"{H}/out/x6_{name}_c12.json"))
    Xs = laser(S).astype(float); Kg = [grid_K(S.K[i], S.size[i], w, h) for i in ix]; ref = [refdepth(Xs, S.R[i], S.t[i], Kg[k], w, h) for k, i in enumerate(ix)]; G = np.concatenate([(lambda q: q[0][np.isfinite(ref[k][q[1], q[2]])])(unproject(ref[k], Kg[k], S.R[i], S.t[i])) for k, i in enumerate(ix)]); G = fuse(G, np.ones(len(G)), VOX); near = Xs[cKDTree(G).query(Xs, distance_upper_bound=1.0, workers=1)[0] < 1.0]; tree = cKDTree(near); del Xs
    Rh, th = np.array(X4["R"]), np.array(X4["t"]); A = sim3(np.stack([-r.T @ t for r, t in zip(Rh, th)]), S.C[ix]); one, photo = point_scales(name, ix, X4, S, D, w, h); Kn = [k.copy() for k in d["intrinsic"]]; Kh = [grid_K(np.array([[X4["focal"][k], 0, S.size[i][0] / 2], [0, X4["focal"][k], S.size[i][1] / 2], [0, 0, 1.0]]), S.size[i], w, h) for k, i in enumerate(ix)]; out = dict(scene=name, focal_ratio=float(np.median([Kh[k][0, 0] / Kn[k][0, 0] for k in range(n)])), network_focal={}, again={}, old={})
    for v, s in (("refined", np.ones(n)), ("refined1", np.full(n, one)), ("refined+", photo)):
        for lab, K in (("network_focal", Kn),) + ((("again", Kh),) if v == "refined+" else ()):
            q = [unproject(s[k] * D[k], K[k], Rh[k], th[k]) for k in range(n)]; keep = [np.isfinite(ref[k][y, x]) for k, (_, y, x) in enumerate(q)]; X = np.concatenate([p[m] for (p, _, _), m in zip(q, keep)]); c = np.concatenate([C[k][y, x][m] for k, ((_, y, x), m) in enumerate(zip(q, keep))]); r = score6(fuse(A[0] * X @ A[1].T + A[2], c, VOX), tree, G); out[lab][v] = dict(median=100 * r["median"], f1=100 * r["10"]["f1"])
        out["old"][v] = dict(median=100 * old["results"][v]["all"]["median"], f1=100 * old["results"][v]["all"]["10"]["f1"])
    json.dump(out, open(f"{H}/out/x15_focal_{name}.json", "w"), indent=1); return f"{name:14s} focal refined/network {out['focal_ratio']:.3f} | F1 with the focal lengths of the network (refined): " + " ".join(f"{v} {out['network_focal'][v]['f1']:.1f} ({out['old'][v]['f1']:.1f})" for v in out["old"]) + f" | again {out['again']['refined+']['f1']:.1f} | {time.time()-T0:.0f} s"


def protocol():
    import open3d as o3d, xml.etree.ElementTree as ET
    name, tag = "courtyard", "p12"; S = Scene(name); d = dict(np.load(f"{WORK}/vggt/{name}_{tag}.npz")); ix = d["index"]; n = len(ix); h, w = d["depth"].shape[1:]; X4 = json.load(open(f"{H}/out/x4_{name}.json"))[tag]; C = [c.astype(float) for c in d["conf"]]; D = [x.astype(float) for x in d["depth"]]
    ids = {os.path.basename(l.split()[9]): l.split()[0] for l in [l for l in open(f"{S.root}/dslr_calibration_undistorted/images.txt") if l[0] != "#"][::2]}; mine = {ids[S.names[i]] for i in ix}; P = np.array([list(map(float, v[1:4])) for v in (l.split() for l in open(f"{S.root}/dslr_calibration_undistorted/points3D.txt") if l[0] != "#") if mine & set(v[8::2])]); lo, hi = np.percentile(P, 0.5, axis=0) - 0.5, np.percentile(P, 99.5, axis=0) + 0.5
    first = lambda X, v=0.05: X[np.sort(np.unique(np.floor(X / v).astype(np.int64), axis=0, return_index=True)[1])]; inside = lambda X: X[((X >= lo) & (X <= hi)).all(1)]; Q = []
    for m in ET.parse(f"{S.root}/dslr_scan_eval/scan_alignment.mlp").getroot().iter("MLMesh"): T = np.array(m.find("MLMatrix44").text.split(), float).reshape(4, 4); X = np.asarray(o3d.io.read_point_cloud(f"{S.root}/dslr_scan_eval/{m.get('filename')}").points); X = X[np.linspace(0, len(X) - 1, min(len(X), 1_000_000), dtype=np.int64)]; Q.append(X @ T[:3, :3].T + T[:3, 3])
    clouds = {"whole scan": first(inside(laser(S).astype(float))), "a million points per scan": first(inside(np.concatenate(Q)))}; print({k: len(v) for k, v in clouds.items()}); trees = {k: cKDTree(v) for k, v in clouds.items()}; Rh, th, Kn = np.array(X4["R"]), np.array(X4["t"]), d["intrinsic"]; A = sim3(np.stack([-r.T @ t for r, t in zip(Rh, th)]), S.C[ix]); one, photo = point_scales(name, ix, X4, S, D, w, h); out = {}
    def score(X, k): X = first(inside(X)); a, b = trees[k].query(X, workers=2)[0], cKDTree(X).query(clouds[k], workers=2)[0]; p, c = float((a <= 0.1).mean()), float((b <= 0.1).mean()); return dict(points=len(X), median=100 * float(np.median(a)), P=100 * p, R=100 * c, F1=200 * p * c / (p + c))
    for v, s in (("scale from centres", np.ones(n)), ("one scale from points", np.full(n, one)), ("scale per photo", photo)):
        c = counts([s[k] * D[k] for k in range(n)], C, Kn, Rh, th, A[0]); X = np.concatenate([A[0] * q[0] @ A[1].T + A[2] for q in c]); cf, sp, cn, un = (np.concatenate([q[k] for q in c]) for k in (1, 2, 3, 4)); keep = np.where(sp + cn > 0, sp / np.maximum(sp + cn, 1) >= 0.33, un); lc = np.log1p(np.maximum(cf, 0)); wp = np.clip(lc / np.median(lc[keep & (lc > 0)]), 0.25, 4) * (1 + sp)
        for k in clouds:
            for lab, Y in (("no filter", X), ("filter, weight = confidence", fuse(X[keep], cf[keep], VOX)), ("filter, weights of the project", fuse(X[keep], wp[keep], VOX))): r = score(Y, k); out[f"{v} | {k} | {lab}"] = r; print(f"{v:22s} | {k:26s} | {lab:31s} | {r['points']:6d} median {r['median']:5.2f} P {r['P']:.1f} R {r['R']:.1f} F1 {r['F1']:.1f}", flush=True)
    json.dump(out, open(f"{H}/out/x15_protocol.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "protocol": protocol()
    else:
        with ProcessPoolExecutor(2) as p:
            for r in p.map(focal, sys.argv[2:] or SCENES): print(r, flush=True)
