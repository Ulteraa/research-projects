#!/usr/bin/env python3
"""X8: the evaluation of the project itself on the repeated run (Courtyard, the 12 photos of the project). Writes out/x8_project_protocol.json.
Region: box around the reference sparse points seen by the 12 photos (0.5 and 99.5 percentile, 0.5 m margin). Laser scan and result are cut to this box and thinned to one point per 5 cm voxel;
all laser points in the box count, whether a photo sees them or not. Raw clouds use every second pixel; fused clouds use the confidence-weighted voxel mean and the filter rule of the project."""
from exlib import *
from scipy.spatial import cKDTree
from x4_hybrid import database, tracks, triangulate
from x6_dense import counts, fuse, grid_K, bilinear, laser, unproject, VOX
name, tag = "courtyard", "p12"; S = Scene(name); d = dict(np.load(f"{WORK}/vggt/{name}_{tag}.npz")); ix = d["index"]; n = len(ix); h, w = d["depth"].shape[1:]; X4 = json.load(open(f"{H}/out/x4_{name}.json"))[tag]; C = [c.astype(float) for c in d["conf"]]; D = [x.astype(float) for x in d["depth"]]
ids = {os.path.basename(l.split()[9]): l.split()[0] for l in [l for l in open(f"{S.root}/dslr_calibration_undistorted/images.txt") if l[0] != "#"][::2]}; mine = {ids[S.names[i]] for i in ix}
P = np.array([list(map(float, v[1:4])) for v in (l.split() for l in open(f"{S.root}/dslr_calibration_undistorted/points3D.txt") if l[0] != "#") if mine & set(v[8::2])]); lo, hi = np.percentile(P, 0.5, axis=0) - 0.5, np.percentile(P, 99.5, axis=0) + 0.5


def first(X, v=0.05): return X[np.sort(np.unique(np.floor(X / v).astype(np.int64), axis=0, return_index=True)[1])]


inside = lambda X: X[((X >= lo) & (X <= hi)).all(1)]; G = first(inside(laser(S).astype(float))); tree = cKDTree(G); print(f"box {np.round(hi-lo,1)} m from {len(P)} sparse points, laser points {len(G)}")


def score(X):
    X = first(inside(X)); a, b = tree.query(X, workers=2)[0], cKDTree(X).query(G, workers=2)[0]; r = dict(points=len(X), median_cm=100 * float(np.median(a)), mean_cm=100 * float(a.mean()))
    for t in (0.02, 0.05, 0.10, 0.20): p, c = float((a <= t).mean()), float((b <= t).mean()); r[f"P{100*t:.0f}"], r[f"R{100*t:.0f}"], r[f"F{100*t:.0f}"] = 100 * p, 100 * c, 200 * p * c / max(p + c, 1e-9)
    return r


En = d["extrinsic"]; Rn, tn, Kn, Rh, th = En[:, :, :3], En[:, :, 3], d["intrinsic"], np.array(X4["R"]), np.array(X4["t"]); Cg = S.C[ix]; al = {k: sim3(np.stack([-r.T @ t for r, t in zip(R, T)]), Cg) for k, R, T in (("network", Rn, tn), ("refined", Rh, th))}
kp, M = database(f"{WORK}/colmap/{name}/db.db", [S.names[i] for i in ix]); cams = np.stack([[X4["focal"][k], S.size[i][0] / 2, S.size[i][1] / 2, 0.0] for k, i in enumerate(ix)]); z = [[] for _ in ix]
for X, g, _ in triangulate(tracks(M), kp, cams, Rh, th, 6.0):
    for a, j in g: q, ok = bilinear(D[a], np.array([kp[a][j][0] * w / S.size[ix[a]][0] - 0.5]), np.array([kp[a][j][1] * h / S.size[ix[a]][1] - 0.5])); z[a].append((Rh[a][2] @ X + th[a][2]) / q[0]) if ok[0] else None
one = float(np.median(np.concatenate(z))); photo = np.array([np.median(v) if len(v) >= 30 else one for v in z]); out = dict(box=(hi - lo).tolist(), laser_points=len(G), scale_from_points=one, scale_per_photo=photo.tolist(), variants={})
for v, (R, t, s, A) in {"network cameras": (Rn, tn, np.ones(n), al["network"]), "refined cameras, scale from centres (project)": (Rh, th, np.ones(n), al["refined"]), "refined cameras, scale from points": (Rh, th, np.full(n, one), al["refined"]), "refined cameras, scale per photo": (Rh, th, photo, al["refined"])}.items():
    c = counts([s[k] * D[k] for k in range(n)], C, Kn, R, t, A[0]); X = np.concatenate([A[0] * q[0] @ A[1].T + A[2] for q in c]); cf, sp, cn, un = (np.concatenate([q[k] for q in c]) for k in (1, 2, 3, 4)); tested = sp + cn > 0; keep = np.where(tested, sp / np.maximum(sp + cn, 1) >= 0.33, un)
    out["variants"][v] = r = {"raw": score(X), "fused": score(fuse(X, cf, VOX)), "filtered": score(fuse(X[keep], cf[keep], VOX)), "filtered, untested kept": score(fuse(X[keep | ~tested], cf[keep | ~tested], VOX))}
    for k, q in r.items(): print(f"{v:46s} {k:24s} {q['points']:7d} points, median {q['median_cm']:5.2f} mean {q['mean_cm']:5.2f} cm | P5 {q['P5']:.1f} P10 {q['P10']:.1f} R10 {q['R10']:.1f} F10 {q['F10']:.1f} | P20 {q['P20']:.1f} R20 {q['R20']:.1f} F20 {q['F20']:.1f}", flush=True)
json.dump(out, open(f"{H}/out/x8_project_protocol.json", "w"), indent=1)
