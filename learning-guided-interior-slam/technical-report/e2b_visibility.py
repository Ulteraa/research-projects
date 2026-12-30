#!/usr/bin/env python3
"""E2b: does the first-order surface model fit better if only the cameras count that see a surface point?
Uses the errors stored by E2. Usage: TUM_DATA=<folder> e2b_visibility.py <sequence> [desk13]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
H = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]; S = Seq(name)
if len(sys.argv) > 2:
    v = json.load(open(f"{H}/project_results/rgbd_metric_scale.json"))["pair_results"]
    K = S.at(sorted({p["source_timestamp"] for p in v} | {p["target_timestamp"] for p in v})); tag = "desk13"
else:
    K = S.keyframes()[:40]; tag = name
E = json.load(open(f"{H}/out/e2_{tag}.json")); ref = fuse(K, [f["T"] for f in K]); np.random.seed(0); pc = ref.sample_points_uniformly(30000, use_triangle_normal=True); P, N = np.asarray(pc.points), np.asarray(pc.normals)
C = np.stack([f["T"][:3, 3] for f in K]); c0 = C.mean(0); fx, fy, cx, cy = DEFAULT_K; see = np.zeros((len(P), len(K)), bool)
for k, f in enumerate(K):
    D = np.asarray(o3d.io.read_image(f["depth"])).astype(float) / 5000.0; T = np.linalg.inv(f["T"]); Q = P @ T[:3, :3].T + T[:3, 3]; z = Q[:, 2]; u = np.round(fx * Q[:, 0] / np.maximum(z, 1e-6) + cx).astype(int); w = np.round(fy * Q[:, 1] / np.maximum(z, 1e-6) + cy).astype(int)
    ok = (z > 0.1) & (u >= 0) & (u < D.shape[1]) & (w >= 0) & (w < D.shape[0]); d = np.zeros(len(P)); d[ok] = D[w[ok], u[ok]]; see[:, k] = ok & (d > 0) & (np.abs(d - z) < 0.05)
proj = N @ (C - c0).T; n = see.sum(1); g = n > 0                         # n . (c_k - mean c) for every point and camera
allp = float(np.sqrt((proj ** 2).mean())); vis = float(np.sqrt(((proj ** 2) * see).sum(1)[g].sum() / n[g].sum())); per = float(np.sqrt((((proj ** 2) * see).sum(1)[g] / n[g]).mean())); mean = float(np.sqrt((((proj * see).sum(1)[g] / n[g]) ** 2).mean()))
o = dict(tag=tag, sigma_all=allp, sigma_visible=per, sigma_visible_pairs=vis, sigma_mean_of_visible=mean, cameras_per_point=float(np.median(n[g])), stored_sigma=E["sigma_n"], ratio={})
for key, sg in (("all", E["sigma_n"]), ("visible", per), ("mean", mean)):
    o["ratio"][key] = [round(float(np.hypot(abs(1 / r["s"] - 1) * sg, E["floor"]) / r["rmse"]), 2) for r in E["rows"]]
print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k not in ("tag",)}); json.dump(o, open(f"{H}/out/e2b_{tag}.json", "w"), indent=1)
