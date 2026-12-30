#!/usr/bin/env python3
"""E1b: how much does the depth odometry depend on its start value?
For every pair the odometry is started at the true motion with its translation multiplied by u (plus the same small pose noise as in E1).
A learned trajectory with true scale factor s corresponds to u = 1/s; a second start 15% longer corresponds to u = 1.15/s.
All estimators are formed later from the stored motions (e1b_analyse.py). Usage: e1b_start_dependence.py <sequence | desk13> <u>"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
H = os.path.dirname(os.path.abspath(__file__)); name, u = sys.argv[1], float(sys.argv[2])
if name == "desk13":
    v = json.load(open(f"{H}/project_results/rgbd_metric_scale.json"))["pair_results"]
    S = Seq("freiburg1_desk"); K = S.at(sorted({p["source_timestamp"] for p in v} | {p["target_timestamp"] for p in v}))
else:
    S = Seq(name); K = S.keyframes()[:25]
rng = np.random.default_rng(zlib.crc32(name.encode())); im = [rgbd(f) for f in K]; cam = camera(); rows = []
P = [(i, i + g, g) for g in (1, 2) for i in range(len(K) - g)]
N = [(Rotation.from_rotvec(np.radians(0.5) * rng.normal(size=3)).as_matrix(), 0.02 * rng.normal(size=3)) for _ in P]
for (i, j, g), (dR, dt) in zip(P, N):
    G = np.linalg.inv(K[j]["T"]) @ K[i]["T"]; A = G.copy(); b = float(np.linalg.norm(G[:3, 3])); A[:3, :3] = dR @ G[:3, :3]; A[:3, 3] = G[:3, 3] + b * dt
    E = A.copy(); E[:3, 3] *= u; ok, M, info = o3d.pipelines.odometry.compute_rgbd_odometry(im[i], im[j], cam, E, JAC, OPT); M = np.asarray(M)
    fin = bool(np.isfinite(M).all()); rows.append(dict(i=i, j=j, gap=g, success=bool(ok) and fin, G=G.tolist(), A=A.tolist(), M=M.tolist() if fin else None, info=float(np.trace(np.asarray(info)))))
os.makedirs(f"{H}/out/e1b", exist_ok=True); json.dump(dict(sequence=name, u=u, keyframes=len(K), rows=rows), open(f"{H}/out/e1b/{name}_{u:.4f}.json", "w"))
print(name, u, len(rows), flush=True)
