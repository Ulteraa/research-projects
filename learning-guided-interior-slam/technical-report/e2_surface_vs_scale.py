#!/usr/bin/env python3
"""E2: surface error as a function of the scale error alone, on real depth images.

True poses, translations divided by s, laid onto the true path with a rigid alignment, fused and compared with the
fusion under the true poses, with the project's metric. Usage: e2_surface_vs_scale.py <sequence> [desk13]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
H = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]; S = Seq(name)
if len(sys.argv) > 2:
    v = json.load(open(f"{H}/project_results/rgbd_metric_scale.json"))["pair_results"]
    K = S.at(sorted({p["source_timestamp"] for p in v} | {p["target_timestamp"] for p in v})); tag = "desk13"
else:
    K = S.keyframes()[:40]; tag = name
C = np.stack([f["T"][:3, 3] for f in K]); sig = float(np.sqrt(((C - C.mean(0)) ** 2).sum(1).mean()))
ref = fuse(K, [f["T"] for f in K]); floor = [surface(sample(ref, 10_000 + k), sample(ref, 40_000 + k)) for k in range(3)]
nr = np.asarray(ref.vertex_normals); n2 = nr.T @ nr / len(nr); Sc = (C - C.mean(0)).T @ (C - C.mean(0)) / len(C)
proj = float(np.sqrt(np.trace(n2 @ Sc)))                                  # RMS of n.(c - mean c) over surface normals
out = dict(tag=tag, keyframes=len(K), sigma_c=sig, sigma_n=proj, floor=float(np.mean([f["rmse"] for f in floor])), rows=[])
for s in (0.80, 0.85, 0.90, 0.95, 0.98, 1.02, 1.05, 1.10, 1.113, 1.15, 1.20, 1.25):
    X = C / s; _, R, t, ate = rigid(X, C); T = []
    for f in K:
        A = np.eye(4); A[:3, :3] = R @ f["T"][:3, :3]; A[:3, 3] = R @ (f["T"][:3, 3] / s) + t; T.append(A)
    m = fuse(K, T); r = [surface(sample(m, 20_000 + k), sample(ref, 10_000 + k)) for k in range(3)]
    d = {k: float(np.mean([x[k] for x in r])) for k in r[0]}; d.update(s=s, ate=ate); out["rows"].append(d)
    print(f"{tag:32s} s={s:.3f} ate={100*ate:6.2f} cm surface rmse={100*d['rmse']:5.2f} median={100*d['median']:5.2f} within2={100*d['in2']:5.1f}%", flush=True)
json.dump(out, open(f"{H}/out/e2_{tag}.json", "w"), indent=1)
print(f"{tag}: {len(K)} keyframes, sigma_c={sig:.3f} m, sigma_n={proj:.3f} m, sampling floor={100*out['floor']:.2f} cm")
