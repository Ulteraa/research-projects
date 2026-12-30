#!/usr/bin/env python3
"""E1: how exact is the depth-based scale when the true scale is known?

Motion-capture poses stand in for a learned trajectory. Their translations are divided by a known factor s, a small
pose noise is added (0.5 degrees and 2% of the baseline per axis), and the project's estimator has to return the factor.
  default      the project's estimator: the odometry starts at the (wrongly scaled) SLAM motion
  second       the first estimate rescales the start value, then all pairs are measured again
  calibrated   one pass with the calibrated intrinsics instead of the data set's default values (s = 1 and 1.113)
Usage: e1_scale_controlled.py <sequence | desk13> <s>"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
H = os.path.dirname(os.path.abspath(__file__)); name, s = sys.argv[1], float(sys.argv[2])
if name == "desk13":                                    # the 13 keyframes of the recorded project run
    v = json.load(open(f"{H}/project_results/rgbd_metric_scale.json"))["pair_results"]
    S = Seq("freiburg1_desk"); K = S.at(sorted({p["source_timestamp"] for p in v} | {p["target_timestamp"] for p in v}))
else:
    S = Seq(name); K = S.keyframes()[:25]
rng = np.random.default_rng(zlib.crc32(name.encode())); im = [rgbd(f) for f in K]
P = [(i, i + g, g) for g in (1, 2) for i in range(len(K) - g)]
N = [(Rotation.from_rotvec(np.radians(0.5) * rng.normal(size=3)).as_matrix(), 0.02 * rng.normal(size=3)) for _ in P]


def one_pass(cam, start):
    rows = []
    for (i, j, g), (dR, dt) in zip(P, N):
        G = np.linalg.inv(K[j]["T"]) @ K[i]["T"]; E = G.copy(); b = float(np.linalg.norm(G[:3, 3]))
        E[:3, :3] = dR @ G[:3, :3]; E[:3, 3] = (G[:3, 3] + b * dt) / s * start
        r = pair_scale(im[i], im[j], cam, E); d = dict(i=i, j=j, gap=g, bgt=b, ok=False)
        if r is not None:
            M = r.pop("M"); d.update(r, terr=float(np.linalg.norm(M[:3, 3] - G[:3, 3])))
        rows.append(d)
    ok = [r for r in rows if r["ok"]]; g, n = robust_scale([r["q"] for r in ok]); out = dict(ratio=g * start / s, accepted=len(ok), inliers=n)
    for gap in (1, 2):
        out[f"gap{gap}"] = robust_scale([r["q"] for r in ok if r["gap"] == gap])[0] * start / s
    return out, rows, g * start


res = dict(sequence=name, s=s, keyframes=len(K), pairs=len(P), median_baseline=float(np.median([np.linalg.norm((np.linalg.inv(K[j]["T"]) @ K[i]["T"])[:3, 3]) for i, j, _ in P])))
res["default"], res["rows"], g = one_pass(camera(), 1.0)
res["second"], _, _ = one_pass(camera(), g if np.isfinite(g) else 1.0)
if s in (1.0, 1.113):
    res["calibrated"], _, _ = one_pass(camera(CALIB_K[S.cam]), 1.0)
json.dump(res, open(f"{H}/out/e1/{name}_{s:.3f}.json", "w"), indent=1)
print(f"{name:34s} s={s:.3f} K={len(K)} " + "  ".join(f"{k}: {res[k]['ratio']:.4f} (gap1 {res[k]['gap1']:.3f} gap2 {res[k]['gap2']:.3f}, {res[k]['accepted']}/{len(P)})" for k in ("default", "second", "calibrated") if k in res), flush=True)
