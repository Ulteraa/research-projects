#!/usr/bin/env python3
"""X9: camera errors on the twelve photos of the project (Courtyard) after the best similarity, as in the project's own evaluation (needs X2, X3, X4 for the set p12).
Usage: x9_cameras_p12.py [recorded eth3d_camera_pose_evaluation.json of the project]. Writes out/x9_cameras_p12.json."""
from exlib import *
S = Scene("courtyard"); out = {}


def rep(tag, R, t, ix):
    C, Cg = -np.einsum("nji,nj->ni", R, t), -np.einsum("nji,nj->ni", S.R[ix], S.t[ix]); s, Q, T = sim3(C, Cg); e = 100 * np.linalg.norm(s * C @ Q.T + T - Cg, axis=1); rot = angle(R @ Q.T @ np.transpose(S.R[ix], (0, 2, 1)))
    p = pair_errors(R, t, S.R[ix], S.t[ix], np.ones(len(ix), bool)); out[tag] = dict(photos=len(ix), centre_rmse_cm=float(np.sqrt((e ** 2).mean())), centre_median_cm=float(np.median(e)), centre_max_cm=float(e.max()), rotation_mean_deg=float(rot.mean()), pair_rotation_deg=float(np.median(p[:, 0])), pair_direction_deg=float(np.median(p[:, 1])))


for tag, name in (("p12", "network, full frame"), ("p12sq", "network, padded square")):
    d = dict(np.load(f"{WORK}/vggt/courtyard_{tag}.npz")); rep(name, d["extrinsic"][:, :, :3].astype(float), d["extrinsic"][:, :, 3].astype(float), d["index"])
x3, x4 = (json.load(open(f"{H}/out/x{k}_courtyard.json"))["p12"] for k in (3, 4)); ix = np.array(x4["images"]); rep("hybrid", np.array(x4["R"]), np.array(x4["t"]), ix); q = {r["name"]: r for r in x3["registered"]}; jx = np.array([i for i in ix if S.names[i] in q])
rep("classical", np.array([q[S.names[i]]["R"] for i in jx]), np.array([q[S.names[i]]["t"] for i in jx]), jx)
if len(sys.argv) > 1:
    for k, v in json.load(open(sys.argv[1]))["models"].items(): out["recorded " + k] = dict(photos=v["common_images"], centre_rmse_cm=100 * v["translation_rmse"], centre_median_cm=100 * v["translation_median"], centre_max_cm=100 * v["translation_max"], rotation_mean_deg=v["rotation_mean_degrees"])
for k, v in out.items(): print(f"{k:26s}", {a: round(b, 3) for a, b in v.items()})
json.dump(out, open(f"{H}/out/x9_cameras_p12.json", "w"), indent=1)
