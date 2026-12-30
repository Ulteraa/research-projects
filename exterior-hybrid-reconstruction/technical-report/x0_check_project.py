#!/usr/bin/env python3
"""X0: VGGT on the CPU against the camera errors that the project recorded for the same 12 photos. Usage: x0_check_project.py <courtyard12.npz>"""
from exlib import *
d = np.load(sys.argv[1]); S = Scene("courtyard"); ix = [S.names.index(n) for n in d["names"]]; E = d["extrinsic"]; C = np.stack([-e[:, :3].T @ e[:, 3] for e in E]); s, R, t, e = centre_error(C, S.C[ix]); dR = np.array([angle(E[k][:, :3] @ R.T @ S.R[i].T) for k, i in enumerate(ix)])
print(f"CPU run: scale {s:.3f}, centres RMSE {100*np.sqrt((e**2).mean()):.2f} median {100*np.median(e):.2f} max {100*e.max():.2f} cm, rotation mean {dR.mean():.2f} deg, path diameter {max(np.linalg.norm(a-b) for a in S.C[ix] for b in S.C[ix]):.3f} m")
p = json.load(open(f"{H}/project_results/milestone1_12views/eth3d_camera_pose_evaluation.json")); print(json.dumps(p, indent=0)[:2500])
