#!/usr/bin/env python3
"""E6a: index files in the TUM format for the recordings of ICL-NUIM (Handa et al., ICRA 2014), so that all other scripts can read them without a change.
The camera of ICL-NUIM has its y axis upwards (the focal length in y is negative), and y is also the vertical axis of its world. Here the paths are written for the usual camera (y downwards) and for a world with z upwards.
Both steps together are a change of coordinates: distances, angles and the metric scale stay the same.
Usage: e6_prepare.py <folder with the unpacked archives living_room_traj0n ... traj3n> <output folder>
Afterwards: TUM_DATA=<output folder>  CAMERA_K=481.2,480.0,319.5,239.5"""
import os, sys
import numpy as np
from scipy.spatial.transform import Rotation
SRC, DST = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); FLIP, UP = np.diag([1.0, -1.0, 1.0]), np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
for room, folder in (("living", "living_room_traj{}n"), ("office", "traj{}n")):
    for i in range(4):
        src, name = f"{SRC}/{folder.format(i)}", f"icl_{room}_{i}"
        if not os.path.isdir(src): print("missing:", src); continue
        path = [f for f in os.listdir(src) if f.endswith(".gt.freiburg")]; assert len(path) == 1, path
        G = {int(float(v[0])): np.array(v[1:8], float) for v in (x.split() for x in open(f"{src}/{path[0]}")) if len(v) >= 8}; pairs = [x.split() for x in open(f"{src}/associations.txt") if x.strip()]
        out = f"{DST}/rgbd_dataset_{name}"; os.makedirs(out, exist_ok=True); rgb, dep, gt = [], [], []
        for d in ("rgb", "depth"):
            if not os.path.lexists(f"{out}/{d}"): os.symlink(f"{src}/{d}", f"{out}/{d}")
        for k, depth, _, colour in pairs:
            k = int(k)
            if k not in G: continue                                       # image 0 has no pose
            R, t = Rotation.from_quat(G[k][3:]).as_matrix(), G[k][:3]; R, t = UP @ FLIP @ R @ FLIP, UP @ FLIP @ t; assert abs(np.linalg.det(R) - 1) < 1e-6; q = Rotation.from_matrix(R).as_quat(); s = f"{k / 30:.6f}"
            assert os.path.exists(f"{src}/{colour}") and os.path.exists(f"{src}/{depth}"); rgb.append(f"{s} {colour}"); dep.append(f"{s} {depth}"); gt.append(s + " " + " ".join(f"{v:.8f}" for v in (*t, *q)))
        for f, L in (("rgb", rgb), ("depth", dep), ("groundtruth", gt)): open(f"{out}/{f}.txt", "w").write("\n".join(L) + "\n")
        p = np.array([x.split()[1:4] for x in gt], float); print(f"{name}: {len(rgb)} images, path of {np.linalg.norm(np.diff(p, axis=0), axis=1).sum():.2f} m, height of the camera {p[:, 2].min():.2f} to {p[:, 2].max():.2f} m")
