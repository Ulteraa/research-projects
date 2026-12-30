#!/usr/bin/env python3
"""E4c: the accepted opening in one colour frame of freiburg1_room and the depth relative to the fitted wall plane."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
import cv2
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(f"{H}/project_results/structured_room.json")); b = J["room"]["bounds_manhattan"]; a = J["coordinate_frames"]["manhattan_angle_rad"]
W = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); fx, fy, cx, cy = CALIB_K["1"]; o = J["openings"]["accepted_probable_openings"][0]; S = Seq("freiburg1_room"); f = S.frames[391]; print(f["rgb"])
im = cv2.imread(f["rgb"]); d = cv2.imread(f["depth"], -1).astype(np.float32) / 5000


def proj(x, z):
    p = np.linalg.inv(f["T"]) @ np.array([*(W @ np.array([x, b["y_min_m"]])), z, 1.0]); return [fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy]


q = np.int32([proj(x, z) for x, z in ((o["tangent_start_m"], o["bottom_z_m"]), (o["tangent_end_m"], o["bottom_z_m"]), (o["tangent_end_m"], o["top_z_m"]), (o["tangent_start_m"], o["top_z_m"]))])
v, u = np.mgrid[0:480, 0:640]; X = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d, np.ones_like(d)], -1) @ f["T"].T; behind = b["y_min_m"] - (X[..., :2] @ W)[..., 1]; ok = d > 0
c = np.full((480, 640, 3), 205, np.uint8)
for k, col in ((np.abs(behind) <= 0.08, (0x94, 0xb8, 0x00)), (behind > 0.08, (0xc4, 0x6c, 0x2a)), (behind < -0.08, (0x8a, 0x88, 0xf2))):
    c[ok & k] = col
for img, col in ((im, (0x30, 0x72, 0xf4)), (c, (25, 25, 25))):
    cv2.polylines(img, [q], True, col, 4, cv2.LINE_AA)
gap = np.full((480, 14, 3), 255, np.uint8); cv2.imwrite(f"{H}/../figures/opening.jpg", np.hstack([im, gap, c]), [cv2.IMWRITE_JPEG_QUALITY, 90])
