#!/usr/bin/env python3
"""E4: look at the accepted opening in the colour images.

The project stores the opening in the frame of the motion-capture system (the map was laid onto it with a rigid
alignment). The rectangle is projected into the colour frames with the motion-capture poses."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
import cv2
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(f"{H}/project_results/structured_room.json"))
b = J["room"]["bounds_manhattan"]; a = J["coordinate_frames"]["manhattan_angle_rad"]; o = J["openings"]["accepted_probable_openings"][0]
W = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
def world(x, y, z): return np.array([*(W @ np.array([x, y])), z])
print("corner check", world(b["x_min_m"], b["y_min_m"], 0)[:2], J["room"]["corners_world"][0])
R = [world(x, b["y_min_m"], z) for x, z in ((o["tangent_start_m"], o["bottom_z_m"]), (o["tangent_end_m"], o["bottom_z_m"]), (o["tangent_end_m"], o["top_z_m"]), (o["tangent_start_m"], o["top_z_m"]))]
wall = [world(x, b["y_min_m"], z) for x, z in ((b["x_min_m"], b["floor_z_m"]), (b["x_max_m"], b["floor_z_m"]), (b["x_max_m"], b["ceiling_z_m"]), (b["x_min_m"], b["ceiling_z_m"]))]
print("opening corners (world):", np.round(R, 2).tolist())
fx, fy, cx, cy = CALIB_K["1"]
def proj(P, T):
    p = np.linalg.inv(T) @ np.append(P, 1.0); return (fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy, p[2])
hits = []
for seq in sys.argv[1:] or ["freiburg1_room"]:
    S = Seq(seq)
    for i, f in enumerate(S.frames):
        q = np.array([proj(P, f["T"]) for P in R])
        if (q[:, 2] > 0.3).all() and (q[:, 0] > 5).all() and (q[:, 0] < 635).all() and (q[:, 1] > 5).all() and (q[:, 1] < 475).all():
            A = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
            hits.append((A, seq, i, f, q))
hits.sort(key=lambda h: -h[0]); print(len(hits), "frames contain the whole rectangle")
pick, used = [], []
for h in hits:
    if all(h[1] != u[1] or abs(h[2] - u[2]) > 25 for u in used):
        used.append(h); pick.append(h)
    if len(pick) == 6: break
tiles = []
for A, seq, i, f, q in pick:
    im = cv2.imread(f["rgb"]); d = cv2.imread(f["depth"], -1).astype(float) / 5000
    cv2.polylines(im, [np.int32(np.round(q[:, :2]))], True, (0, 0, 255), 2)
    m = np.zeros(d.shape, np.uint8); cv2.fillPoly(m, [np.int32(np.round(q[:, :2]))], 1); v = d[(m > 0)]
    exp = q[:, 2].mean(); val = v[v > 0]
    print(f"{seq} frame {i} area {A:.0f} px, wall depth expected {exp:.2f} m, measured median {np.median(val) if len(val) else float('nan'):.2f} m, valid {100*len(val)/max(len(v),1):.0f}%, beyond wall by 0.18 m: {100*(val>exp+0.18).mean() if len(val) else 0:.0f}%")
    tiles.append(im)
while len(tiles) < 6: tiles.append(np.zeros((480, 640, 3), np.uint8))
cv2.imwrite(f"{H}/out/e4_opening_frames.png", cv2.resize(np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
