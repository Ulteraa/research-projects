#!/usr/bin/env python3
"""M5: how far away does the recorded refinement head read? For all cells of the map and for the true objects of the validation scenes. Writes out/m5_mirror.json (with one frame for the figure)."""
import json, os, pickle
import numpy as np
NUS = os.environ["NUS"]; H = os.path.dirname(os.path.abspath(__file__)); u, v = np.meshgrid(np.arange(180) + .5, np.arange(180) + .5, indexing="ij"); off = lambda u, v: np.sqrt(2 * (u - v) ** 2 + 0.5) * 0.6
near = lambda u, v: (np.abs(v - u + .5) <= 2.5) & (np.abs(u - v + .5) <= 2.5); L = pickle.load(open(f"{NUS}/nuscenes_infos_val.pkl", "rb"))["data_list"]; D, N, F = [], [], []
for i, d in enumerate(L):
    b = np.array([q["bbox_3d"] for q in d["instances"] if q["bbox_label_3d"] >= 0 and q["bbox_3d_isvalid"]]).reshape(-1, 7); b = b[(np.abs(b[:, :2]) < 54).all(1)]; a, c = (b[:, 0] + 54) / .6, (b[:, 1] + 54) / .6; D += off(a, c).tolist(); N += near(a, c).tolist(); F.append(b)
k = 20; out = dict(cells=int(near(u, v).sum()), cells_share=float(near(u, v).mean()), mean_m_map=float(off(u, v).mean()), objects=len(D), mean_m_objects=float(np.mean(D)), median_m_objects=float(np.median(D)), objects_touched=float(np.mean(N)), frame=k, boxes=F[k][:, [0, 1, 3, 4, 6]].round(3).tolist()); json.dump(out, open(f"{H}/out/m5_mirror.json", "w")); print({k: v for k, v in out.items() if k != "boxes"}, len(F[k]))
