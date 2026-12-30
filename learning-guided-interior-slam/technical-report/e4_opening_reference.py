#!/usr/bin/env python3
"""E4b: is the accepted opening a real opening? Rays through the wall in the reference map fused from all nine freiburg1 recordings."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(f"{H}/project_results/structured_room.json")); b = J["room"]["bounds_manhattan"]; a = J["coordinate_frames"]["manhattan_angle_rad"]
W = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); o = J["openings"]["accepted_probable_openings"][0]; print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if not isinstance(v, (list, dict))})
m = o3d.io.read_triangle_mesh(f"{H}/out/ref_room.ply"); S = o3d.t.geometry.RaycastingScene(); S.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
c = 0.05; X = np.arange(b["x_min_m"], b["x_max_m"], c) + c / 2; Z = np.arange(b["floor_z_m"], b["ceiling_z_m"], c) + c / 2; back = 0.45
x, z = np.meshgrid(X, Z); P = np.stack([x.ravel(), np.full(x.size, b["y_min_m"] + back)], 1) @ W.T; d = W @ np.array([0.0, -1.0])
rays = np.concatenate([P, z.reshape(-1, 1), np.tile([d[0], d[1], 0.0], (x.size, 1))], 1).astype(np.float32)
t = S.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(x.shape) - back                    # distance behind the project's fitted wall plane
q = (X >= o["tangent_start_m"]) & (X <= o["tangent_end_m"]); r = (Z >= o["bottom_z_m"]) & (Z <= o["top_z_m"]); T = t[np.ix_(r, q)]; f = np.isfinite(T)
print("rectangle cells %d; first surface behind the plane: median %.2f m, p10 %.2f, p90 %.2f; deeper than 0.18 m: %.1f%%; no surface: %.1f%%" % (T.size, np.median(T[f]), *np.percentile(T[f], [10, 90]), 100 * np.mean(T > 0.18), 100 * np.mean(~f)))
rest = ~(r[:, None] & q[None]); tr = t[rest]; fr = np.isfinite(tr); print("rest of the wall: median %.2f m, no surface %.1f%%, deeper than 0.18 m (same rule: no surface counts as deeper) %.1f%%" % (np.median(tr[fr]), 100 * np.mean(~fr), 100 * np.mean(tr > 0.18)))
col = np.array([[np.mean(np.isfinite(t[r, i]) & (t[r, i] > 0.18)), np.nanmedian(np.where(np.isfinite(t[r, i]), t[r, i], np.nan))] for i in range(len(X))]); run = [round(float(X[i]), 2) for i in range(len(X)) if col[i, 0] >= 0.6]; print("columns where at least 60% of the opening's height band is deeper than 0.18 m:", run)
np.savez(f"{H}/out/e4_wall_depth.npz", t=t, X=X, Z=Z, rect=[o["tangent_start_m"], o["tangent_end_m"], o["bottom_z_m"], o["top_z_m"]])
json.dump(dict(cells=int(T.size), median=float(np.median(T[f])), p10=float(np.percentile(T[f], 10)), p90=float(np.percentile(T[f], 90)), deeper=float(np.mean(T > 0.18)), none=float(np.mean(~f)), rest_median=float(np.median(tr[fr])), rest_none=float(np.mean(~fr)), rest_deeper=float(np.mean(tr > 0.18)), columns=run), open(f"{H}/out/e4_opening_reference.json", "w"))
fig, ax = plt.subplots(figsize=(11, 5.4)); im = ax.imshow(np.clip(t, -.45, .9), origin="lower", extent=[X[0] - c / 2, X[-1] + c / 2, Z[0] - c / 2, Z[-1] + c / 2], cmap="RdBu_r", vmin=-.9, vmax=.9); fig.colorbar(im)
R = [o["tangent_start_m"], o["tangent_end_m"], o["bottom_z_m"], o["top_z_m"]]; ax.plot([R[0], R[1], R[1], R[0], R[0]], [R[2], R[2], R[3], R[3], R[2]], "k-", lw=2); ax.set_aspect("equal"); plt.tight_layout(); plt.savefig(f"{H}/out/e4_wall_depth.png", dpi=75)
from scipy import ndimage as nd
L, n = nd.label(~np.isfinite(t) | (t > 0.18)); ids = [i for i in np.unique(L[np.ix_(r, q)]) if i]; i = max(ids, key=lambda k: (L[np.ix_(r, q)] == k).sum()); C = L == i; zz, xx = np.where(C)
core = nd.binary_opening(C, np.ones((5, 5))); L2, _ = nd.label(core); k = np.bincount(L2[np.ix_(r, q)].ravel())[1:].argmax() + 1; zz, xx = np.where(L2 == k)
D = json.load(open(f"{H}/out/e4_opening_reference.json")); D.update(component_area=float((L2 == k).sum() * c * c), component_x=[float(X[xx.min()] - c / 2), float(X[xx.max()] + c / 2)], component_z=[float(Z[zz.min()] - c / 2), float(Z[zz.max()] + c / 2)], rect_inside=float(np.mean(C[np.ix_(r, q)])))
json.dump(D, open(f"{H}/out/e4_opening_reference.json", "w"), indent=1); print({k: v for k, v in D.items() if k != "columns"})
for lo in np.arange(0.3, 2.8, 0.25):
    band = (Z >= lo) & (Z < lo + 0.25); s = [round(float(X[i]), 2) for i in np.where((L2 == k)[band].mean(0) > 0.5)[0]]; print("height %.2f-%.2f: open from %s to %s" % (lo, lo + .25, s[0] if s else None, s[-1] if s else None))
