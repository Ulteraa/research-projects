#!/usr/bin/env python3
"""M0: one sample through our version of the detector; checks of the two replaced steps."""
import time
from bev_model import *
m, c = build(6); d = dataset("val"); print("samples", len(d))
# the two replaced steps against direct loops
rng = np.random.default_rng(0); p = torch.from_numpy(np.c_[rng.uniform(-3, 3, (4000, 2)), rng.uniform(-5, 3, 4000), rng.random((4000, 2))].astype(np.float32)); V, Q, N = torch.zeros(5000, 3, 5), torch.zeros(5000, 3, dtype=torch.int), torch.zeros(5000, dtype=torch.int)
n = hard_voxelize(p, V, Q, N, [0.5, 0.5, 1.0], [-2, -2, -5, 2, 2, 3], 3, 5000, 3, True); seen, vox = {}, []
for r in p.numpy():
    q = tuple(int(np.floor(np.float32((r[a] - o) / s))) for a, (o, s) in enumerate(((-2, 0.5), (-2, 0.5), (-5, 1.0))))
    if min(q) < 0 or q[0] > 7 or q[1] > 7 or q[2] > 7: continue
    if q not in seen: seen[q] = len(vox); vox.append([])
    if len(vox[seen[q]]) < 3: vox[seen[q]].append(r)
print("voxels", n, len(vox), "same cells", all(tuple(Q[i].tolist()) == k for k, i in seen.items()), "largest difference", max(float(np.abs(V[i, :len(v)].numpy() - np.array(v)).max()) for i, v in enumerate(vox)), "counts", all(int(N[i]) == len(v) for i, v in enumerate(vox)))
f = torch.randn(500, 4, dtype=torch.float64); k = torch.from_numpy(np.c_[rng.integers(0, 5, 500), rng.integers(0, 6, 500), rng.integers(0, 2, 500), rng.integers(0, 2, 500)]); o = bev_pool(f, k, 2, 2, 5, 6); g = torch.zeros(2, 4, 2, 5, 6, dtype=torch.float64)
for a, b in zip(f, k): g[b[3], :, b[2], b[0], b[1]] += a
print("map sums differ by", float((o - g).abs().max()), tuple(o.shape))
from mmengine.dataset import pseudo_collate
torch.set_grad_enabled(False)
for i in (0, 40):
    x = d[i]; t = time.time(); y = m.data_preprocessor(pseudo_collate([x]), False); r = m.predict(y["inputs"], y["data_samples"])[0].pred_instances_3d; g = d.get_data_info(i)["ann_info"] if "ann_info" in d.get_data_info(i) else None; s = r.scores_3d; print(f"sample {i}: {time.time()-t:.1f} s, boxes over 0.3: {int((s > 0.3).sum())}"); b = r.bboxes_3d.tensor[s > 0.3]; l = r.labels_3d[s > 0.3]
    for q in range(min(8, len(b))): print("   ", CLASSES[int(l[q])], round(float(s[s > 0.3][q]), 2), np.round(b[q].numpy(), 2))
