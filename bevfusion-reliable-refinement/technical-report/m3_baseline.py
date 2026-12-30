#!/usr/bin/env python3
"""M3: the public detector on the two validation scenes of nuScenes mini: scores, classes without objects, the highest possible scores, and the noise of the scores. Usage: m3_baseline.py
Writes out/m3_baseline.json."""
from m_eval import *
pred = [(torch.load(f"{WORK}/val_clean/{i:03d}.pt")) for i in range(81)]; e = devkit([(p["boxes"], p["scores"], p["box_labels"]) for p in pred]); o = official(e); T = Table(e); s = T.score(); print("official", o["mAP"], o["NDS"], o["errors"]); print("own     ", s["mAP"], s["NDS"], s["errors"])
assert abs(o["mAP"] - s["mAP"]) < 1e-9 and abs(o["NDS"] - s["NDS"]) < 1e-9, (o["mAP"] - s["mAP"], o["NDS"] - s["NDS"])
npos = {c: int(T.npos[i].sum()) for i, c in enumerate(CLASSES)}; print("objects inside the evaluation range", npos)
# the best possible result: the true boxes themselves with score 1 (only boxes with at least one laser or radar point, because the official score leaves out the others)
from mmengine import load
from m2_data import LABEL, check_classes
perfect = []; I = load(f"{NUS}/nuscenes_infos_val.pkl"); check_classes(I["metainfo"])
for d in I["data_list"]:
    b = [(q["bbox_3d"] + (q["velocity"] if np.isfinite(q["velocity"]).all() else [0, 0]), LABEL[q["bbox_label_3d"]]) for q in d["instances"] if q["bbox_label_3d"] >= 0 and q["num_lidar_pts"] + q["num_radar_pts"] > 0]; perfect.append((torch.tensor([x for x, _ in b], dtype=torch.float32), torch.ones(len(b)), torch.tensor([y for _, y in b])))
for b, _, _ in perfect: b[:, 2] -= b[:, 5] / 2      # the files give the centre of the box, the LiDAR boxes of the library use the centre of the lower face
ep = devkit(perfect); op = official(ep); print("true boxes as predictions: mAP", op["mAP"], "NDS", op["NDS"], op["errors"])
rng = np.random.default_rng(20261229); scene = np.array([nusc().get("sample", t)["scene_token"] for t in T.tokens]); S = sorted(set(scene)); names = [nusc().get("scene", t)["name"] for t in S]; B = []
for _ in range(2000):
    w = np.zeros(81)
    for q in S: k = np.flatnonzero(scene == q); L = 8; n = int(np.ceil(len(k) / L)); st = rng.integers(0, len(k), n); np.add.at(w, k[(st[:, None] + np.arange(L)).ravel()[: len(k)] % len(k)], 1)       # blocks of 8 frames (4 s), because neighbouring frames show the same objects
    r = T.score(w); B.append((r["mAP"], r["NDS"]))
B = np.array(B); per = {n: T.score((scene == q) * 1.0) for n, q in zip(names, S)}
print("noise from the choice of the frames (sd): mAP", B[:, 0].std(), "NDS", B[:, 1].std(), "95% mAP", np.percentile(B[:, 0], [2.5, 97.5]), "NDS", np.percentile(B[:, 1], [2.5, 97.5])); print({n: (round(r["mAP"], 3), round(r["NDS"], 3)) for n, r in per.items()})
json.dump(dict(official=o, objects=npos, best_possible=op, boot_sd=dict(mAP=float(B[:, 0].std()), NDS=float(B[:, 1].std())), boot95=dict(mAP=np.percentile(B[:, 0], [2.5, 97.5]).tolist(), NDS=np.percentile(B[:, 1], [2.5, 97.5]).tolist()), scenes={n: dict(frames=int((scene == q).sum()), mAP=per[n]["mAP"], NDS=per[n]["NDS"], objects={c: int(T.npos[i][scene == q].sum()) for i, c in enumerate(CLASSES)}) for n, q in zip(names, S)}), open(f"{H}/out/m3_baseline.json", "w"), indent=1)
