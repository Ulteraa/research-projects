#!/usr/bin/env python3
"""M1: run the public detector on all samples and keep what the later tests need. Usage: m1_features.py <train|val> <condition> <threads> [store: all|head]
Conditions change the raw input: clean; cam_black (all six images black); cam_front (the three front images black); lidar_front (no laser points in the front 120 degrees);
lidar_beams (one of eight laser rings, all sweeps); lidar_off (no point beyond 2 m); yaw2 (the cameras are thought to be turned by 2 degrees).
M1_EVERY=2 in the environment takes only every second frame (used for the later part of the training frames and for all changed inputs).
Per sample in $BEV_WORK/<split>_<condition>/<i>.pt: raw head output, proposals, query features, shared map (half precision) and, for "all", the camera map and the laser map before fusion."""
import time
from bev_model import *
from mmengine.dataset import pseudo_collate
split, cond, th = sys.argv[1], sys.argv[2], int(sys.argv[3]); store = sys.argv[4] if len(sys.argv) > 4 else "head"; out = f"{WORK}/{split}_{cond}"; os.makedirs(out, exist_ok=True)


def corrupt(x, cond):
    """x = one prepared sample (images 6x3xHxW, points Nx5: x forward? no: x right, y forward in the LiDAR frame of nuScenes)."""
    im, p = x["inputs"]["img"], x["inputs"]["points"]; meta = x["data_samples"].metainfo
    if cond == "cam_black": im = [i * 0 for i in im] if isinstance(im, list) else im * 0
    if cond == "cam_front": im = (torch.stack(im) if isinstance(im, list) else im.clone()); im[:3] = 0            # order: front, front right, front left, back, back left, back right
    if cond == "lidar_front": a = torch.rad2deg(torch.atan2(p[:, 0], p[:, 1])).abs(); p = p[a > 60]
    if cond == "lidar_off": p = p[(p[:, :2].norm(dim=1) < 2)]
    if cond == "lidar_beams": e = torch.rad2deg(torch.atan2(p[:, 2], p[:, :2].norm(dim=1))); ring = torch.round((e + 30.67) / 1.334).long(); p = p[ring % 8 == 4]      # the rings of the 32-beam scanner by elevation
    if cond == "yaw2":
        c, s = np.cos(np.radians(2)), np.sin(np.radians(2)); Q = np.eye(4); Q[:2, :2] = [[c, -s], [s, c]]; meta["cam2lidar"] = np.stack([Q @ np.array(a) for a in meta["cam2lidar"]]); meta["lidar2img"] = np.stack([np.array(a) @ np.linalg.inv(Q) for a in meta["lidar2img"]]); x["data_samples"].set_metainfo(meta)
    x["inputs"]["img"], x["inputs"]["points"] = im, p; return x


if __name__ == "__main__":
    m, c = build(th); d = dataset(split); h = m.bbox_head; keep = {}; T0 = time.time(); n = 0
    h.shared_conv.register_forward_hook(lambda a, i, o: keep.update(shared=o)); h.decoder[0].register_forward_hook(lambda a, i, k, o: keep.update(query=o, pos=k["query_pos"]), with_kwargs=True); m.fusion_layer.register_forward_hook(lambda a, i, o: keep.update(img=i[0][0], pts=i[0][1])); h.prediction_heads[0].register_forward_hook(lambda a, i, o: keep.update(base={k: v.clone() for k, v in o.items()}))
    with torch.no_grad():
        for i in range(len(d)):
            f = f"{out}/{i:03d}.pt"
            if os.path.exists(f) or i % int(os.environ.get("M1_EVERY", 1)): continue
            y = m.data_preprocessor(pseudo_collate([corrupt(d[i], cond)]), False); r = m.predict(y["inputs"], y["data_samples"])[0].pred_instances_3d; half = lambda v: v.half().clone()
            R = dict(base={k: v[0].clone() for k, v in keep["base"].items()}, pos=keep["pos"][0].clone(), query=keep["query"][0].clone(), labels=h.query_labels[0].clone(), boxes=r.bboxes_3d.tensor.clone(), scores=r.scores_3d.clone(), box_labels=r.labels_3d.clone(), token=d.get_data_info(i)["token"], shared=half(keep["shared"][0]))
            if store == "all": R.update(img=half(keep["img"][0]), pts=half(keep["pts"][0]))
            torch.save(R, f + ".tmp"); os.replace(f + ".tmp", f); n += 1
            if n % 20 == 1: print(f"{split} {cond} {i} {(time.time()-T0)/n:.1f} s per sample", flush=True)
    print("DONE", split, cond, flush=True)
