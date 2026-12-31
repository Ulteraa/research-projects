"""Proposals of the frozen public detector with their targets and the map features around them (used by m2_refine.py and m2_jitter.py)."""
from bev_model import *
from mmengine import load
R0, CELL, CODE = -54.0, 0.6, [1.0] * 8 + [0.2] * 2                     # start of the map (m), size of a cell (m), weights of the ten numbers in the public loss


FILE = ("car", "truck", "trailer", "bus", "construction_vehicle", "bicycle", "motorcycle", "pedestrian", "traffic_cone", "barrier")           # order of the classes in the info files
HEAD = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone")           # order of the classes in the detector
LABEL = [HEAD.index(c) for c in FILE]                                  # class number of the files -> class number of the detector


def check_classes(meta):
    from m_eval import CLASSES
    assert tuple(sorted(meta["categories"], key=meta["categories"].get)) == FILE and tuple(CLASSES) == HEAD, "another order of the classes"


def encode(b):
    """Boxes (x y z l w h yaw vx vy, z = centre) to the ten numbers of the head: centre in cells, height, log sizes, sine and cosine, velocity."""
    return torch.stack([(b[:, 0] - R0) / CELL, (b[:, 1] - R0) / CELL, b[:, 2], b[:, 3].log(), b[:, 4].log(), b[:, 5].log(), b[:, 6].sin(), b[:, 6].cos(), b[:, 7], b[:, 8]], 1)


def decode(c):  # back to boxes with the centre of the lower face, as the library uses them
    d = c[:, 3:6].exp(); return torch.cat([c[:, :1] * CELL + R0, c[:, 1:2] * CELL + R0, c[:, 2:3] - d[:, 2:] / 2, d, torch.atan2(c[:, 6:7], c[:, 7:8]), c[:, 8:10]], 1)


def truth(info):
    """True boxes as in the public training: known class, at least one laser or radar point, inside the map."""
    q = [(r["bbox_3d"] + [v if np.isfinite(v) else 0.0 for v in r["velocity"]], LABEL[r["bbox_label_3d"]]) for r in info["instances"] if r["bbox_label_3d"] >= 0 and r["bbox_3d_isvalid"]]
    b = torch.tensor([x for x, _ in q], dtype=torch.float32).reshape(-1, 9); l = torch.tensor([y for _, y in q], dtype=torch.long); k = (b[:, :2].abs() < 54).all(1); return b[k], l[k]


def assigner():
    patch(); from mmdet3d.registry import TASK_UTILS; from mmengine.registry import DefaultScope; DefaultScope.get_instance("x", scope_name="mmdet3d"); t = config().model.bbox_head.train_cfg; a = TASK_UTILS.build(t.assigner); return lambda box, score, gb, gl: a.assign(box, gb, gl, score[None], t).gt_inds


OFF = torch.stack(torch.meshgrid(torch.arange(-3.0, 4), torch.arange(-3.0, 4), indexing="ij"), -1).reshape(-1, 2)      # 7 x 7 places (row, column) around a centre, in cells


def read(m, c, how, off):
    """Values of the map m (C, rows, columns) at the places c + off; c = (row, column) with the middle of a cell at +0.5. Result (N, K, C).
    recorded: exactly the grid of the project (row and column exchanged, half a cell too far); repaired: the place itself."""
    H_, W_ = m.shape[1:]; p = c[:, None] + off[None]
    g = torch.stack([p[..., 0] / (W_ - 1) * 2 - 1, p[..., 1] / (H_ - 1) * 2 - 1], -1) if how == "recorded" else torch.stack([(p[..., 1] - 0.5) / (W_ - 1) * 2 - 1, (p[..., 0] - 0.5) / (H_ - 1) * 2 - 1], -1)
    return torch.nn.functional.grid_sample(m[None], g[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0].permute(1, 2, 0)


def table(split, cond="clean"):
    """All proposals of a split: base (10 numbers), target, positive or not, true class, query, features read in the recorded and in the repaired way (7 x 7 places, half precision), frame."""
    f = f"{WORK}/proposals_{split}_{cond}.pt"
    if os.path.exists(f): return torch.load(f)
    infos = load(f"{NUS}/nuscenes_infos_{split}.pkl"); check_classes(infos["metainfo"]); infos = infos["data_list"]; A = assigner(); T = {k: [] for k in ("base", "target", "pos", "cls", "query", "rec", "rep", "frame", "score", "label", "seen")}
    for i, d in enumerate(infos):
        if not os.path.exists(f"{WORK}/{split}_{cond}/{i:03d}.pt"): continue                  # not all training frames were run (see m1_features.py)
        r = torch.load(f"{WORK}/{split}_{cond}/{i:03d}.pt"); assert r["token"] == d["token"]; b = r["base"]; base = torch.cat([b["center"].T + r["pos"], b["height"].T, b["dim"].T, b["rot"].T, b["vel"].T], 1); gb, gl = truth(d); g = A(decode(base), b["heatmap"], torch.cat([gb[:, :2], gb[:, 2:3] - gb[:, 5:6] / 2, gb[:, 3:]], 1), gl)
        pos = g > 0; tar = torch.zeros(len(base), 10); tar[pos] = encode(gb)[g[pos] - 1]; cl = torch.full((len(base),), -1); cl[pos] = gl[g[pos] - 1]; m = r["shared"].float(); T["base"].append(base); T["target"].append(tar); T["pos"].append(pos); T["cls"].append(cl); T["query"].append(r["query"].T); T["frame"].append(torch.full((len(base),), i)); full = decode(base); k = (full[:, :2].abs() <= 61.2).all(1); assert int(k.sum()) == len(r["boxes"]); sc, lb = torch.zeros(len(base)), r["labels"].long().clone(); sc[k], lb[k] = r["scores"].float(), r["box_labels"].long(); T["score"].append(sc); T["label"].append(lb)      # the library removes the few boxes beyond 61.2 m: score 0 here
        T["seen"].append(torch.zeros(0)); assert torch.allclose(full[k][:, :6], r["boxes"][:, :6].float(), atol=1e-3)
        for k, h in (("rec", "recorded"), ("rep", "repaired")): T[k].append(read(m, base[:, :2], h, OFF).half())
    T = {k: torch.cat(v) for k, v in T.items()}; torch.save(T, f); return T
