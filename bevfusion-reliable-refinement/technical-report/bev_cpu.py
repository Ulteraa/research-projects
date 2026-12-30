"""The public BEVFusion detector (MMDetection3D 1.4.0) on a CPU.
Environment: MMDET3D = folder of the public code, NUS = folder of nuScenes v1.0-mini, BEV_CKPT = the public camera+LiDAR checkpoint, BEV_WORK = folder for large intermediate files.
The public code needs a graphics card for two steps only. Both are replaced by plain PyTorch/NumPy versions that do the same sums (checked in m0_check.py):
the collection of points in voxels and the sum of image features in the cells of the map."""
import os, sys, types
import numpy as np
import torch
SRC, NUS, CKPT, WORK = (os.environ[k] for k in ("MMDET3D", "NUS", "BEV_CKPT", "BEV_WORK")); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC); sys.dont_write_bytecode = True
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
CFG = f"{SRC}/projects/BEVFusion/configs/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py"


def hard_voxelize(points, voxels, coors, num, voxel_size, coors_range, max_points, max_voxels, ndim, deterministic):
    p = points.numpy(); lo, hi = np.array(coors_range[:3], np.float32), np.array(coors_range[3:], np.float32); vs = np.array(voxel_size, np.float32); g = np.round((hi - lo) / vs).astype(np.int64)
    c = np.floor((p[:, :3] - lo) / vs).astype(np.int64); i = np.flatnonzero(((c >= 0) & (c < g)).all(1)); c = c[i]; key = (c[:, 0] * g[1] + c[:, 1]) * g[2] + c[:, 2]
    u, first, inv = np.unique(key, return_index=True, return_inverse=True); rank = np.empty(len(u), np.int64); rank[np.argsort(first, kind="stable")] = np.arange(len(u)); v = rank[inv]; ok = v < max_voxels; v, i, c = v[ok], i[ok], c[ok]   # voxels in the order of their first point
    o = np.argsort(v, kind="stable"); sv = v[o]; start = np.r_[0, np.flatnonzero(np.diff(sv)) + 1]; place = np.arange(len(sv)) - np.repeat(start, np.diff(np.r_[start, len(sv)])); k = place < max_points; o, sv, place = o[k], sv[k], place[k]
    voxels[torch.from_numpy(sv), torch.from_numpy(place)] = points[torch.from_numpy(i[o])]; n = int(sv.max()) + 1 if len(sv) else 0; num[:n] = torch.from_numpy(np.bincount(sv, minlength=n).astype(np.int32)); f = place == 0; coors[torch.from_numpy(sv[f])] = torch.from_numpy(c[o[f]].astype(np.int32)); return n


def bev_pool(feats, coords, B, D, HH, W):  # sum of all features that fall into the same cell; result B, C, D, H, W
    B, D, HH, W = int(B), int(D), int(HH), int(W); idx = ((coords[:, 3] * D + coords[:, 2]) * HH + coords[:, 0]) * W + coords[:, 1]; out = feats.new_zeros(B * D * HH * W, feats.shape[1]).index_add_(0, idx, feats); return out.view(B, D, HH, W, -1).permute(0, 4, 1, 2, 3).contiguous()


def patch():
    """Give the public package our two CPU functions instead of the compiled ones."""
    import importlib
    base = "projects.BEVFusion.bevfusion.ops"
    ext = types.ModuleType(base + ".bev_pool.bev_pool_ext"); vox = types.ModuleType(base + ".voxel.voxel_layer"); vox.hard_voxelize = hard_voxelize; vox.dynamic_voxelize = None
    for n in ("dynamic_point_to_voxel_backward", "dynamic_point_to_voxel_forward"): setattr(vox, n, None)
    sys.modules[ext.__name__] = ext; sys.modules[vox.__name__] = vox
    import mmdet3d.models, mmdet3d.datasets, mmdet3d.evaluation      # noqa: registers everything
    m = importlib.import_module("projects.BEVFusion.bevfusion.ops.bev_pool.bev_pool"); m.bev_pool = bev_pool; importlib.import_module("projects.BEVFusion.bevfusion.ops.bev_pool").bev_pool = bev_pool
    d = importlib.import_module("projects.BEVFusion.bevfusion.depth_lss"); d.bev_pool = bev_pool
    import projects.BEVFusion.bevfusion as bf; return bf


def config():
    from mmengine.config import Config
    c = Config.fromfile(CFG); c.model.img_backbone.init_cfg = None; return c


def build(threads=4):
    torch.set_num_threads(threads); patch(); from mmdet3d.registry import MODELS; from mmengine.runner import load_checkpoint; from mmengine.registry import DefaultScope
    DefaultScope.get_instance("x", scope_name="mmdet3d"); c = config(); m = MODELS.build(c.model); r = load_checkpoint(m, CKPT, map_location="cpu", strict=False); m.eval(); return m, c


def dataset(split):
    """Samples of mini_train or mini_val with the public test-time preparation."""
    from mmdet3d.registry import DATASETS
    c = config(); return DATASETS.build(dict(type="NuScenesDataset", data_root=NUS + "/", ann_file=f"nuscenes_infos_{split}.pkl", pipeline=c.test_pipeline, metainfo=dict(classes=CLASSES, version="v1.0-mini"), modality=c.input_modality, data_prefix=c.data_prefix, test_mode=True, box_type_3d="LiDAR", backend_args=None))
