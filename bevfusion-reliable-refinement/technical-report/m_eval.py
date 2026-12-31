"""Scores of the public nuScenes evaluation, and the same scores for resampled frames.
official(): the devkit itself. Table.score(weights): our own fast version with a weight per frame; equal to the devkit for equal weights (checked in m3_baseline.py)."""
from bev_model import *
import json, tempfile, io, contextlib
TP = ("trans_err", "scale_err", "orient_err", "vel_err", "attr_err"); DIST = (0.5, 1.0, 2.0, 4.0); RANGE = dict(car=50, truck=50, bus=50, trailer=50, construction_vehicle=50, pedestrian=40, motorcycle=40, bicycle=40, traffic_cone=30, barrier=30)
_nusc = None


def nusc():
    global _nusc
    if _nusc is None: from nuscenes import NuScenes; _nusc = NuScenes(version="v1.0-mini", dataroot=NUS, verbose=False)
    return _nusc


def devkit(pred, split="val"):
    """pred = list over frames of (boxes Nx9 in the LiDAR frame, scores, labels). Returns the evaluation object of the devkit."""
    patch(); from mmdet3d.registry import METRICS; from mmdet3d.structures import LiDARInstance3DBoxes; from mmengine.structures import InstanceData; from mmengine import load; from nuscenes.eval.detection.evaluate import NuScenesEval; from nuscenes.eval.detection.config import config_factory
    ann = f"{NUS}/nuscenes_infos_{split}.pkl"; m = METRICS.build(dict(type="mmdet3d.NuScenesMetric", data_root=NUS, ann_file=ann, metric="bbox")); m.dataset_meta = dict(classes=CLASSES, version="v1.0-mini"); m.version = "v1.0-mini"; m.data_infos = load(ann)["data_list"]; tmp = tempfile.mkdtemp(dir=WORK)
    res = [InstanceData(bboxes_3d=LiDARInstance3DBoxes(b, box_dim=b.shape[1]), scores_3d=s, labels_3d=l) for b, s, l in pred]
    with contextlib.redirect_stdout(io.StringIO()): path = m._format_lidar_bbox(res, [d["sample_idx"] for d in m.data_infos], CLASSES, tmp); e = NuScenesEval(nusc(), config=config_factory("detection_cvpr_2019"), result_path=path, eval_set="mini_" + split, output_dir=tmp, verbose=False)
    import shutil; shutil.rmtree(tmp); e.tokens = [d["token"] for d in m.data_infos]; return e


def official(e): m, _ = e.evaluate(); return dict(mAP=float(m.mean_ap), NDS=float(m.nd_score), errors={k: float(v) for k, v in m.tp_errors.items()}, AP={k: float(v) for k, v in m.mean_dist_aps.items()}, label_errors={c: {k: float(m.get_label_tp(c, k)) for k in TP} for c in CLASSES})


class Table:
    """All matches, computed once; frames can then be weighted."""
    def __init__(s, e):
        from nuscenes.eval.common.utils import center_distance, scale_iou, yaw_diff, velocity_l2, attr_acc
        s.tokens = e.tokens; F = {t: i for i, t in enumerate(s.tokens)}; s.npos = np.zeros((len(CLASSES), len(F))); s.rows = {}
        for t in s.tokens:
            for g in e.gt_boxes[t]: s.npos[CLASSES.index(g.detection_name), F[t]] += 1
        for ci, c in enumerate(CLASSES):
            P = [(p.detection_score, F[t], p) for t in s.tokens for p in e.pred_boxes[t] if p.detection_name == c]; allp = [p for p in e.pred_boxes.all if p.detection_name == c]; order = [i for (v, i) in sorted((v, i) for (i, v) in enumerate([b.detection_score for b in allp]))][::-1]
            for th in DIST:
                taken, fr, cf, tp, er = set(), [], [], [], []
                for i in order:
                    p = allp[i]; best, k = np.inf, None
                    for j, g in enumerate(e.gt_boxes[p.sample_token]):
                        if g.detection_name == c and (p.sample_token, j) not in taken:
                            q = center_distance(g, p)
                            if q < best: best, k = q, j
                    fr.append(F[p.sample_token]); cf.append(p.detection_score)
                    if best < th: taken.add((p.sample_token, k)); g = e.gt_boxes[p.sample_token][k]; tp.append(1); er.append((best, 1 - scale_iou(g, p), yaw_diff(g, p, period=np.pi if c == "barrier" else 2 * np.pi), velocity_l2(g, p), 1 - attr_acc(g, p)))
                    else: tp.append(0); er.append((np.nan,) * 5)
                s.rows[ci, th] = (np.array(fr, int), np.array(cf), np.array(tp, float), np.array(er).reshape(-1, 5))

    def score(s, w=None):
        w = np.ones(len(s.tokens)) if w is None else np.asarray(w, float); R = np.linspace(0, 1, 101); AP = np.zeros((len(CLASSES), 4)); E = np.ones((len(CLASSES), 5))
        for ci, c in enumerate(CLASSES):
            npos = (s.npos[ci] * w).sum()
            for ti, th in enumerate(DIST):
                fr, cf, tp, er = s.rows[ci, th]
                if npos == 0 or len(fr) == 0: continue
                v = w[fr]; k = v > 0; v, cf, tp, er = v[k], cf[k], tp[k], er[k]; T = np.cumsum(v * tp); Fp = np.cumsum(v * (1 - tp))
                if len(v) == 0 or T[-1] == 0: continue
                rec = T / npos; prec = np.interp(R, rec, T / (T + Fp), right=0); conf = np.interp(R, rec, cf, right=0); q = prec[11:] - 0.1; AP[ci, ti] = np.maximum(q, 0).mean() / 0.9
                if th == 2.0:
                    m = tp > 0; ev, wv, cv = er[m], v[m], cf[m]; last = np.flatnonzero(conf)[-1] if conf.any() else 0
                    if last >= 11:
                        for a in range(5):
                            z = ev[:, a]; ok = ~np.isnan(z)
                            if not ok.any(): continue                      # as the devkit: a mean over nothing counts as error 1
                            cum = np.cumsum(np.where(ok, z, 0) * wv) / np.maximum(np.cumsum(ok * wv), 1e-12); y = np.interp(conf[::-1], cv[::-1], cum[::-1])[::-1]; E[ci, a] = y[11:last + 1].mean()
        cone, bar = CLASSES.index("traffic_cone"), CLASSES.index("barrier"); E[cone, 2:] = np.nan; E[bar, 3:] = np.nan; mE = np.nanmean(E, 0); mAP = AP.mean(1).mean(); nds = (5 * mAP + np.maximum(0, 1 - mE).sum()) / 10
        return dict(mAP=float(mAP), NDS=float(nds), errors=dict(zip(TP, map(float, mE))), AP=dict(zip(CLASSES, map(float, AP.mean(1)))), E=E)


def load_frames(split, cond, n=None):
    f = sorted(os.listdir(f"{WORK}/{split}_{cond}")); return [torch.load(f"{WORK}/{split}_{cond}/{x}") for x in f if x.endswith(".pt")][:n]
