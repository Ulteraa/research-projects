#!/usr/bin/env python3
"""M4: what does a gate learn, and what makes a fusion robust? Usage: m4_fusers.py train <fuser> <seed> | m4_fusers.py test <fuser> <seed> <condition> [step]
Every fuser learns to give the fused map of the public detector (its own fuser on complete inputs). The rest of the detector is frozen, so all fusers are compared in the same detector.
Fusers: public (no training); conv+fail (the public fuser, trained on with failures); gate (the fuser of the project, complete inputs only); gate+fail (with failures); fixed+fail (the same network, gate fixed at 0.5).
Failures in training: in one third of the crops the camera map is zero, in one third the laser map is zero. The fusers are trained on parts of the maps (30 x 30 cells) and tested on whole maps.
Results: out/m4/<fuser>_<seed>_<condition>.json; the boxes stay in BEV_WORK (for m6_pairs.py)"""
import json, time
from bev_model import *
import torch.nn as nn
PROJECT = os.environ.get("PROJECT_HEAD", ""); O = f"{H}/out/m4"; os.makedirs(O, exist_ok=True); STEPS, CROP, FRAMES, PER = 1500, 30, 4, 2
norm = lambda x: torch.linalg.vector_norm(x.float(), dim=1, keepdim=True)


def gate_fuser(fixed=False):
    """The fuser of the project, taken from its file without a change; fixed=True sets the gate to 0.5 everywhere."""
    t = open(PROJECT).read(); i = t.find("class ReliabilityAwareFuser"); j = t.find("@MODELS.register_module()", i); ns = dict(nn=nn, torch=torch, List=list); from typing import List; ns["List"] = List; exec(t[i:j], ns); m = ns["ReliabilityAwareFuser"]([80, 256], 256, 128)
    if fixed: m.gate = Half()
    return m


class Half(nn.Module):
    def forward(s, x): return x[:, :1] * 0


class OnCrops(nn.Module):
    """The fuser of the project on a part of the map. It divides the strength of the laser features by the maximum over the whole map. This maximum is computed here from the 400 strongest cells of the whole laser map (with the normalisation of the present batch)."""
    def __init__(s, m): super().__init__(); s.m = m

    def forward(s, a, b, whole, lost):
        m = s.m; n = m.lidar_proj[1]; a = m.img_proj(a); x = m.lidar_proj[0](b).float(); b = torch.relu(n(x)); o = norm(b); top = o.detach().amax((2, 3), keepdim=True)
        with torch.no_grad(): v, u = torch.var_mean(x, (0, 2, 3), unbiased=False, keepdim=True); q = lambda t: t[None, :, None, None]; z = torch.relu((m.lidar_proj[0](whole).float() - u) / (v + n.eps).sqrt() * q(n.weight) + q(n.bias)); w = norm(z).amax((2, 3), keepdim=True).repeat_interleave(len(a) // len(whole), 0); top = torch.where(lost, top, torch.maximum(top, w))
        o = o / top.clamp(min=1e-6); c = torch.sigmoid(m.cam_rel(a)); g = torch.sigmoid(m.gate(torch.cat([a, b, o, c], 1))); return m.out(torch.cat([g * a, (1 - g) * b], 1)) + m.residual(b)


def make(name, det):
    import copy
    if name in ("public", "conv+fail"): return copy.deepcopy(det.fusion_layer)
    return gate_fuser(name.startswith("fixed"))


def strongest(files):
    """The 400 cells with the largest laser features of every training frame (kept in one small file)."""
    p = f"{WORK}/strongest_cells.pt"
    if not os.path.exists(p):
        Q = {}
        for f in files: b = torch.load(f, mmap=True)["pts"].float(); Q[os.path.basename(f)] = b.flatten(1)[:, b.norm(dim=0).ravel().topk(400).indices].half()
        torch.save(Q, p + f".{os.getpid()}"); os.replace(p + f".{os.getpid()}", p)
    return torch.load(p)


def crops(files, rng, S):
    """PER parts of FRAMES training frames, and the strongest cells of these frames."""
    A, B, W = [], [], []
    for f in rng.choice(files, FRAMES, replace=False):
        r = torch.load(f, mmap=True); W.append(S[os.path.basename(f)].float()[..., None])
        for _ in range(PER): y, x = rng.integers(20, 160 - CROP, 2); A.append(r["img"][:, y:y + CROP, x:x + CROP].float()); B.append(r["pts"][:, y:y + CROP, x:x + CROP].float())
    return torch.stack(A), torch.stack(B), torch.stack(W)


def train(name, seed, th):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); det, _ = build(th); teach = det.fusion_layer.eval(); net = make(name, det); files = sorted(f"{WORK}/train_clean/{f}" for f in os.listdir(f"{WORK}/train_clean") if f.endswith(".pt")); fail = name.endswith("+fail"); own = name != "conv+fail"; lr = 1e-3 if own else 2e-4
    for p in net.parameters(): p.requires_grad_(True)
    net.train(); run = OnCrops(net) if own else None; low = lambda: torch.autocast("cpu", dtype=torch.bfloat16)
    if own:
        with torch.no_grad(): a, b = torch.rand(2, 80, 40, 40), torch.rand(2, 256, 40, 40); d = float((run(a, b, b, torch.zeros(2, 1, 1, 1, dtype=torch.bool)) - net([a, b])).abs().max()); print("difference to the module on whole maps", d); assert d < 1e-5
        torch.manual_seed(seed); net = make(name, det); net.train(); run = OnCrops(net); [p.requires_grad_(True) for p in net.parameters()]
    net.to(memory_format=torch.channels_last); last = lambda x: x.contiguous(memory_format=torch.channels_last)          # same numbers, a third faster
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=STEPS, pct_start=0.1); T0 = time.time(); log = []; r0 = np.random.default_rng(99); S = strongest(files)
    with torch.no_grad(): v = torch.cat([teach(list(crops(files, r0, S)[:2])) for _ in range(6)]); scale = (v ** 2).mean((0, 2, 3), keepdim=True).clamp(min=1e-3)
    for s in range(STEPS):
        a, b, w = crops(files, rng, S); a, b = last(a), last(b); lost = torch.zeros(len(a), 1, 1, 1, dtype=torch.bool)
        with torch.no_grad(), low(): t = teach([a, b]).float()
        if fail: u = torch.from_numpy(rng.random(len(a))).float()[:, None, None, None]; lost = (u > 1 / 3) & (u <= 2 / 3); a, b = a * (u > 1 / 3), b * ~lost
        with low(): y = run(a, b, w, lost) if own else net([a, b])
        c = 3; l = ((y.float() - t) ** 2 / scale)[:, :, c:-c, c:-c].mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step(); log.append(float(l))
        if s % 250 == 249: print(f"{name} seed {seed} step {s+1} loss {np.mean(log[-250:]):.4f} {time.time()-T0:.0f} s", flush=True)
    if own:      # was the maximum among the strongest cells?
        with torch.no_grad(): net.eval(); q = lambda x: float(norm(net.lidar_proj(x)).amax()); print("maximum in the strongest cells / in the whole map", [round(q(S[os.path.basename(f)].float()[None, ..., None]) / q(torch.load(f, mmap=True)["pts"].float()[None]), 3) for f in files[::40]], flush=True)
    net.to(memory_format=torch.contiguous_format); torch.save(net.state_dict(), f"{WORK}/fuser_{name}_{seed}.pt"); json.dump(log[::10], open(f"{O}/loss_{name}_{seed}.json", "w"))


def test(name, seed, cond, step, th):
    from m_eval import devkit, official
    det, _ = build(th); from mmdet3d.structures import LiDARInstance3DBoxes; net = make(name, det); net.load_state_dict(torch.load(f"{WORK}/fuser_{name}_{seed}.pt")) if name != "public" else None; net.eval(); G = {}; T0 = time.time()
    if hasattr(net, "gate"): net.gate.register_forward_hook(lambda m, i, o: G.update(g=torch.sigmoid(o), o=i[0][:, 256])); net.cam_rel.register_forward_hook(lambda m, i, o: G.update(c=torch.sigmoid(o)))
    raw = cond if os.path.isdir(f"{WORK}/val_{cond}") else "clean"; pred, gates, rels, frames = [], [], [], []; ang = torch.rad2deg(torch.atan2(*torch.meshgrid(torch.arange(180.0) - 89.5, torch.arange(180.0) - 89.5, indexing="ij"))).abs(); front = ang > 60      # rows = x (right), columns = y (forward)
    with torch.no_grad():
        for i in range(81):
            if i % step: pred.append((torch.zeros(0, 9), torch.zeros(0), torch.zeros(0, dtype=torch.long))); continue
            r = torch.load(f"{WORK}/val_{raw}/{i:03d}.pt"); a, b = r["img"][None].float(), r["pts"][None].float()
            if cond == "no camera map": a = a * 0
            if cond == "no laser map": b = b * 0
            if cond == "no laser map in front": b = b * front
            x = net([a, b]); x = det.pts_neck(det.pts_backbone(x)); q = det.bbox_head.predict(x, [dict(box_type_3d=LiDARInstance3DBoxes)])[0]; pred.append((q.bboxes_3d.tensor, q.scores_3d, q.labels_3d.long())); frames.append(i)
            if "g" in G and len(G): occ = b.abs().sum(1)[0] > 0; g = G["g"][0, 0]; gates.append([float(g.mean()), float(g[occ].mean()) if occ.any() else None, float(g[~front].mean()), float(g[front].mean()), float(G["o"].mean())]); rels.append(float(G["c"].mean()))
    torch.save((pred, frames), f"{WORK}/pred_{name}_{seed}_{cond}.pt"); e = devkit(pred)
    if step > 1:
        keep = {e.tokens[i] for i in frames}
        for B in (e.gt_boxes, e.pred_boxes): B.boxes = __import__("collections").defaultdict(list, {k: v for k, v in B.boxes.items() if k in keep})
    o = official(e); json.dump(dict(fuser=name, seed=seed, condition=cond, frames=len(frames), result=o, gate=gates, reliability=rels, seconds=time.time() - T0), open(f"{O}/{name}_{seed}_{cond}.json", "w")); print(f"{name:10s} seed {seed} {cond:22s} mAP {o['mAP']:.4f} NDS {o['NDS']:.4f} gate {np.mean([g[0] for g in gates]) if gates else float('nan'):.3f} {time.time()-T0:.0f} s", flush=True)


if __name__ == "__main__":
    th = int(os.environ.get("OMP_NUM_THREADS", 4)); torch.set_num_threads(th)
    if sys.argv[1] == "train": train(sys.argv[2], int(sys.argv[3]), th)
    else: test(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 1, th)
