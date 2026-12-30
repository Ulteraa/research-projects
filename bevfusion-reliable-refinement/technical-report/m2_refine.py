#!/usr/bin/env python3
"""M2: does the refinement head of the project improve the boxes of a strong detector, and does the place of the patch matter? Usage: m2_refine.py [seeds]
The public detector is frozen. Only the layers that the project adds (75,274 parameters: fusion of query and patch, five residual heads) are trained on mini_train with the public targets and
the public box loss, and tested on mini_val. All variants have the same layers, budget and seeds; they differ in what stands in the place of the patch feature. Writes out/m2_refine.json."""
import json, time
from m2_data import *
from m_eval import devkit, official, nusc
import torch.nn as nn
KEYS = (("center", 0, 2), ("height", 2, 3), ("dim", 3, 6), ("rot", 6, 8), ("vel", 8, 10)); SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5; EPOCHS, FRAMES, LR = 30, 4, 1e-3


class Refine(nn.Module):
    """The added layers of the project for one decoder layer: 1x1 convolutions on the 200 proposals of a frame are linear layers."""
    def __init__(s, extra=128, zero=False):
        super().__init__(); s.fuse = nn.Sequential(nn.Linear(128 + extra, 128, bias=False), nn.BatchNorm1d(128), nn.ReLU()); s.heads = nn.ModuleList(nn.Sequential(nn.Linear(128, 64, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, b - a)) for _, a, b in KEYS)
        for h in s.heads:
            if zero: nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)

    def forward(s, x): x = s.fuse(x); return torch.cat([h(x) for h in s.heads], 1)


def patchmean(T, k, r): m = (OFF.abs() <= r).all(1); return T[k][:, m].float().mean(1)


def features(T, v, rng):
    """Input of the added layers: query and patch feature."""
    q = T["query"].float()
    if v == "query only": return torch.cat([q, torch.zeros(len(q), 128)], 1)
    if v.startswith("recorded"): p = patchmean(T, "rec", 2)
    elif v == "other place":                                             # right reader, but at the place of another proposal of the same frame
        p = patchmean(T, "rep", 2); i = torch.arange(len(p)).view(-1, 200); p = p[torch.stack([a[torch.from_numpy(rng.permutation(200))] for a in i]).ravel()]
    elif v == "repaired, moments": m = (OFF.abs() <= 2).all(1); f, o = T["rep"][:, m].float(), OFF[m]; p = torch.cat([f.mean(1), (f * o[None, :, :1]).mean(1), (f * o[None, :, 1:]).mean(1)], 1)
    elif v.startswith("repaired, radius"): p = patchmean(T, "rep", int(v[-1]))
    else: p = patchmean(T, "rep", 2)
    return torch.cat([q, p], 1)


def loss(pred, T, k): p = T["pos"][k]; return 0.25 * ((pred[p] - T["target"][k][p]).abs() * torch.tensor(CODE)).sum() / max(1, int(p.sum()))


def train(X, T, seed, zero=False, epochs=EPOCHS, frames=FRAMES, lr=LR):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Refine(X.shape[1] - 128, zero); n = len(X) // 200; steps = epochs * (n // frames); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1); idx = torch.arange(len(X)).view(n, 200)
    for e in range(epochs):
        for b in np.array_split(rng.permutation(n)[: n // frames * frames], n // frames): k = idx[torch.from_numpy(b)].ravel(); l = loss(T["base"][k] + net(X[k]), T, k); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 35); opt.step(); sch.step()
    net.eval(); return net


def measures(c, V):
    """Errors of the matched objects whose first box is at most 2 m away and has the right class (the same objects for every variant): centre (m), height (m), size (1 - IoU after alignment), heading (degrees), speed (m/s)."""
    t = V["target"]; k = V["ok"]; b, g = c[k], t[k]; s, u = b[:, 3:6].exp(), g[:, 3:6].exp(); i = torch.minimum(s, u).prod(1); a = torch.atan2(b[:, 6], b[:, 7]) - torch.atan2(g[:, 6], g[:, 7]); a = torch.rad2deg(torch.atan2(a.sin(), a.cos()).abs())
    return torch.stack([(b[:, :2] - g[:, :2]).norm(dim=1) * CELL, (b[:, 2] - g[:, 2]).abs(), 1 - i / (s.prod(1) + u.prod(1) - i), a, (b[:, 8:] - g[:, 8:]).norm(dim=1)], 1).numpy()


def score(c, V): b, u = decode(c), V["score"] > 0; return official(devkit([(b[i:i + 200][u[i:i + 200]], V["score"][i:i + 200][u[i:i + 200]], V["label"][i:i + 200][u[i:i + 200]]) for i in range(0, len(b), 200)]))


def blocks(frame, scene, rng, L=8):
    """One bootstrap draw of the frames in blocks of 4 s inside every scene; returns the weight of every object."""
    w = np.zeros(len(scene))
    for q in np.unique(scene): k = np.flatnonzero(scene == q); st = rng.integers(0, len(k), int(np.ceil(len(k) / L))); np.add.at(w, k[(st[:, None] + np.arange(L)).ravel()[: len(k)] % len(k)], 1)
    return w[frame]


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); D, V = table("train"), table("val")
    for T in (D, V): T["ok"] = T["pos"] & (T["label"] == T["cls"]) & ((T["base"][:, :2] - T["target"][:, :2]).norm(dim=1) * CELL < 2)
    vi, ti = (load(f"{NUS}/nuscenes_infos_{s}.pkl")["data_list"] for s in ("val", "train")); sc = lambda I: np.array([nusc().get("scene", nusc().get("sample", d["token"])["scene_token"])["name"] for d in I]); vs, ts = sc(vi), sc(ti); NAMES = ["centre_m", "height_m", "size", "heading_deg", "speed_mps"]
    from nuscenes.utils.splits import train as OFFICIAL_TRAIN
    base = measures(V["base"], V); bt = measures(D["base"], D); fr = D["frame"][D["ok"]].numpy(); seen = np.isin(ts, OFFICIAL_TRAIN)[fr]; out = dict(frames=dict(train=len(ti), val=len(vi)), objects=dict(train=int(D["pos"].sum()), val=int(V["pos"].sum()), judged=int(V["ok"].sum())), parameters=sum(p.numel() for p in Refine().parameters()), base=dict(errors=dict(zip(NAMES, base.mean(0).tolist())), official=score(V["base"], V)),
        base_on_training_scenes=dict(seen_by_the_detector=dict(zip(NAMES, bt[seen].mean(0).tolist())), unseen=dict(zip(NAMES, bt[~seen].mean(0).tolist())), scenes={str(s): bool(s in OFFICIAL_TRAIN) for s in np.unique(ts)}), variants={}); print("base", {k: round(v, 3) for k, v in out["base"]["errors"].items()}, "mAP %.4f NDS %.4f" % (out["base"]["official"]["mAP"], out["base"]["official"]["NDS"]), flush=True); print("training scenes", out["base_on_training_scenes"], flush=True)
    w = np.stack([blocks(V["frame"][V["ok"]].numpy(), vs, np.random.default_rng(i)) for i in range(2000)]); VARIANTS = ["untrained", "query only", "recorded", "repaired", "other place", "repaired, moments", "repaired, radius 1", "repaired, radius 3", "repaired, zero start", "recorded, zero start"]
    for v in VARIANTS:
        E, S, t0 = [], [], time.time()
        for seed in range(SEEDS):
            rng = np.random.default_rng(1000 + seed); name = "recorded" if v == "untrained" else v
            if v == "untrained": torch.manual_seed(seed); net = Refine(); X = features(D, name, rng); net.train(); [net(X[i:i + 800]) for i in range(0, 8000, 800)]; net.eval()        # start of the third run: random layers, only the averages of the normalisation are filled
            else: net = train(features(D, name, rng), D, seed, "zero start" in v)
            with torch.no_grad(): c = V["base"] + net(features(V, name, rng))
            E.append(measures(c, V)); S.append(score(c, V)) if seed < 3 or v in ("recorded", "repaired", "query only") else None
        E = np.stack(E); d = E.mean(0) - base; ci = np.percentile((w @ d) / w.sum(1, keepdims=True), [2.5, 97.5], 0); out["variants"][v] = r = dict(errors=dict(zip(NAMES, E.mean((0, 1)).tolist())), change=dict(zip(NAMES, d.mean(0).tolist())), change95={n: ci[:, i].tolist() for i, n in enumerate(NAMES)}, sd_seeds=dict(zip(NAMES, E.mean(1).std(0).tolist())), mAP=[s["mAP"] for s in S], NDS=[s["NDS"] for s in S], tp_errors=S[0]["errors"])
        print(f"{v:22s}", " ".join(f"{n} {r['change'][n]:+.3f} [{r['change95'][n][0]:+.3f},{r['change95'][n][1]:+.3f}]" for n in NAMES), f"mAP {np.mean(r['mAP']):.4f} NDS {np.mean(r['NDS']):.4f} {time.time()-t0:.0f} s", flush=True); json.dump(out, open(f"{H}/out/m2_refine.json", "w"), indent=1)
