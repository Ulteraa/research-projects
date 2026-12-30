#!/usr/bin/env python3
"""M2b: what does a patch of the fused map know about the position of an object? Usage: m2_jitter.py [seeds]      (needs the feature runs "clean" of both splits; writes out/m2_jitter.json)
A box is put at a random place up to two cells (1.2 m) beside the true centre in each direction. A small network sees only the patch that is read there (no query) and must find the way back to the centre.
Readers: recorded (row and column exchanged), repaired. Summaries of the 5 x 5 patch: mean (project), mean with the two first moments, all 25 places."""
import json, time
from m2_data import *
import torch.nn as nn
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5; MAXD, DRAWS = 2.0, 4; OFF5 = OFF[(OFF.abs() <= 2).all(1)]


def data(split):
    f = f"{WORK}/jitter_{split}.pt"
    if os.path.exists(f): return torch.load(f)
    g = torch.Generator().manual_seed(0 if split == "train" else 1); T = {k: [] for k in ("delta", "rec", "rep", "frame", "cls")}
    for i, d in enumerate(load(f"{NUS}/nuscenes_infos_{split}.pkl")["data_list"]):
        b, l = truth(d); c = encode(b)[:, :2].repeat_interleave(DRAWS, 0)
        if not len(c) or not os.path.exists(f"{WORK}/{split}_clean/{i:03d}.pt"): continue          # not all training frames were run (see m1_features.py)
        m = torch.load(f"{WORK}/{split}_clean/{i:03d}.pt")["shared"].float(); e = (torch.rand(c.shape, generator=g) * 2 - 1) * MAXD; T["delta"].append(-e); T["frame"].append(torch.full((len(c),), i)); T["cls"].append(l.repeat_interleave(DRAWS))
        for k, h in (("rec", "recorded"), ("rep", "repaired")): T[k].append(read(m, c + e, h, OFF5).half())
    T = {k: torch.cat(v) for k, v in T.items()}; torch.save(T, f); return T


def inputs(T, how, summary):
    if how == "nothing": return torch.zeros(len(T["delta"]), 128)
    f = T["rec" if how == "recorded" else "rep"].float()
    return f.mean(1) if summary == "mean" else torch.cat([f.mean(1), (f * OFF5[None, :, :1]).mean(1), (f * OFF5[None, :, 1:]).mean(1)], 1) if summary == "moments" else f.flatten(1)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); D, V = data("train"), data("val"); base = float(V["delta"].norm(dim=1).mean()) * CELL; out = dict(train=len(D["delta"]), val=len(V["delta"]), start_m=base, rows={}); print("boxes", len(D["delta"]), len(V["delta"]), "mean distance at the start %.3f m" % base, flush=True); fr = V["frame"].numpy()
    for how, summ in (("nothing", "mean"), ("recorded", "mean"), ("recorded", "moments"), ("recorded", "all"), ("repaired", "mean"), ("repaired", "moments"), ("repaired", "all")):
        X, Y = inputs(D, how, summ), inputs(V, how, summ); mu, sd = X.mean(0), X.std(0) + 1e-3; X, Y = (X - mu) / sd, (Y - mu) / sd; E, R, t0 = [], [], time.time()
        for seed in range(SEEDS):
            torch.manual_seed(seed); net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2)); steps = 4000; opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
            for _ in range(steps): k = torch.randint(0, len(X), (512,)); l = (net(X[k]) - D["delta"][k]).abs().mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            net.eval()
            with torch.no_grad(): p = net(Y)
            E.append(((p - V["delta"]).norm(dim=1) * CELL).numpy()); R.append(1 - float(((p - V["delta"]) ** 2).sum() / (V["delta"] ** 2).sum()))
        e = np.mean(E, 0); f = np.array([e[fr == i].mean() for i in np.unique(fr)]); out["rows"][f"{how}, {summ}"] = dict(error_m=float(e.mean()), sd_seeds=float(np.std([x.mean() for x in E])), explained=float(np.mean(R))); print(f"{how:9s} {summ:8s} remaining distance {e.mean():.3f} m (seeds +-{np.std([x.mean() for x in E]):.3f}), explained {np.mean(R):.3f}  {time.time()-t0:.0f} s", flush=True)
    json.dump(out, open(f"{H}/out/m2_jitter.json", "w"), indent=1)
