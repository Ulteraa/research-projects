#!/usr/bin/env python3
"""M6: the noise of a difference between two fusers that see the same frames. Usage: m6_pairs.py [condition]  -> out/m6_pairs.json      (needs the boxes that m4_fusers.py test leaves in BEV_WORK)
For every pair of fusers: difference of the scores, and its deviation if the frames are drawn again in blocks of four seconds, with the same draw for both. Pairs of two random starts of the same fuser show the noise of the training. At the end: every module (mean of its random starts) against the public fuser."""
from m_eval import *
from collections import defaultdict
import itertools
import multiprocessing as mp
COND = sys.argv[1] if len(sys.argv) > 1 else "clean@2"; T, frames = {}, None
for n in ("public_0", "gate_0", "gate_1", "conv+fail_0", "conv+fail_1", "gate+fail_0", "gate+fail_1", "fixed+fail_0", "fixed+fail_1"):
    f = f"{WORK}/pred_{n}_{COND}.pt"
    if not os.path.exists(f): print("missing", n); continue
    pred, frames = torch.load(f, weights_only=False); e = devkit(pred); keep = {e.tokens[i] for i in frames}
    for B in (e.gt_boxes, e.pred_boxes): B.boxes = defaultdict(list, {k: v for k, v in B.boxes.items() if k in keep})
    T[n] = Table(e); s = T[n].score(); o = official(e); assert abs(s["mAP"] - o["mAP"]) < 1e-9 and abs(s["NDS"] - o["NDS"]) < 1e-9; print(n, "mAP %.4f NDS %.4f" % (s["mAP"], s["NDS"]), flush=True)
tokens = next(iter(T.values())).tokens; scene = np.array([nusc().get("sample", tokens[i])["scene_token"] for i in frames]); frames = np.array(frames); rng = np.random.default_rng(20261230); L = 4; W1000 = []
for _ in range(1000):
    w = np.zeros(len(tokens)); W1000.append(w)
    for q in sorted(set(scene)): k = frames[scene == q]; st = rng.integers(0, len(k), int(np.ceil(len(k) / L))); np.add.at(w, k[(st[:, None] + np.arange(L)).ravel()[: len(k)] % len(k)], 1)      # every second frame: a block of four is four seconds
def scores(n): return np.array([[r["mAP"], r["NDS"]] for r in map(T[n].score, W1000)])                 # the same 1,000 draws for every fuser
with mp.get_context("fork").Pool(min(4, len(T))) as pool: D = dict(zip(T, pool.map(scores, T, chunksize=1)))
S = {n: T[n].score() for n in T}; out = dict(condition=COND, frames=len(frames), single={n: dict(mAP=S[n]["mAP"], NDS=S[n]["NDS"], sd_mAP=float(D[n][:, 0].std()), sd_NDS=float(D[n][:, 1].std())) for n in T}, pairs={})
for a, b in itertools.combinations(T, 2):
    d = D[b] - D[a]; out["pairs"][f"{b} - {a}"] = r = dict(mAP=S[b]["mAP"] - S[a]["mAP"], NDS=S[b]["NDS"] - S[a]["NDS"], sd_mAP=float(d[:, 0].std()), sd_NDS=float(d[:, 1].std()), low_mAP=float(np.quantile(d[:, 0], .025)), high_mAP=float(np.quantile(d[:, 0], .975)), low_NDS=float(np.quantile(d[:, 1], .025)), high_NDS=float(np.quantile(d[:, 1], .975)), same_module=a[:-2] == b[:-2]); print(f"{b:13s} - {a:13s} mAP {r['mAP']:+.4f} (sd {r['sd_mAP']:.4f})  NDS {r['NDS']:+.4f} (sd {r['sd_NDS']:.4f})" + ("   same module" if r["same_module"] else ""))
groups = defaultdict(list)
for n in T: groups[n[:-2]].append(n)
out["modules"] = {}                                                                                    # mean over the random starts of a module, minus the public fuser
for m, ns in groups.items():
    if m == "public": continue
    d = np.mean([D[n] for n in ns], 0) - D["public_0"]; out["modules"][m] = r = {k: dict(change=float(np.mean([S[n][k] for n in ns]) - S["public_0"][k]), low=float(np.quantile(d[:, i], .025)), high=float(np.quantile(d[:, i], .975))) for i, k in enumerate(("mAP", "NDS"))} | dict(starts=len(ns)); print(f"{m:11s} - public  mAP {r['mAP']['change']:+.4f} [{r['mAP']['low']:+.4f}, {r['mAP']['high']:+.4f}]  NDS {r['NDS']['change']:+.4f} [{r['NDS']['low']:+.4f}, {r['NDS']['high']:+.4f}]  ({len(ns)} starts)")
json.dump(out, open(f"{H}/out/m6_pairs{'' if COND == 'clean@2' else '_' + COND.replace(' ', '_')}.json", "w"), indent=1)
