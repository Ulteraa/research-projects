#!/usr/bin/env python3
"""X5: camera errors of the three ways on all photo sets (needs X2, X3, X4). Writes out/x5_poses.json.
A pair of photos counts as solved at an angle if both the relative rotation and the direction between the cameras are right within it; a lost photo loses its pairs."""
from exlib import *
rows = []; TH = (0.5, 1, 2, 5, 10)
for n in SCENES:
    if not all(os.path.exists(f"{H}/out/x{k}_{n}.json") for k in (3, 4)): continue
    S = Scene(n); X1, X3, X4 = (json.load(open(f"{H}/out/x{k}_{n}.json")) for k in (1, 3, 4)); links = {f"s{[0.40, 0.25, 0.15, 0.08, 0.03].index(s['bin'][0])}": s["link"] for s in X1["subsets"]}; links["c12"] = X1["consecutive"]["link"]
    for tag, h in X4.items():
        ix = np.array(h["images"]); f = f"{WORK}/vggt/{n}_{tag}.npz"; d = np.load(f); m = len(ix); full = np.ones(m, bool); E = {"network": pair_errors(d["extrinsic"][:, :, :3], d["extrinsic"][:, :, 3], S.R[ix], S.t[ix], full), "hybrid": pair_errors(np.array(h["R"]), np.array(h["t"]), S.R[ix], S.t[ix], full)}
        R, t, ok = np.tile(np.eye(3), (m, 1, 1)), np.zeros((m, 3)), np.zeros(m, bool)
        for q in X3[tag]["registered"]: k = [S.names[i] for i in ix].index(q["name"]); R[k], t[k], ok[k] = np.array(q["R"]), np.array(q["t"]), True
        E["classical"] = pair_errors(R, t, S.R[ix], S.t[ix], ok); r = dict(scene=n, set=tag, link=links.get(tag), photos=m, registered=int(ok.sum()), used_groups=[len(g["photos"]) for g in h["groups"] if g["used"]])
        for k, e in E.items(): w = e.max(1); r[k] = dict(solved={str(a): float((w <= a).mean()) for a in TH}, median=float(np.median(w)), all5=bool((w <= 5).all()), median_solved=float(np.median(w[w < 180])) if (w < 180).any() else None)
        rows.append(r)
json.dump(rows, open(f"{H}/out/x5_poses.json", "w"), indent=1); BIN = ["s0", "s1", "s2", "s3", "s4", "c12"]
for b in BIN:
    q = [r for r in rows if r["set"] == b]
    if q: print(f"{b:4s} sets {len(q):2d} link {np.mean([r['link'] for r in q]):.2f} registered {np.mean([r['registered']/r['photos'] for r in q]):.2f} |", " | ".join(f"{k}: <=5 {100*np.mean([r[k]['solved']['5'] for r in q]):4.0f}% <=1 {100*np.mean([r[k]['solved']['1'] for r in q]):4.0f}% all5 {sum(r[k]['all5'] for r in q)}/{len(q)} med {np.median([r[k]['median'] for r in q]):6.2f}" for k in ("classical", "network", "hybrid")))
