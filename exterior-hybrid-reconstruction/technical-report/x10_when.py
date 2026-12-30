#!/usr/bin/env python3
"""X10: when does the refinement help? A second look at the results of X4, made AFTER the results were known (exploratory).
Every pair of photos inside one refined group is compared before and after the refinement. Usage: x10_when.py      (needs X2 to X4; writes out/x10_when.json)"""
from exlib import *
rows, sets = [], []
for n in SCENES:
    S = Scene(n); X4 = json.load(open(f"{H}/out/x4_{n}.json")); X3 = json.load(open(f"{H}/out/x3_{n}.json"))
    for tag, h in X4.items():
        if not tag.startswith("s"): continue
        ix = np.array(h["images"]); m = len(ix); d = np.load(f"{WORK}/vggt/{n}_{tag}.npz"); full = np.ones(m, bool); I, J = np.triu_indices(m, 1); a = pair_errors(d["extrinsic"][:, :, :3], d["extrinsic"][:, :, 3], S.R[ix], S.t[ix], full).max(1); b = pair_errors(np.array(h["R"]), np.array(h["t"]), S.R[ix], S.t[ix], full).max(1); assert len(a) == len(I)
        G = {p: (k, len(g["photos"]), o) for k, g in enumerate(h["groups"]) if g["used"] for p, o in zip(g["photos"], g["observations"])}; pos = {int(p): p for p in ix}; reg = len(X3[tag]["registered"])
        for i, j, x, y in zip(I, J, a, b):
            p, q = int(ix[i]), int(ix[j]); gp, gq = G.get(p), G.get(q); same = bool(gp and gq and gp[0] == gq[0]); rows.append(dict(scene=n, set=tag, size=gp[1] if same else 0, obs=min(gp[2], gq[2]) if same else 0, before=float(x), after=float(y)))
        sets.append(dict(scene=n, set=tag, registered=reg, largest=max([len(g["photos"]) for g in h["groups"] if g["used"]], default=0), before=float(np.median(a)), after=float(np.median(b)), before5=float((a <= 5).mean()), after5=float((b <= 5).mean())))
q = lambda R: dict(pairs=len(R), before=float(np.median([r["before"] for r in R])), after=float(np.median([r["after"] for r in R])), better2=float(np.mean([r["after"] < r["before"] / 2 for r in R])), worse2=float(np.mean([r["after"] > r["before"] * 2 for r in R])), before1=float(np.mean([r["before"] <= 1 for r in R])), after1=float(np.mean([r["after"] <= 1 for r in R])), before5=float(np.mean([r["before"] <= 5 for r in R])), after5=float(np.mean([r["after"] <= 5 for r in R]))) if R else None
out = dict(by_size={str(s): q([r for r in rows if r["size"] == s]) for s in range(0, 7) if s != 1}, by_observations={f"{lo}-{hi}": q([r for r in rows if r["size"] >= 3 and lo <= r["obs"] < hi]) for lo, hi in ((0, 25), (25, 50), (50, 100), (100, 200), (200, 10**6))}, inside=q([r for r in rows if r["size"]]), outside=q([r for r in rows if not r["size"]]), sets=sets)
for k in ("by_size", "by_observations"): print(k); [print("  ", a, {x: round(y, 2) for x, y in b.items()}) for a, b in out[k].items() if b]
print("inside", {x: round(y, 2) for x, y in out["inside"].items()}); print("outside", {x: round(y, 2) for x, y in out["outside"].items()})
for lab, f in (("classical program placed no photo", lambda r: r["registered"] == 0), ("placed 3 to 5", lambda r: 0 < r["registered"] < 6), ("placed all", lambda r: r["registered"] == 6)):
    R = [r for r in sets if f(r)]; out[lab] = dict(sets=len(R), refined=sum(r["largest"] > 0 for r in R), before5=float(np.mean([r["before5"] for r in R])) if R else None, after5=float(np.mean([r["after5"] for r in R])) if R else None, before=float(np.median([r["before"] for r in R])) if R else None, after=float(np.median([r["after"] for r in R])) if R else None); print(lab, out[lab])
R = [r for r in sets if r["registered"] == 0 and r["largest"] >= 3]; print("no photo placed, but a group of 3 or more was refined:", len(R), "sets, pairs within 5 deg", np.mean([r["before5"] for r in R]), "->", np.mean([r["after5"] for r in R])); print("groups: photos in a used group", np.mean([r["largest"] for r in sets]), "sets where the median error grew / fell / same:", sum(r["after"] > r["before"] * 1.05 for r in sets), sum(r["after"] < r["before"] / 1.05 for r in sets), sum(abs(np.log((r["after"] + 1e-9) / (r["before"] + 1e-9))) <= np.log(1.05) for r in sets)); P = [r for r in json.load(open(f"{H}/out/x5_poses.json")) if r["set"][0] == "s"]; sc = sorted({r["scene"] for r in P}); rng = np.random.default_rng(0)
for th in ("5", "1"):                                                  # hybrid minus network over all six-photo sets, interval from drawing whole scenes
    D = {n: [r["hybrid"]["solved"][th] - r["network"]["solved"][th] for r in P if r["scene"] == n] for n in sc}; B = [100 * np.mean(np.concatenate([D[n] for n in rng.choice(sc, len(sc))])) for _ in range(4000)]; out[f"gain_{th}"] = dict(points=float(100 * np.mean(np.concatenate(list(D.values())))), low=float(np.percentile(B, 2.5)), high=float(np.percentile(B, 97.5))); print("hybrid - network within", th, out[f"gain_{th}"])
json.dump(out, open(f"{H}/out/x10_when.json", "w"), indent=1)
