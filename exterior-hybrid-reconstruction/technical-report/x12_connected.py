#!/usr/bin/env python3
"""X12: a gap in the rules of X4, closed after the results were known. Usage: x12_connected.py [folder for a second dense run]      -> out/x12_connected.json
X4 removes photographs from a group one by one, but does not check that the rest is still connected. Two parts without a common match then keep a free position and scale.
(1) counts such groups in all sets; (2) repeats X4 for them with one more rule: a group that falls apart is treated as several groups."""
import glob, inspect
import x4_hybrid as x4
from x4_hybrid import *
OLD = "g, r, s, c = [g[j] for j in keep], r[keep], s[keep], c[keep]; k = min(k, len(ROUNDS) - 1); continue"
NEW = """g, r, s, c = [g[j] for j in keep], r[keep], s[keep], c[keep]; k = min(k, len(ROUNDS) - 1)
                parts = groups({(a, b): v for (a, b), v in M.items() if a in g and b in g}, n, MIN_LINK)
                if len(parts) != 1 or len(parts[0]) != len(g): todo[:0] = parts; why = "falls apart"; break
                continue"""
src = inspect.getsource(x4.refine); assert src.count(OLD) == 1; ns = dict(vars(x4)); exec(src.replace(OLD, NEW), ns); refine2 = ns["refine"]
out = dict(used_groups=0, sets={})
for f in sorted(glob.glob(f"{H}/out/x4_*.json")):
    name = f.split("x4_")[1][:-5]; D = json.load(open(f)); S = Scene(name)
    for tag, v in D.items():
        ix = v["images"]; M = database(f"{WORK}/colmap/{name}/db.db", [S.names[i] for i in ix])[1]
        for g in v["groups"]:
            if not g.get("used"): continue
            out["used_groups"] += 1; q = [ix.index(p) for p in g["photos"]]; parts = groups({(a, b): x for (a, b), x in M.items() if a in q and b in q}, len(ix), MIN_LINK)
            if sum(map(len, parts)) == len(q) and len(parts) == 1: continue
            d = dict(np.load(f"{WORK}/vggt/{name}_{tag}.npz")); R, t, cams, info = refine2(d, S, f"{WORK}/colmap/{name}/db.db"); ok = np.ones(len(ix), bool); I = np.array(ix); P = np.array([(i, j) for i in range(len(ix)) for j in range(i + 1, len(ix))])
            e = {k: pair_errors(a, b, S.R[I], S.t[I], ok) for k, a, b in (("network", d["extrinsic"][:, :, :3], d["extrinsic"][:, :, 3]), ("frozen rules", np.array(v["R"]), np.array(v["t"])), ("with the check", R, t))}
            r = {k: dict(rotation=float(np.median(x[:, 0])), direction=float(np.median(x[:, 1])), right5=float((x.max(1) <= 5).mean()), right1=float((x.max(1) <= 1).mean())) for k, x in e.items()}; out["sets"][f"{name} {tag}"] = dict(parts=parts, errors=r, groups=info); print(name, tag, "parts", parts, {k: {a: round(b, 2) for a, b in x.items()} for k, x in r.items()}, [(g["photos"], g["used"]) for g in info], flush=True)
            if len(sys.argv) > 1: D2 = json.load(open(f)); D2[tag] = dict(images=ix, R=R.tolist(), t=t.tolist(), focal=cams[:, 0].tolist(), groups=info, seconds=0); json.dump(D2, open(f"{sys.argv[1]}/out/x4_{name}.json", "w"))
print("used groups", out["used_groups"], "not connected", len(out["sets"])); json.dump(out, open(f"{H}/out/x12_connected.json", "w"), indent=1)
