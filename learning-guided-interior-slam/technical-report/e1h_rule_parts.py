#!/usr/bin/env python3
"""E1h: which part of the revised scale rule does the work, and how much do its three limits matter? Uses only the stored pair measurements of E1d (105 cases), so nothing is measured again.
This is an analysis after the fact: the rule itself was fixed before the unseen recordings were used (out/e1d_rule_frozen.txt) and was not changed."""
import glob, itertools, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/e1d/*.json"))]; assert len(D) == 105
HOLD = ["freiburg3_sitting_rpy", "freiburg2_rpy", "freiburg3_sitting_xyz", "freiburg3_sitting_halfsphere", "freiburg3_cabinet", "freiburg3_structure_texture_near", "freiburg3_teddy", "freiburg3_nostructure_texture_near_withloop"]; ROT = ["freiburg1_360", "freiburg1_rpy", "freiburg3_sitting_rpy", "freiburg2_rpy"]
unseen, rot = np.array([d["sequence"] in HOLD for d in D]), np.array([d["sequence"] in ROT for d in D]); RHO, BASE, SHARE, PAIRS = 1 / 3, 0.20, 1 / 3, 6


def robust(q):
    """robust_scale of tumlib.py: median, cut at max(0.08, 3 * 1.4826 * MAD), median."""
    q = np.asarray(q, float)
    if len(q) < 3: return np.nan
    m = np.median(q); k = abs(q - m) <= max(0.08, 3 * 1.4826 * np.median(abs(q - m))); return float(np.median(q[k])) if k.sum() >= 3 else np.nan


def run(rho=RHO, base=BASE, share=SHARE, pairs=PAIRS):
    """Error in per cent for every case; nan: refused."""
    e = []
    for d in D:
        q = [r["q"] for r in d["rows"] if r["rho"] <= rho and r["bm"] >= base]; g = robust(q); e.append(100 * (g / d["s"] - 1) if len(q) >= max(pairs, share * d["pairs"]) and np.isfinite(g) else np.nan)
    return np.array(e)


def rep(e, k=slice(None)):
    e = abs(e[k]); a = e[np.isfinite(e)]; return dict(cases=len(e), answers=len(a), median=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max()), above5=int((a > 5).sum()), coverage=len(a) / len(e), risk=float((a > 5).mean()))


final = run(); assert np.allclose(final, [100 * (d["revised"] - 1) if d["accepted"] else np.nan for d in D], equal_nan=True)            # the stored decisions and values of all 105 cases
inf = float("inf"); V = {"one pass, always answer": np.array([100 * (d["one_pass"] - 1) for d in D]), "two starts, always answer": run(inf, 0, 0, 3), "baseline of 20 cm only": run(inf, BASE), "agreement of the starts only": run(RHO, 0), "final rule": final}
assert all(np.isfinite(V[k]).all() for k in ("one pass, always answer", "two starts, always answer"))
out = dict(variants={n: dict(all=rep(e), design=rep(e, ~unseen), unseen=rep(e, unseen), rotation_answers=int(np.isfinite(e[rot]).sum()), rotation_cases=int(rot.sum())) for n, e in V.items()}); grid = []
for r, b, s in itertools.product((1 / 6, 1 / 4, 1 / 3, 5 / 12, 1 / 2), (0.10, 0.15, 0.20, 0.25, 0.30), (1 / 6, 1 / 4, 1 / 3, 5 / 12, 1 / 2)): e = run(r, b, s); grid.append(dict(agreement=r, baseline_m=b, share=s, rotation_answers=int(np.isfinite(e[rot]).sum()), **{k: v for k, v in rep(e).items() if k != "cases"}))
out["grid"] = grid; z = lambda G, k: [min(g[k] for g in G), max(g[k] for g in G)]; W = lambda G: dict(combinations=len(G), coverage=z(G, "coverage"), risk=z(G, "risk"), median=z(G, "median"), max=z(G, "max"), with_rotation_answers=sum(g["rotation_answers"] > 0 for g in G), most_rotation_answers=max(g["rotation_answers"] for g in G))
out["summary"], out["by_baseline"] = W(grid), {f"{b:.2f}": W([g for g in grid if g["baseline_m"] == b]) for b in (0.10, 0.15, 0.20, 0.25, 0.30)}

# is the share of pairs that count a better sign of a wrong answer than the spread of the pair factors? cases in the order of each sign, same estimate for both (two starts, no rule)
err = abs(V["two starts, always answer"]) > 5; mad = np.array([np.median(abs(np.array([r["q"] for r in d["rows"]]) - np.median([r["q"] for r in d["rows"]]))) for d in D])
def mean_risk(s):
    o = np.argsort(-s, kind="stable"); v, e = s[o], err[o].astype(float)
    for x in np.unique(v): e[v == x] = e[v == x].mean()                                                                              # ties count with their mean
    return float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean())
out["signs"] = dict(mean_risk_over_coverage={"share of pairs that count": mean_risk(np.array([d["used"] / d["pairs"] for d in D])), "small spread of the pair factors": mean_risk(-mad), "share of pairs that pass the usual checks": mean_risk(np.array([d["both"] / d["pairs"] for d in D])), "random order": float(err.mean())}, cases_above_5=int(err.sum()))
json.dump(out, open(f"{H}/out/e1h_rule_parts.json", "w"), indent=1)
for p in ("all", "design", "unseen"):
    print(p); [print(f"   {n:30s} answers {v[p]['answers']:3d}/{v[p]['cases']:3d}  median {v[p]['median']:.2f}  90th {v[p]['p90']:.2f}  max {v[p]['max']:.1f}  above 5%: {v[p]['above5']:2d} ({100*v[p]['risk']:.1f}%)" + (f"  rotation cases answered {v['rotation_answers']}/{v['rotation_cases']}" if p == "all" else "")) for n, v in out["variants"].items()]
print(json.dumps(out["summary"])); [print("   baseline", k, "m", json.dumps(v)) for k, v in out["by_baseline"].items()]; print(json.dumps(out["signs"]))
