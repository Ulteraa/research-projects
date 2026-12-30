#!/usr/bin/env python3
"""Summary of E1d: the revised scale rule on the recordings it was designed with and on recordings it had not seen."""
import collections, glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = {(d["sequence"], round(d["s"], 3)): d for d in (json.load(open(f)) for f in glob.glob(f"{H}/out/e1d/*.json"))}
HOLD = ["freiburg3_sitting_rpy", "freiburg2_rpy", "freiburg3_sitting_xyz", "freiburg3_sitting_halfsphere", "freiburg3_cabinet", "freiburg3_structure_texture_near", "freiburg3_teddy", "freiburg3_nostructure_texture_near_withloop"]
q = lambda x, p: float(np.percentile(np.abs(x), p)) if len(x) else float("nan"); out = {}
for part, names in (("design", sorted({k[0] for k in D if k[0] not in HOLD})), ("unseen", [n for n in HOLD if any(k[0] == n for k in D)])):
    C = [d for k, d in D.items() if k[0] in names]; one = 100 * np.array([d["one_pass"] - 1 for d in C]); rev = 100 * np.array([d["revised"] - 1 for d in C]); ok = np.array([d["accepted"] for d in C])
    o = dict(recordings=len(names), cases=len(C), accepted=int(ok.sum()), refused=int((~ok).sum()), one_pass_all=dict(median=q(one, 50), p90=q(one, 90), max=q(one, 100), above5=int((np.abs(one) > 5).sum())),
             one_pass_accepted=dict(median=q(one[ok], 50), p90=q(one[ok], 90), max=q(one[ok], 100), above5=int((np.abs(one[ok]) > 5).sum())), revised_accepted=dict(median=q(rev[ok], 50), p90=q(rev[ok], 90), max=q(rev[ok], 100), above5=int((np.abs(rev[ok]) > 5).sum())),
             one_pass_refused=dict(median=q(one[~ok], 50), max=q(one[~ok], 100), above5=int((np.abs(one[~ok]) > 5).sum()), below5=int((np.abs(one[~ok]) <= 5).sum())), by_recording={})
    for n in names:
        c = sorted((d for k, d in D.items() if k[0] == n), key=lambda d: d["s"]); a = [d for d in c if d["accepted"]]; r = [100 * (d["revised"] - 1) for d in a]
        o["by_recording"][n] = dict(cases=len(c), accepted=len(a), base=c[0]["median_baseline"], rot=c[0]["median_rotation"], one=[round(100 * (d["one_pass"] - 1), 2) for d in c], revised=[round(100 * (d["revised"] - 1), 2) if d["accepted"] else None for d in c], spread=float(max(r) - min(r)) if r else None, mean=float(np.mean(r)) if r else None)
    sp = [v["spread"] for v in o["by_recording"].values() if v["accepted"] >= 3]; o["median_spread_over_starts"] = float(np.median(sp)); o["spread_one_pass"] = float(np.median([max(v["one"]) - min(v["one"]) for v in o["by_recording"].values() if v["accepted"] >= 3])); out[part] = o
    print(f"== {part}: {o['recordings']} recordings, {o['cases']} cases, accepted {o['accepted']}, refused {o['refused']}"); [print("  ", k, {a: round(b, 2) for a, b in o[k].items()}) for k in ("one_pass_all", "one_pass_accepted", "revised_accepted", "one_pass_refused")]; print("   spread over the five starts: one pass", round(o["spread_one_pass"], 2), "revised", round(o["median_spread_over_starts"], 2))
    for n, v in o["by_recording"].items(): print(f"   {n:46s} {v['base']:.2f} m {v['rot']:4.1f} deg  acc {v['accepted']}/{v['cases']}  one {v['one']}  revised {v['revised']}")
# translation error of the pairs that count
P = [r for d in D.values() if d["accepted"] and abs(d["s"] - 1) < 1e-9 for r in d["rows"] if r["rho"] <= 1 / 3 and r["bm"] >= 0.2]; t = 100 * np.array([r["terr"] for r in P]); out["pair_translation_error_cm"] = dict(n=len(P), median=float(np.median(t)), p90=float(np.percentile(t, 90)))
print("pairs that count (s = 1):", out["pair_translation_error_cm"]); json.dump(out, open(f"{H}/out/e1d_summary.json", "w"), indent=1)
