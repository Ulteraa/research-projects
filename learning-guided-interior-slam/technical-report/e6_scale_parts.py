#!/usr/bin/env python3
"""E6g: the scale rule on the eight recordings of ICL-NUIM, 40 cases. The measurements come from the unchanged script e1d_revised_anchor.py (stored in out/e6_scale), the parts of the rule from the functions of e1h_rule_parts.py.
Written before the results were read, after the first two cases (icl_living_0 and icl_living_1 with s = 1)."""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/e6_scale/*.json"))]; src = open(f"{H}/e1h_rule_parts.py").read()
ns = dict(np=np, D=D, RHO=1 / 3, BASE=0.20, SHARE=1 / 3, PAIRS=6); exec(src[src.index("def robust"):src.index("\nfinal = run()")], ns); run, rep = ns["run"], ns["rep"]; inf = float("inf")
V = {"one pass, always answer": np.array([100 * (d["one_pass"] - 1) for d in D]), "two starts, always answer": run(inf, 0, 0, 3), "baseline of 20 cm only": run(inf, 0.20), "agreement of the starts only": run(1 / 3, 0), "final rule": run()}
assert np.allclose(V["final rule"], [100 * (d["revised"] - 1) if d["accepted"] else np.nan for d in D], equal_nan=True); name = np.array([d["sequence"] for d in D])
safe = lambda e, k=slice(None): rep(e, k) if np.isfinite(e[k]).any() else dict(cases=len(e[k]), answers=0, above5=0, coverage=0.0)
out = dict(cases=len(D), variants={n: safe(e) for n, e in V.items()}, recordings={s: dict(keyframes=next(d["keyframes"] for d in D if d["sequence"] == s), pairs=next(d["pairs"] for d in D if d["sequence"] == s), baseline_m=next(d["median_baseline"] for d in D if d["sequence"] == s), rotation_deg=next(d["median_rotation"] for d in D if d["sequence"] == s), **{n: safe(e, name == s) for n, e in V.items()}) for s in sorted(set(name))},
           rows=[dict(sequence=d["sequence"], s=d["s"], used=d["used"], pairs=d["pairs"], accepted=d["accepted"], one_pass=float(a), two_starts=None if not np.isfinite(b) else float(b), revised=None if not np.isfinite(c) else float(c)) for d, a, b, c in zip(D, V["one pass, always answer"], V["two starts, always answer"], V["final rule"])])
# after the results were known: why the minimum baseline only costs answers here. Cases that only the minimum baseline refuses, and the error of a single depth motion (s = 1) compared with the 20 real recordings of the first test
g = V["agreement of the starts only"]; m = np.isfinite(g) & ~np.isfinite(V["final rule"]); out["refused_when_baseline_is_added"] = dict(cases=int(m.sum()), largest_error=float(np.abs(g[m]).max()))
B = json.load(open(f"{H}/out/e1d_summary.json")); real = [n for k in ("design", "unseen") for n in B[k]["by_recording"] if n != "desk13"]; t = lambda F: 100 * np.array([r["terr"] for f in F for r in json.load(open(f))["rows"]])
out["pair_translation_error_cm"] = {k: dict(recordings=len(F), pairs=len(t(F)), median=float(np.median(t(F))), p90=float(np.percentile(t(F), 90))) for k, F in (("real recordings", [f"{H}/out/e1d/{n}_1.000.json" for n in real]), ("new rooms", sorted(glob.glob(f"{H}/out/e6_scale/*_1.000.json"))))}
json.dump(out, open(f"{H}/out/e6_scale_parts.json", "w"), indent=1); f = lambda v: f"answers {v['answers']:2d}/{v['cases']:2d}" + (f"  median {v['median']:.2f}  90th {v['p90']:.2f}  max {v['max']:.1f}  above 5%: {v['above5']}" if v["answers"] else "")
for n, v in out["variants"].items(): print(f"{n:30s} {f(v)}")
for s, r in out["recordings"].items(): print(f"{s:14s} {r['keyframes']} keyframes, {r['pairs']} pairs, baseline {r['baseline_m']:.2f} m, rotation {r['rotation_deg']:.0f} deg | one pass: {f(r['one pass, always answer'])} | final: {f(r['final rule'])}")
print(out["refused_when_baseline_is_added"], out["pair_translation_error_cm"])
