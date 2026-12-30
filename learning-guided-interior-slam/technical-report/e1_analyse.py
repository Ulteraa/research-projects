#!/usr/bin/env python3
"""E1 summary: error of the depth-based scale when the true factor is known."""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/e1/*.json"))]; S = sorted({r["sequence"] for r in R if r["sequence"] != "desk13"}); F = sorted({r["s"] for r in R})
err = lambda r, k: 100 * (r[k]["ratio"] - 1)
for k in ("default", "second"):
    print("==", k)
    for q in ["desk13", *S]:
        x = {r["s"]: err(r, k) for r in R if r["sequence"] == q}; b = next(r for r in R if r["sequence"] == q); print(f"  {q:32s} " + " ".join(f"{x.get(s, np.nan):+7.2f}" for s in F) + f"   K={b['keyframes']} median baseline {b['median_baseline']:.2f} m")
rot = {"freiburg1_360", "freiburg1_rpy"}; out = {}
for n, sel in (("all 12", lambda q: True), ("10 without 360 and rpy", lambda q: q not in rot), ("360 and rpy", lambda q: q in rot)):
    for k in ("default", "second"):
        e = np.abs([err(r, k) for r in R if r["sequence"] in S and sel(r["sequence"])]); out[f"{n}|{k}"] = dict(n=len(e), median=float(np.median(e)), p90=float(np.percentile(e, 90)), max=float(e.max()), above5=int((e > 5).sum())); print(n, k, {a: round(b, 2) for a, b in out[f'{n}|{k}'].items()})
for k in ("default", "calibrated"):
    e = np.abs([err(r, k) for r in R if r["sequence"] in S and r["sequence"] not in rot and "calibrated" in r]); print("intrinsics", k, len(e), "median", round(float(np.median(e)), 2), "max", round(float(e.max()), 2))
g = [(r["default"]["gap1"], r["default"]["gap2"], r["s"]) for r in R if r["sequence"] in S and r["sequence"] not in rot]
for s in F:
    q = np.array([(a - 1, b - 1) for a, b, t in g if t == s]) * 100; print(f"s={s}: mean signed error gap 1 {np.nanmean(q[:,0]):+.2f}%, gap 2 {np.nanmean(q[:,1]):+.2f}%")
json.dump(out, open(f"{H}/out/e1_summary.json", "w"), indent=1)
