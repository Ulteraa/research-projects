#!/usr/bin/env python3
"""E0: re-analysis of the records stored with the project release (no images needed).

(a) exact split of the rigid trajectory error into a shape part and a scale part,
(b) influence of the pair selection on the depth-based scale."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "project_results")
a = json.load(open(f"{P}/desk_tsdf_ablation.json")); r = json.load(open(f"{P}/rgbd_metric_scale.json"))
se3 = a["trajectory_alignment"]["se3"]["rmse_m"]; sim = a["trajectory_alignment"]["sim3"]["rmse_m"]
s = a["trajectory_alignment"]["sim3"]["scale"]; g = a["rgbd_metric_scale_evaluation"]["estimated_scale"]
got = a["rgbd_metric_scale_evaluation"]["se3_rmse_after_fixed_rgbd_scale_m"]
sx = np.sqrt(se3**2 - sim**2) / abs(s - 1)
print("== exact split, 13 keyframes")
print(f"e_SE3={se3*100:.4f} cm  e_Sim3={sim*100:.4f} cm  s*={s:.6f}  -> sigma_x={sx*100:.3f} cm")
pred = np.sqrt(sim**2 + (s - g)**2 * sx**2)
print(f"predicted e(g={g:.5f}) = {pred*100:.6f} cm, recorded {got*100:.6f} cm, difference {abs(pred-got)*1e6:.4f} micrometre")
print(f"share of squared error due to scale before {100*(1-sim**2/se3**2):.2f}%, after {100*(1-sim**2/got**2):.2f}%")
print(f"interval of g that keeps e(g) below 2 cm: s* +- {np.sqrt(0.02**2-sim**2)/sx:.4f}")
d = open(f"{P}/scale_diagnostic.txt").read()
print("== pairs")
v = r["pair_results"]
acc = [p for p in v if p.get("accepted_initially")]; inl = [p for p in v if p.get("accepted_robustly")]
q = lambda L: np.array([p["projection_scale"] for p in L])
print("tested", len(v), "accepted", len(acc), "inliers", len(inl), "median", np.median(q(inl)))
allv = np.array([p["projection_scale"] for p in v if "projection_scale" in p])
print(f"mean of all {len(allv)} = {allv.mean():.4f}, median of all = {np.median(allv):.4f}")
for gap in (1, 2):
    x = q([p for p in inl if p["gap"] == gap]); print(f"gap {gap}: n={len(x)} median={np.median(x):.4f} mean={x.mean():.4f} sd={x.std(ddof=1):.4f}")
x = q(inl)
loo = [np.median(np.delete(x, i)) for i in range(len(x))]; print(f"leave one pair out: {min(loo):.4f} .. {max(loo):.4f}")
kf = sorted({p["source_index"] for p in inl} | {p["target_index"] for p in inl})
lok = [np.median(q([p for p in inl if k not in (p["source_index"], p["target_index"])])) for k in kf]
print(f"leave one keyframe out ({len(kf)}): {min(lok):.4f} .. {max(lok):.4f}")
rng = np.random.default_rng(0); B = []
for _ in range(20000):                       # keyframe-block bootstrap: keep pairs whose keyframes were both drawn
    w = np.bincount(rng.integers(0, len(kf), len(kf)), minlength=len(kf))
    ww = np.array([w[kf.index(p["source_index"])] * w[kf.index(p["target_index"])] for p in inl])
    if ww.sum() < 3: continue
    o = np.argsort(x); c = np.cumsum(ww[o]); B.append(x[o][np.searchsorted(c, c[-1] / 2)])
print("keyframe-block bootstrap 95%%: %.4f .. %.4f" % tuple(np.percentile(B, [2.5, 97.5])))
print("pair bootstrap in the project: %.4f .. %.4f" % tuple(r["bootstrap_95_percent_interval"]))
b = np.array([p["estimated_baseline_m"] for p in inl]); print("baselines of inlier pairs: %.3f .. %.3f m" % (b.min(), b.max()))
rep = json.load(open(f"{P}/desk_tsdf_ablation_repeated.json"))["aggregate"]
for k, m in rep.items():
    print(k, " ".join(f"{n}={100*m[n]['mean']:.3f}+-{100*m[n]['std']:.3f}" for n in ("rmse_m", "median_m", "p95_m", "coverage_below_2cm", "coverage_below_5cm")))
