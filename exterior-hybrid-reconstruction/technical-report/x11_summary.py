#!/usr/bin/env python3
"""X11: summary of the dense tests (X6) over the scenes. Writes out/x11_summary.json and prints tables. 95% intervals: bootstrap over scenes."""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); V = ["network", "refined", "refined1", "refined+", "reference"]; rng = np.random.default_rng(0)
F = {f.split("x6_")[1][:-9]: json.load(open(f)) for f in sorted(glob.glob(f"{H}/out/x6_*_c12.json"))}; S = list(F); N = len(S); out = dict(scenes=S)
ci = lambda x, f=np.mean: [float(np.percentile(f(np.asarray(x)[rng.integers(0, len(x), (20000, len(x)))], 1), q)) for q in (2.5, 97.5)]
get = lambda s, v, k, key: F[s]["results"][v][k][key] if key in ("median", "mean", "kept") else F[s]["results"][v][k]["10"][key]
print(f"{'scene':14s} dist |  scale of centres/tracks against the scan (%) | median distance (cm), five variants            | F1 at 10 cm")
out["scale"] = {}
for s in S:
    d, sc = F[s], F[s]["scales"]; t = float(np.median(d["photo_scale"])); a = dict(centres=100 * (sc["refined"] / sc["best"] - 1), network=100 * (sc["network"] / sc["best"] - 1), depth_refined=100 * d["depth"]["one_scale_refined"], depth_tracks=100 * d["depth"]["one_scale_tracks"], depth_photo=100 * d["depth"]["per_photo_tracks"], depth_best=100 * d["depth"]["one_scale_best"], depth_photo_best=100 * d["depth"]["per_photo_best"], distance=d["median_distance"], track_points=d["track_points"], cover=float(np.mean(d["cover"]))); out["scale"][s] = a
    print(f"{s:14s} {d['median_distance']:5.1f} | centres {a['centres']:+6.2f} network {a['network']:+6.2f} depth err: centres {a['depth_refined']:5.2f} tracks {a['depth_tracks']:5.2f} photo {a['depth_photo']:5.2f} best {a['depth_best']:5.2f} best photo {a['depth_photo_best']:5.2f} pts {d['track_points']:5d} | " + " ".join(f"{100*get(s,v,'all','median'):6.1f}" for v in V) + " | " + " ".join(f"{100*get(s,v,'all','f1'):5.1f}" for v in V))
out["dense"] = {}
for k in ("all", "0.33", "0.33u", "0.50", "0.67"):
    for m in ("median", "precision", "recall", "f1"):
        X = np.array([[100 * get(s, v, k, m) for v in V] for s in S]); out["dense"][f"{k} {m}"] = dict(mean=X.mean(0).tolist(), median=np.median(X, 0).tolist())
    M, P, R, Q = (np.array([[100 * get(s, v, k, m) for v in V] for s in S]) for m in ("median", "precision", "recall", "f1")); print(f"filter {k:6s} mean over {N} scenes: median cm {M.mean(0).round(1)} (middle {np.median(M,0).round(1)}) P {P.mean(0).round(1)} R {R.mean(0).round(1)} F1 {Q.mean(0).round(1)}")
G = lambda a, b, k="all", m="f1": np.array([100 * (get(s, a, k, m) - get(s, b, k, m)) for s in S])
out["gain"] = {}
for a, b in (("refined", "network"), ("refined1", "refined"), ("refined+", "refined"), ("refined+", "refined1"), ("reference", "refined1"), ("reference", "refined+"), ("refined1", "network")):
    x, y = G(a, b), np.array([np.log(get(s, a, "all", "median") / get(s, b, "all", "median")) for s in S]); c, e = ci(x), ci(y); out["gain"][f"{a} - {b}"] = dict(f1=float(x.mean()), f1_ci=c, better=int((x > 0).sum()), ratio=float(np.exp(y.mean())), ratio_ci=[float(np.exp(v)) for v in e], better_median=int((y < 0).sum())); print(f"{a:9s} - {b:9s}: F1 {x.mean():+5.1f} [{c[0]:+.1f}, {c[1]:+.1f}] better in {(x>0).sum()} of {N} | median distance times {np.exp(y.mean()):.2f} [{np.exp(e[0]):.2f}, {np.exp(e[1]):.2f}] better in {(y<0).sum()}")
# filter: change of F1, shares removed and the threshold of the proposition
out["filter"] = []
for s in S + ["p12"]:
    D = F[s] if s != "p12" else json.load(open(f"{H}/out/x6_courtyard_p12.json"))
    for v in V:
        for k in ("0.33", "0.50", "0.67", "0.33u"):
            A, B = D["results"][v]["all"], D["results"][v][k]; L = B["lost"]; w, r = L["wrong tested"] + L["wrong untested"], L["right tested"] + L["right untested"]; P, R = A["10"]["precision"], A["10"]["recall"]; out["filter"].append(dict(scene=s, variant=v, share=k, w=w, r=r, need=1 + P / (R * (1 - P)), ratio=w / max(r, 1e-6), gain=100 * (B["10"]["f1"] - A["10"]["f1"]), dP=100 * (B["10"]["precision"] - P), dR=100 * (B["10"]["recall"] - R), P=P, R=R, w_tested=L["wrong tested"], w_untested=L["wrong untested"], r_tested=L["right tested"], r_untested=L["right untested"]))
for k in ("0.33", "0.33u", "0.50", "0.67"):
    x = [q for q in out["filter"] if q["share"] == k and q["scene"] != "p12"]; g = np.array([q["gain"] for q in x]); p = np.array([q["ratio"] > q["need"] for q in x]); print(f"filter {k:5s}: F1 change mean {g.mean():+.1f}, better in {(g>0).sum()} of {len(x)}; precision {np.mean([q['dP'] for q in x]):+.1f} recall {np.mean([q['dR'] for q in x]):+.1f}; rule says better in {p.sum()}, agrees in {(p==(g>0)).sum()}; removed right {100*np.mean([q['r'] for q in x]):.0f}% (tested {100*np.mean([q['r_tested'] for q in x]):.0f}%), wrong {100*np.mean([q['w'] for q in x]):.0f}% (tested {100*np.mean([q['w_tested'] for q in x]):.0f}%)")
json.dump(out, open(f"{H}/out/x11_summary.json", "w"), indent=1)
# --- second part: photographs outside the refined group, scale of every photograph, filter by variant
J4 = {s: json.load(open(f"{H}/out/x4_{s}.json"))["c12"] for s in S}; out["joined"] = {s: int(max([len(g["photos"]) for g in J4[s]["groups"] if g["used"]] or [0])) for s in S}; full = [s for s in S if out["joined"][s] >= 11]; print("photos in the refined group", out["joined"], "| scenes with at least 11 of 12:", len(full))
out["gain_joined"] = {}
for a, b in (("refined", "network"), ("refined1", "refined"), ("refined+", "refined"), ("reference", "refined+")):
    k = [S.index(s) for s in full]; x, y = G(a, b)[k], np.array([np.log(get(s, a, "all", "median") / get(s, b, "all", "median")) for s in full]); c, e = ci(x), ci(y); out["gain_joined"][f"{a} - {b}"] = dict(f1=float(x.mean()), f1_ci=c, better=int((x > 0).sum()), ratio=float(np.exp(y.mean())), ratio_ci=[float(np.exp(v)) for v in e], better_median=int((y < 0).sum())); print(f"joined scenes: {a:9s} - {b:9s}: F1 {x.mean():+5.1f} [{c[0]:+.1f}, {c[1]:+.1f}] better in {(x>0).sum()} of {len(full)} | median times {np.exp(y.mean()):.2f} [{np.exp(e[0]):.2f}, {np.exp(e[1]):.2f}] better in {(y<0).sum()}")
M = np.array([[100 * get(s, v, "all", "median") for v in V] for s in full]); Q = np.array([[100 * get(s, v, "all", "f1") for v in V] for s in full]); print("joined scenes: median cm", M.mean(0).round(1), "middle", np.median(M, 0).round(1), "F1", Q.mean(0).round(1)); out["joined_levels"] = dict(median_mean=M.mean(0).tolist(), median_middle=np.median(M, 0).tolist(), f1=Q.mean(0).tolist())
ph = [(s, i, F[s]["oracle_scale"][i], F[s]["photo_scale"][i], next((g["focal"][g["photos"].index(J4[s]["images"][i])] for g in J4[s]["groups"] if g["used"] and J4[s]["images"][i] in g["photos"]), None)) for s in S for i in range(12)]; out["photos"] = ph
A = np.array([[p[2], p[3]] for p in ph if p[0] in full]); a, b = 100 * np.abs(1 / A[:, 0] - 1), 100 * np.abs(A[:, 1] / A[:, 0] - 1); out["photo_error"] = dict(n=len(A), centres_median=float(np.median(a)), centres_p90=float(np.percentile(a, 90)), points_median=float(np.median(b)), points_p90=float(np.percentile(b, 90)), correlation=float(np.corrcoef(np.log(A.T))[0, 1])); print("scale of a photograph against the laser scan, %", out["photo_error"])
w = [(s, np.array([(np.log(p[2]), np.log(p[4])) for p in ph if p[0] == s and p[4]])) for s in full]; out["focal_corr"] = {s: float(np.corrcoef(x.T)[0, 1]) for s, x in w}; print("within a scene, correlation of the scale of a photograph with the change of its focal length", {k: round(v, 2) for k, v in out["focal_corr"].items()}, "median", round(float(np.median(list(out["focal_corr"].values()))), 2)); D_ = np.concatenate([x - x.mean(0) for _, x in w]); print("pooled inside scenes: corr", np.corrcoef(D_.T)[0, 1].round(2), "slope", (D_[:, 0] @ D_[:, 1] / (D_[:, 1] @ D_[:, 1])).round(2)); out["focal_pooled"] = float(np.corrcoef(D_.T)[0, 1])
out["focal_change"] = {s: float(np.median([p[4] for p in ph if p[0] == s and p[4]])) for s in S}; print("median focal change", {k: round(v, 3) for k, v in out["focal_change"].items()})
# --- third part: one scene (Terrains) rules the averages of the scale; medians over the scenes; where the repair beats the reference
rng3 = np.random.default_rng(3); ci3 = lambda x: [float(q) for q in np.percentile(x[rng3.integers(0, len(x), (20000, len(x)))].mean(1), [2.5, 97.5])]; out["gain_more"] = {}
for lab, T in (("all", S), ("without terrains", [s for s in S if s != "terrains"]), ("joined", full), ("joined without terrains", [s for s in full if s != "terrains"])):
    for a, b in (("refined", "network"), ("refined1", "refined"), ("refined+", "refined")):
        x = G(a, b)[[S.index(s) for s in T]]; c = ci3(x); out["gain_more"][f"{lab}: {a} - {b}"] = dict(mean=float(x.mean()), low=c[0], high=c[1], median=float(np.median(x)), up=int((x > 0).sum()), down=int((x < 0).sum()), scenes=len(T)); print(f"{lab:24s} {a:9s} - {b:9s} F1 mean {x.mean():+5.1f} [{c[0]:+.1f}, {c[1]:+.1f}] median {np.median(x):+5.1f}, up in {(x>0).sum()}, down in {(x<0).sum()} of {len(T)}")
out["beats_reference"] = {s: float(G("refined+", "reference")[S.index(s)]) for s in S if G("refined+", "reference")[S.index(s)] > 0}; print("one scale per photograph beats the reference cameras in", {k: round(v, 1) for k, v in out["beats_reference"].items()})
for v in V + ["all"]:
    x = [q for q in out["filter"] if q["share"] == "0.33" and q["scene"] != "p12" and (q["variant"] == v or v == "all")]; g = np.array([q["gain"] for q in x]); rule = np.array([q["ratio"] > q["need"] for q in x]); print(f"filter at 0.33, {v:9s}: change F1 {g.mean():+.1f}, P {np.mean([q['dP'] for q in x]):+.1f}, R {np.mean([q['dR'] for q in x]):+.1f}; raised in {(g>0).sum()}/{len(x)}; removed wrong {100*np.mean([q['w'] for q in x]):.0f}% right {100*np.mean([q['r'] for q in x]):.0f}%; median ratio {np.median([q['ratio'] for q in x]):.2f} needed {np.median([q['need'] for q in x]):.2f}; rule yes & gain {(rule&(g>0)).sum()}, rule yes & loss {(rule&(g<=0)).sum()}, rule no & gain {(~rule&(g>0)).sum()}, rule no & loss {(~rule&(g<=0)).sum()}; gains in the exceptions {np.round(g[~rule&(g>0)],1)}")
json.dump(out, open(f"{H}/out/x11_summary.json", "w"), indent=1)
