#!/usr/bin/env python3
"""E6h: why do the persistent planes not close a room in many maps of the two new rooms? For every side of the real room: was its wall seen (a candidate plane within 15 cm), and was the plane rejected, and why?
An analysis after the fact, not part of the plan. Uses only the stored results in out/e6_maps. Writes out/e6_refused_maps.json"""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); REFS = {r: json.load(open(f"{H}/out/e6_reference_{r}.json")) for r in ("living", "office")}; rows = []
for f in sorted(glob.glob(f"{H}/out/e6_maps/*.json")):
    for d in json.load(open(f)):
        if "angle_rad" not in (d["manhattan"] or {}): rows.append(dict(seq=d["seq"], keyframes=d["keyframes"], box=False, sides=None)); continue
        a = d["manhattan"]["angle_rad"]; C = np.array(REFS[d["seq"].split("_")[1]]["corners"][d["seq"]]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]).T; S = {}
        for i, ax in enumerate("xy"):
            v = np.sort(C[:, i]); real = (v[:2].mean(), v[2:].mean()); P = d[ax] or []
            for n, c in zip(("min", "max"), real):
                near = [p for p in P if abs(p["coordinate_m"] - c) < .15]; b = max(near, key=lambda p: p["support_points"], default=None); S[f"{ax}_{n}"] = None if b is None else dict(persistent=b["persistent"], height_m=b["vertical_span_m"], length_m=b["tangent_span_m"], points=b["support_points"], cells=b["occupied_cells"])
            inside = [p for p in P if p["persistent"] and real[0] + .3 < p["coordinate_m"] < real[1] - .3]; S[f"{ax}_tall_planes_inside"] = len(inside); S[f"{ax}_tall_planes_outside"] = sum(p["persistent"] and not real[0] - .3 < p["coordinate_m"] < real[1] + .3 for p in P)
        rows.append(dict(seq=d["seq"], keyframes=d["keyframes"], box=d["box"] is not None, sides=S))
W = ("x_min", "x_max", "y_min", "y_max"); N = [r for r in rows if not r["box"] and r["sides"]]; out = dict(maps=len(rows), without_box=sum(not r["box"] for r in rows), not_seen=0, rejected=0, heights=[], maps_all_walls_seen=0, maps_wall_not_seen=0, tall_planes_inside=sum(r["sides"][f"{a}_tall_planes_inside"] for r in rows if r["sides"] for a in "xy"), tall_planes_outside=sum(r["sides"][f"{a}_tall_planes_outside"] for r in rows if r["sides"] for a in "xy"))
for r in N:
    s = [r["sides"][w] for w in W]; out["not_seen"] += sum(x is None for x in s); q = [x for x in s if x is not None and not x["persistent"]]; out["rejected"] += len(q); out["heights"] += [x["height_m"] for x in q]; out["maps_wall_not_seen"] += any(x is None for x in s); out["maps_all_walls_seen"] += all(x is not None for x in s)
# near misses: maps without a box in which a persistent plane that is not a real wall forms a pair with a persistent plane on the other side; the gate asks for a distance of at least 2.0 m
near = []
for f in sorted(glob.glob(f"{H}/out/e6_maps/*.json")):
    for d in json.load(open(f)):
        if d["box"] is not None or "angle_rad" not in (d["manhattan"] or {}): continue
        a = d["manhattan"]["angle_rad"]; C = np.array(REFS[d["seq"].split("_")[1]]["corners"][d["seq"]]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]).T
        for i, ax in enumerate("xy"):
            v = np.sort(C[:, i]); real = (v[:2].mean(), v[2:].mean()); c = sorted(p["coordinate_m"] for p in d[ax] or [] if p["persistent"])
            if len(c) < 2: continue
            wall = [min(abs(q - r) for r in real) < .15 for q in (c[0], c[-1])]
            if not all(wall): near.append(dict(seq=d["seq"], keyframes=d["keyframes"], axis=ax, distance_m=float(c[-1] - c[0]), room_m=float(real[1] - real[0])))
out["near_miss"] = sorted(near, key=lambda r: -r["distance_m"])
low = lambda x: x is not None and not x["persistent"] and x["height_m"] < 1.5 and x["length_m"] >= 1.2 and x["points"] >= 250 and x["cells"] >= 25          # rejected only because too little of its height was seen
T = [(r, [r["sides"][w] for w in W if low(r["sides"][w])]) for r in N]; T = [(r, q) for r, q in T if q]; out["height_only"] = dict(maps=len(T), by_recording={q: sum(r["seq"] == q for r, _ in T) for q in sorted({r["seq"] for r, _ in T})}, walls=sum(len(q) for _, q in T), height_m=[min(x["height_m"] for _, q in T for x in q), max(x["height_m"] for _, q in T for x in q)], length_m=[min(x["length_m"] for _, q in T for x in q), max(x["length_m"] for _, q in T for x in q)])
out["by_recording"] = {q: dict(without_box=sum(r["seq"] == q for r in N), **{w: [sum(r["seq"] == q and r["sides"][w] is None for r in N), sum(r["seq"] == q and r["sides"][w] is not None and not r["sides"][w]["persistent"] for r in N)] for w in W}) for q in sorted({r["seq"] for r in rows})}; out["rows"] = rows; json.dump(out, open(f"{H}/out/e6_refused_maps.json", "w"), indent=1)
print({k: v for k, v in out.items() if k not in ("rows", "heights", "by_recording")}); h = np.array(out["heights"]); print("heights of the rejected real walls:", h.min().round(2), np.median(h).round(2), h.max().round(2), "| below 1.50 m:", int((h < 1.5).sum()), "of", len(h)); [print(q, v) for q, v in out["by_recording"].items()]
