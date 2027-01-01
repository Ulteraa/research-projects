#!/usr/bin/env python3
"""E6d: evaluates the test in the two rooms of ICL-NUIM with the definitions of the first test: four policies (e3_policies.py), order of the boxes by one sign (e3_risk_coverage.py) and the sign of the rejected planes (e3_rejected_planes.py).
This script was written before any result of the gate in these rooms was read. Plan: out/e6_plan.txt
One change came after the first lines of the log were read: the strict rule is the final rule with four strong walls. e3_score.py counts four strong walls only; in the first test this gives the same 12 maps.
Here the gate refuses some maps with four strong walls for another reason (too little floor). They count as refused, and the policy "four strong walls" reports them as well.
The size error was first measured along the directions of the map; since the end of the test it compares the lengths of the sides directly (largest value 7.3 instead of 7.4 cm)."""
import glob, json, os
import numpy as np
from gatelib import area, corners, iou
H = os.path.dirname(os.path.abspath(__file__)); REFS = {r: json.load(open(f"{H}/out/e6_reference_{r}.json")) for r in ("living", "office")}
src = open(f"{H}/e3_rejected_planes.py").read(); ns = {"__file__": f"{H}/e3_rejected_planes.py", "__name__": "e3g"}; exec(src[:src.index("\nrows = []")], ns); judge = ns["judge"]            # the same function, unchanged


def sides(box, ref, angle):
    """Distance of every wall of the box to the real wall, along the directions of the map; negative: the wall stands too far inside."""
    R = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]); A, B = np.array(box) @ R.T, np.array(ref) @ R.T; out = {}
    for i, a in enumerate("xy"): out[f"{a}_min"] = float(np.sort(B[:, i])[:2].mean() - np.sort(A[:, i])[:2].mean()); out[f"{a}_max"] = float(np.sort(A[:, i])[2:].mean() - np.sort(B[:, i])[2:].mean())
    return out


def size_error(box, ref):
    """Length of both sides of the box minus the length of the side of the real room that runs in the same direction."""
    e = lambda P: [(float(np.linalg.norm(v)), v / np.linalg.norm(v)) for v in (P[1] - P[0], P[2] - P[1])]; return [a - next(b for b, v in e(ref) if abs(u @ v) > .7) for a, u in e(box)]


M = []
for f in sorted(glob.glob(f"{H}/out/e6_maps/*.json")):
    for d in json.load(open(f)):
        room = d["seq"].split("_")[1]; ref = np.array(REFS[room]["corners"][d["seq"]]); m = dict(seq=d["seq"], room=room, kind=d["kind"], rule=d["rule"], keyframes=d["keyframes"], decision=d["decision"], reasons=d["reasons"], final=d["decision"].startswith("FULL"), strong=len(d["strong"] or []), weak=len(d["weak"] or []), has_box=d["box"] is not None, iou_forced=iou(np.array(d["forced"]), ref) if d["forced"] else None)
        m["four_strong"] = m["strong"] == 4; m["strict"] = m["final"] and m["four_strong"]
        if m["has_box"]:
            ns["REF"] = ref; q = judge(d["x"], d["y"], d["envelope"], d["manhattan"]["angle_rad"]); s = sides(d["box"], ref, d["manhattan"]["angle_rad"]); w = d["scores"].values()
            m.update(iou=q["iou"], area_ratio=q["area_ratio"], iou_repaired=q["iou_repaired"], strongest=q["strongest"], moved=q["moved"], planes=q["sides"], wall_error_m=s, weakest_wall=min(min(x["tangent_coverage"], x["vertical_coverage"]) for x in w), floor_share=d["envelope"]["floor_support_fraction"], size_error_m=size_error(np.array(d["box"]), ref)); assert abs(q["iou"] - iou(np.array(d["box"]), ref)) < 1e-6
        M.append(m)


def policy(v, n):
    v = np.array(v, float); return dict(maps=n, answered=len(v), wrong=int((v < .9).sum()), coverage=len(v) / n, risk=float((v < .9).mean()) if len(v) else None, median=float(np.median(v)) if len(v) else None, lowest=float(v.min()) if len(v) else None)


def order(B, key, n):
    s = np.array([m[key] for m in B], float); bad = np.array([m["iou"] < .9 for m in B], float); o = np.argsort(-s, kind="stable"); v, e = s[o], bad[o]
    for x in np.unique(v): e[v == x] = e[v == x].mean()                                                                            # ties count with their mean
    r = np.cumsum(e) / np.arange(1, len(e) + 1); return dict(coverage=(np.arange(1, len(e) + 1) / n).tolist(), risk=r.tolist(), mean_risk=float(r.mean()), right_before_first_wrong=int(np.argmax(e > 0)) if (e > 0).any() else len(e))


def report(R):
    B = [m for m in R if m["has_box"]]; bad = [m for m in B if m["iou"] < .9]; good = [m for m in B if m["iou"] >= .9]; sign = lambda m: m["strongest"] > 1; inside = [m for m in B if min(m["wall_error_m"].values()) < -.30]; outside = [m for m in B if max(m["wall_error_m"].values()) > .30]
    d = dict(maps=len(R), policies={"always answer": policy([m["iou_forced"] for m in R if m["iou_forced"] is not None], len(R)), "persistent planes": policy([m["iou"] for m in B], len(R)), "final rule": policy([m["iou"] for m in B if m["final"]], len(R)), "strict rule": policy([m["iou"] for m in B if m["strict"]], len(R)), "four strong walls": policy([m["iou"] for m in B if m["four_strong"]], len(R))},
             boxes=len(B), wrong=len(bad), too_small=sum(m["area_ratio"] < 1 for m in bad), too_large=sum(m["area_ratio"] >= 1 for m in bad), random_order=len(bad) / max(len(B), 1),
             order={n: order(B, k, len(R)) for n, k in (("weakest wall", "weakest_wall"), ("number of images", "keyframes"), ("share of the floor", "floor_share"))} if B else {},
             limits=[dict(limit=float(t), answers=len(k := [m for m in B if m["weakest_wall"] >= t]), wrong=sum(m["iou"] < .9 for m in k)) for t in np.round(np.arange(.15, .91, .05), 2)],
             sign=dict(wrong_with_sign=sum(map(sign, bad)), wrong=len(bad), right_with_sign=sum(map(sign, good)), right=len(good), wall_too_far_inside=len(inside), inside_with_sign=sum(map(sign, inside)), wall_too_far_outside=len(outside), outside_with_sign=sum(map(sign, outside)), right_after_moving=sum(m["iou_repaired"] >= .9 for m in B), repaired=sum(m["iou_repaired"] >= .9 for m in bad), broken=sum(m["iou_repaired"] < .9 for m in good),
                       final_wrong_with_sign=sum(sign(m) for m in bad if m["final"]), final_right_with_sign=sum(sign(m) for m in good if m["final"]), moved_walls=sum(len(m["moved"]) for m in B)), strong_but_not_final=sum(m["four_strong"] and not m["final"] for m in R), refusals={k: sum(k in " ".join(m["reasons"] or []) for m in R) for k in ("Floor evidence", "Unsupported perimeter", "X-wall pair", "Y-wall pair", "ceiling", "vertical surface")})
    return d


def each(q):
    """One recording: answers, reasons for refusing, share of the floor in its largest map, and the size error of its accepted boxes (box minus real room, in cm)."""
    R = [m for m in M if m["seq"] == q]; B = [m for m in R if m["has_box"]]; A = [m for m in B if m["final"]]; last = [m for m in R if m["kind"] == "growing"][-1]
    return dict(maps=len(R), boxes=len(B), right_boxes=sum(m["iou"] >= .9 for m in B), final=len(A), strict=sum(m["strict"] for m in A), lowest_iou=min((m["iou"] for m in A), default=None), fewest_images=min((m["keyframes"] for m in A), default=None), size_error_cm=[100 * e for m in A for e in m["size_error_m"]], largest_wall_error_cm=max((100 * abs(v) for m in A for v in m["wall_error_m"].values()), default=None),
                standard_selection=dict(images=last["keyframes"], decision=last["decision"], reasons=last["reasons"]), refused_with_box=sorted({x for m in B if not m["final"] for x in m["reasons"]}), refused_without_box=sorted({x for m in R if not m["has_box"] for x in (m["reasons"] or [])}), floor_share_of_boxes=[min(m["floor_share"] for m in B), max(m["floor_share"] for m in B)] if B else None)


out = dict(recordings={q: each(q) for q in sorted({m["seq"] for m in M})}, rooms={r: dict(size_m=REFS[r]["size_m"], height_m=REFS[r]["height_m"], **report([m for m in M if m["room"] == r])) for r in REFS}, both=report(M), rows=M); json.dump(out, open(f"{H}/out/e6_second_rooms.json", "w"), indent=1, default=lambda v: v.item())
for n, d in [*out["rooms"].items(), ("both", out["both"])]:
    print(f"== {n}: {d['maps']} maps, {d['boxes']} with a closed box, {d['wrong']} of them wrong ({d['too_small']} too small, {d['too_large']} too large)")
    for p, v in d["policies"].items(): print(f"   {p:18s} answered {v['answered']:3d} ({v['coverage']:.0%}), wrong {v['wrong']:3d}" + (f" ({v['risk']:.0%}), median IoU {v['median']:.3f}, lowest {v['lowest']:.3f}" if v["answered"] else ""))
    print("   mean risk:", {k: (round(v["mean_risk"], 3), v["right_before_first_wrong"]) for k, v in d["order"].items()}, "random", round(d["random_order"], 3)); print("   limits of the weakest wall (limit, answers, wrong):", [(x["limit"], x["answers"], x["wrong"]) for x in d["limits"]]); print("   sign:", d["sign"], "| four strong walls but refused:", d["strong_but_not_final"], "| reasons:", d["refusals"])
for q, v in out["recordings"].items(): print(f"{q}: {v['maps']} maps, {v['boxes']} boxes ({v['right_boxes']} right), answers {v['final']} (strict {v['strict']}), from {v['fewest_images']} images, lowest IoU {v['lowest_iou'] or 0:.3f}, size error {min(v['size_error_cm'], default=0):+.1f} to {max(v['size_error_cm'], default=0):+.1f} cm, wall error up to {v['largest_wall_error_cm'] or 0:.1f} cm | floor share {v['floor_share_of_boxes'] and [round(x, 2) for x in v['floor_share_of_boxes']]} | refused with a box: {v['refused_with_box']} | without: {v['refused_without_box']}")
