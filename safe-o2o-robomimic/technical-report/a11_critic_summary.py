#!/usr/bin/env python3
"""A11: summary of the test with a longer trained critic (A9, plan A3 in out/plan_after.txt). Same bootstrap as A5 and A7, the first 100 starts of every seed. Usage: a11_critic_summary.py   -> out/a11_critic.json"""
import glob, json, os
import numpy as np
from a7_after_summary import boot, load, show, H
C, S = load("a9/critic_*.json"), load("a2/state_*.json"); K = [s for s in C if s in S]; assert K, "no seed has both files"
n = C[K[0]]["starts"]; get = lambda s, v: np.array((C[s]["play"].get(v) or S[s]["play"][v[:-2] + ("" if v.startswith("rec") else "0.1") if v.endswith("10") else v])["success"][:n], float)      # up10, down10 and rec10 are the tests of A2 with the recorded critic
out = dict(seeds=K, starts=n, levels={}, differences={}, info={}); print("seeds", K)
for v in ("bc40", "rnd0.1", "rec10", "rec40", "rec160", "up10", "up40", "up160", "down10", "down40", "down160"): out["levels"][v] = boot([get(s, v) for s in K]); show(v, out["levels"][v])
for a, b in [(f"rec{e}", "bc40") for e in (10, 40, 160)] + [(f"up{e}", "rnd0.1") for e in (10, 40, 160)] + [(f"down{e}", "rnd0.1") for e in (10, 40, 160)] + [(f"up{e}", f"down{e}") for e in (10, 40, 160)] + [("up160", "up10"), ("up40", "up10"), ("up160", "bc40"), ("rec160", "rec10")]: out["differences"][f"{a} - {b}"] = r = boot([get(s, a) - get(s, b) for s in K]); show(f"{a} - {b}", r, "+")
for e in ("10", "20", "40", "80", "160"):
    I = [C[s]["info"][e] for s in K]; out["info"][e] = {q: [i[q] for i in I] for q in ("steps", "error", "mean_value", "mean_true", "correlation", "mean_unit", "cosine_next", "gradient", "moved")} | dict(up=[i["direction"][2] for i in I], grip=[i["direction"][6] for i in I], early_up=[i["early"][2] for i in I], early_grip=[i["early"][6] for i in I], values=np.mean([i["values"] for i in I], 0).tolist()); print(e, {q: np.round(v, 3).tolist() for q, v in out["info"][e].items() if q != "values"})
P = load("a9b/split_*.json"); K = [s for s in K if s in P]                                      # A9b: the change of the adapted actor split into the rotation of the hand and the rest
if K:
    cut = lambda s, v: np.array(P[s]["play"][v]["success"][:n], float); out["split_seeds"] = K; print("split, seeds", K, "equal results in the check:", [P[s]["same_result"] for s in K])
    for v in ("rot160", "rest160"): out["levels"][v] = boot([cut(s, v) for s in K]); show(v, out["levels"][v]); out["differences"][f"{v} - bc40"] = r = boot([cut(s, v) - get(s, "bc40") for s in K]); show(f"{v} - bc40", r, "+")
    out["differences"]["rot160 - rest160"] = r = boot([cut(s, "rot160") - cut(s, "rest160") for s in K]); show("rot160 - rest160", r, "+")
    for e in ("10", "40", "160"): out["info"][e]["share_rotation"] = [100 * P[s]["info"][e]["share_rotation"] for s in K]; print(e, "share of the rotation (%)", np.round(out["info"][e]["share_rotation"], 0).tolist(), "p95 of the step", [round(P[s]["info"][e]["p95"], 3) for s in K])
json.dump(out, open(f"{H}/out/a11_critic.json", "w"), indent=1)
