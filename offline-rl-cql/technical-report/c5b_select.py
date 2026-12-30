#!/usr/bin/env python3
"""C5b: what the best of 20 tests says. Uses out/c5_retest.json (every stored policy tested twice, 20 and 40 episodes); right pairs, first random start.   -> out/c5b_select.json
luck      = best test in the training minus the second test of the same policy
expected  = the same difference in a simulation in which every checkpoint has the mean of its second test and its own spread between episodes (20,000 draws)
equal     = Eq. (best) of the report, 1.87 sigma / sqrt(20), with the spread of the median checkpoint
gain      = second test of the best policy minus the mean of the last five policies (second test)"""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{H}/out/c5_retest.json")); out = {}
for k, v in D.items():
    f, s, sd, b = np.array(v["first"]), np.array(v["second"]), np.array(v["episode_sd"]), v["best"]; g = np.random.default_rng(0); X = g.normal(s, sd / np.sqrt(20), (20000, len(s))); j = X.argmax(1); L = s[-5:]
    out[k] = dict(best_step=v["steps"][b], reported=float(f[b]), retest=float(s[b]), luck=float(f[b] - s[b]), luck_percent=float(100 * (f[b] - s[b]) / s[b]), expected=float((X.max(1) - s[j]).mean()), equal=float(1.87 * np.median(sd) / np.sqrt(20)), late=float(L.mean()), late_first=float(f[-5:].mean()), late_worst=float(L.min()), late_sd=float(L.std(ddof=1)), gain=float(s[b] - L.mean()), gain_percent=float(100 * (s[b] - L.mean()) / L.mean()), flatter_percent=float(100 * (f[b] - f[-5:].mean()) / f[-5:].mean()), below_worst=float(s[b] - L.min()), sd_best=float(sd[b]), sd_median=float(np.median(sd)), last=float(s[-1]))
json.dump(out, open(f"{H}/out/c5b_select.json", "w"), indent=1); R = [q for k, q in out.items() if "_right_0" in k]
for k, q in out.items(): print(k, {a: round(b, 1) for a, b in q.items()})
print("right pairs, smallest and largest:", {a: (round(min(q[a] for q in R), 1), round(max(q[a] for q in R), 1), "mean", round(float(np.mean([q[a] for q in R])), 1)) for a in R[0]})
