#!/usr/bin/env python3
"""E1f: is the error that remains after the revised rule larger than the noise of the motion pairs? Bootstrap over keyframes for the accepted cases with s = 1."""
import glob, json, os
import numpy as np
from scipy.stats import binomtest
H = os.path.dirname(os.path.abspath(__file__)); D = {}; rng = np.random.default_rng(0); out = dict(cases={}, mean_error={})
for f in glob.glob(f"{H}/out/e1d/*.json"):
    j = json.load(open(f)); D[(j["sequence"], round(j["s"], 3))] = j


def robust(q):                                                     # the median rule of the estimator
    q = np.asarray(q, float); m = np.median(q); return float(np.median(q[np.abs(q - m) <= max(0.08, 3 * 1.4826 * np.median(np.abs(q - m)))]))


for (n, s), j in sorted(D.items()):
    if j["accepted"]:
        out["mean_error"].setdefault(n, []).append(100 * (j["revised"] - 1))
    if abs(s - 1) > 1e-9 or not j["accepted"]:
        continue
    P = [r for r in j["rows"] if r["rho"] <= 1 / 3 and r["bm"] >= 0.2]; K = sorted({r["i"] for r in j["rows"]} | {r["j"] for r in j["rows"]}); B = []
    while len(B) < 4000:
        w = dict(zip(K, np.bincount(rng.integers(len(K), size=len(K)), minlength=len(K)))); q = [r["q"] for r in P for _ in range(w[r["i"]] * w[r["j"]])]
        if len(q) >= 3:
            B.append(robust(q))
    lo, hi = 100 * (np.percentile(B, [2.5, 97.5]) - 1); out["cases"][n] = dict(error=100 * (robust([r["q"] for r in P]) - 1), stored=100 * (j["revised"] - 1), low=float(lo), high=float(hi), pairs=len(P))
    print("%-46s %+.1f (stored %+.1f) [%+.1f, %+.1f] %d pairs" % (n, out["cases"][n]["error"], out["cases"][n]["stored"], lo, hi, len(P)))
out["mean_error"] = {n: float(np.mean(v)) for n, v in out["mean_error"].items()}; m = [v for n, v in out["mean_error"].items() if n != "desk13"]; c = out["cases"].values()
out["summary"] = dict(cases=len(c), contain_zero=sum(x["low"] < 0 < x["high"] for x in c), recordings=len(m), negative=sum(v < 0 for v in m), mean=float(np.mean(m)), sign_test=binomtest(sum(v < 0 for v in m), len(m)).pvalue)
print(out["summary"], {k: round(v, 1) for k, v in sorted(out["mean_error"].items(), key=lambda t: t[1])}); json.dump(out, open(f"{H}/out/e1f_bootstrap.json", "w"), indent=1)
