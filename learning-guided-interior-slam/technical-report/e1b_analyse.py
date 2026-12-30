#!/usr/bin/env python3
"""E1c: one-start estimator of the project and a two-start test, both formed from the motions stored by e1b_start_dependence.py.
Contraction of a pair: rho = |m1 - m2| / |a1 - a2|, the change of the measured motion per change of the start motion (0: independent of the start, 1: stuck at the start)."""
import glob, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation
H = os.path.dirname(os.path.abspath(__file__)); D = {}
for f in glob.glob(f"{H}/out/e1b/*.json"):
    d = json.load(open(f)); D[(d["sequence"], round(d["u"], 4))] = d["rows"]
FACT = {0.8: (1.25, 1.4375), 0.9: (1.1111, 1.2778), 1.0: (1.0, 1.15), 1.113: (0.8985, 1.0332), 1.25: (0.8, 0.92)}; RHO, MIN_PAIRS, MIN_SHARE = 1 / 3, 6, 1 / 3


def check(r, u):
    """The project's pair checks; returns scale factor and measured translation, or None."""
    if not r["success"]: return None
    A, M = np.array(r["A"]), np.array(r["M"]); a, m = A[:3, 3] * u, M[:3, 3]; b, bm = np.linalg.norm(a), np.linalg.norm(m)
    if not (0.04 <= b <= 1.5 and 0.04 <= bm <= 2.0): return None
    rot = np.degrees(Rotation.from_matrix(M[:3, :3] @ A[:3, :3].T).magnitude()); q = a @ m / (a @ a)
    return None if rot > 15 or a @ m / (b * bm) < 0.75 or not 0.5 <= q <= 2.0 else (float(q), m, a)


def robust(q):
    q = np.asarray(q, float)
    if len(q) < 3: return np.nan
    m = np.median(q); k = np.abs(q - m) <= max(0.08, 3 * 1.4826 * np.median(np.abs(q - m))); return float(np.median(q[k])) if k.sum() >= 3 else np.nan


out = []
for seq in sorted({k[0] for k in D}):
    for s, (u, u2) in FACT.items():
        if (seq, u) not in D or (seq, u2) not in D: continue
        R1, R2 = D[(seq, u)], D[(seq, u2)]; one, two, rho = [], [], []
        for r1, r2 in zip(R1, R2):
            c1, c2 = check(r1, u), check(r2, u2)
            if c1: one.append(c1[0])
            if c1 and c2:
                x = np.linalg.norm(c1[1] - c2[1]) / np.linalg.norm(c1[2] - c2[2]); rho.append(float(x))
                if x <= RHO: two.append(0.5 * (c1[0] + c2[0] * u2 / u))
        stuck = sum(1 for r in R1 if (c := check(r, u)) and abs(c[0] - 1) < 5e-3)
        e1, e2 = robust(one) * u, robust(two) * u; ok = len(two) >= max(MIN_PAIRS, MIN_SHARE * len(R1)) and np.isfinite(e2)
        out.append(dict(seq=seq, s=s, pairs=len(R1), one=len(one), two=len(two), stuck=stuck, ratio_one=e1, ratio_two=e2, accepted=bool(ok), rho_median=float(np.median(rho)) if rho else None))
        print(f"{seq:32s} s={s:5.3f} one-start {e1:.4f} ({len(one):2d}/{len(R1)}, {stuck} at start)  two-start {e2:.4f} ({len(two):2d}) {'accept' if ok else 'ABSTAIN'}  median rho {np.median(rho) if rho else float('nan'):.2f}")
json.dump(out, open(f"{H}/out/e1b_summary.json", "w"), indent=1)
T = [r for r in out if r["seq"] != "desk13"]; err = lambda k, q: np.abs(np.array([r[k] for r in q]) - 1) * 100
if T:
    A = [r for r in T if r["accepted"]]; B = [r for r in T if not r["accepted"]]; print("cases", len(T), "accepted", len(A))
    for n, q in (("all", T), ("accepted", A), ("refused", B)):
        for k in ("ratio_one", "ratio_two"):
            e = err(k, q); e = e[np.isfinite(e)]
            if len(e): print(f"  {n:9s} {k}: median error {np.median(e):.2f}%  90th percentile {np.percentile(e, 90):.2f}%  max {e.max():.2f}%  above 5%: {(e > 5).sum()}/{len(e)}")
