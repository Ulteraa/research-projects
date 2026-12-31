#!/usr/bin/env python3
"""E1g: how much does the random pose error of the controlled test change the answer of the revised rule?

E1d divides motion-capture translations by a known factor s and adds a small random pose error (0.5 degrees, 2% of the
baseline per axis), with one random draw per recording. Here the same recording, the same factor and the same rule are
run with other random draws, and once without any pose error. The draw "report" is the one of E1d and must give its result.
Usage: e1g_disturbance.py <sequence> <s> <draw> ...        draw: report | none | a whole number (seed)"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")            # one thread for each pair, several pairs at a time
import json, sys, zlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
STARTS, RHO, MIN_BASE, MIN_PAIRS, MIN_SHARE = (0.90, 1.035), 1 / 3, 0.20, 6, 1 / 3      # the rule of E1d, unchanged
H = os.path.dirname(os.path.abspath(__file__)); name, s = sys.argv[1], float(sys.argv[2])
K = Seq(name).keyframes()[:25]; im = [rgbd(f) for f in K]; cam = camera(); os.makedirs(f"{H}/out/e1g", exist_ok=True)
P = [(i, i + g) for g in (1, 2) for i in range(len(K) - g)]; G = [np.linalg.inv(K[j]["T"]) @ K[i]["T"] for i, j in P]


def one_pass(start, N):
    def one(n):
        E = G[n].copy(); b = float(np.linalg.norm(G[n][:3, 3])); dR, dt = N[n]
        E[:3, :3] = dR @ G[n][:3, :3]; E[:3, 3] = (G[n][:3, 3] + b * dt) / s * start
        r = pair_scale(im[P[n][0]], im[P[n][1]], cam, E)
        return (r["q"] * start, r["M"][:3, 3], E[:3, 3].copy()) if r is not None and r["ok"] else None
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as workers:
        return {n: v for n, v in enumerate(workers.map(one, range(len(P)))) if v is not None}


for draw in sys.argv[3:]:
    rng = np.random.default_rng(zlib.crc32(name.encode()) if draw in ("report", "none") else int(draw)); size = 0.0 if draw == "none" else 1.0
    N = [(Rotation.from_rotvec(size * np.radians(0.5) * rng.normal(size=3)).as_matrix(), size * 0.02 * rng.normal(size=3)) for _ in P]
    a = one_pass(1.0, N); g1 = robust_scale([v[0] for v in a.values()])[0]; g1 = g1 if np.isfinite(g1) else 1.0
    A, B = one_pass(STARTS[0] * g1, N), one_pass(STARTS[1] * g1, N); q = []
    for n in sorted(set(A) & set(B)):
        (q1, m1, a1), (q2, m2, a2) = A[n], B[n]
        if np.linalg.norm(m1 - m2) / np.linalg.norm(a1 - a2) <= RHO and 0.5 * (np.linalg.norm(m1) + np.linalg.norm(m2)) >= MIN_BASE:
            q.append(0.5 * (q1 + q2))
    g2 = robust_scale(q)[0]; ok = len(q) >= max(MIN_PAIRS, MIN_SHARE * len(P)) and bool(np.isfinite(g2))
    d = dict(sequence=name, s=s, draw=draw, keyframes=len(K), pairs=len(P), one_pass=g1 / s, revised=g2 / s, used=len(q), accepted=bool(ok))
    json.dump(d, open(f"{H}/out/e1g/{name}_{s:.3f}_{draw}.json", "w"), indent=1)
    print(f"{name} s={s:.3f} draw {draw:6s} one pass {100 * (g1 / s - 1):+.2f}%  revised {100 * (g2 / s - 1):+.2f}%  pairs {len(q)}/{len(P)} {'accept' if ok else 'REFUSE'}", flush=True)
