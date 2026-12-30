#!/usr/bin/env python3
"""E1d: the revised scale anchor, version 2.

A first version (minimum baseline only) still accepted freiburg1_360 with s = 0.80, because pairs whose odometry stays at its start also report a wrong
baseline. Version 2 was fixed on 2026-12-29 with the data of the first twelve recordings only, and BEFORE any result on the eight further recordings:
  1. pass 1: the project's estimator on all pairs (neighbour distance 1 and 2) gives a first factor g1
  2. pass 2: every pair is measured twice, with the start translation multiplied by 0.90 g1 and by 1.035 g1 (ratio 1.15)
  3. a pair counts only if both runs pass the project's pair checks, if the two measured translations differ by at most one third of the difference
     of the two starts, and if the measured baseline (mean of both runs) is at least 0.20 m
  4. the factor is the robust median of the pair factors (mean of both runs); it is refused if fewer than 6 pairs or fewer than one third of all pairs remain
Motion-capture translations are divided by a known factor s, with the same pose noise as in E1.
Usage: e1d_revised_anchor.py <sequence | desk13> <s>"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tumlib import *
STARTS, RHO, MIN_BASE, MIN_PAIRS, MIN_SHARE = (0.90, 1.035), 1 / 3, 0.20, 6, 1 / 3
H = os.path.dirname(os.path.abspath(__file__)); name, s = sys.argv[1], float(sys.argv[2])
if name == "desk13":
    v = json.load(open(f"{H}/project_results/rgbd_metric_scale.json"))["pair_results"]
    S = Seq("freiburg1_desk"); K = S.at(sorted({p["source_timestamp"] for p in v} | {p["target_timestamp"] for p in v}))
else:
    S = Seq(name); K = S.keyframes()[:25]
rng = np.random.default_rng(zlib.crc32(name.encode())); im = [rgbd(f) for f in K]; cam = camera()
P = [(i, i + g, g) for g in (1, 2) for i in range(len(K) - g)]
N = [(Rotation.from_rotvec(np.radians(0.5) * rng.normal(size=3)).as_matrix(), 0.02 * rng.normal(size=3)) for _ in P]


def one_pass(start):
    out = {}
    for n, ((i, j, g), (dR, dt)) in enumerate(zip(P, N)):
        G = np.linalg.inv(K[j]["T"]) @ K[i]["T"]; E = G.copy(); b = float(np.linalg.norm(G[:3, 3]))
        E[:3, :3] = dR @ G[:3, :3]; E[:3, 3] = (G[:3, 3] + b * dt) / s * start
        r = pair_scale(im[i], im[j], cam, E)
        if r is not None and r["ok"]:
            out[n] = (r["q"] * start, r["M"][:3, 3], E[:3, 3].copy())
    return out


a = one_pass(1.0); g1 = robust_scale([v[0] for v in a.values()])[0]; g1 = g1 if np.isfinite(g1) else 1.0
A, B = one_pass(STARTS[0] * g1), one_pass(STARTS[1] * g1); rows = []
for n in sorted(set(A) & set(B)):
    (q1, m1, a1), (q2, m2, a2) = A[n], B[n]; G = np.linalg.inv(K[P[n][1]]["T"]) @ K[P[n][0]]["T"]
    rows.append(dict(i=P[n][0], j=P[n][1], gap=P[n][2], q=0.5 * (q1 + q2), rho=float(np.linalg.norm(m1 - m2) / np.linalg.norm(a1 - a2)), bm=0.5 * float(np.linalg.norm(m1) + np.linalg.norm(m2)),
                     bgt=float(np.linalg.norm(G[:3, 3])), terr=float(np.linalg.norm(0.5 * (m1 + m2) - G[:3, 3]))))
c = [r for r in rows if r["rho"] <= RHO and r["bm"] >= MIN_BASE]; g2 = robust_scale([r["q"] for r in c])[0]; ok = len(c) >= max(MIN_PAIRS, MIN_SHARE * len(P)) and bool(np.isfinite(g2))
G = [np.linalg.inv(K[j]["T"]) @ K[i]["T"] for i, j, _ in P]
d = dict(sequence=name, s=s, keyframes=len(K), pairs=len(P), one_pass=g1 / s, revised=g2 / s, used=len(c), both=len(rows), accepted=bool(ok), short=sum(r["bm"] < MIN_BASE for r in rows), moving=sum(r["rho"] > RHO for r in rows),
         median_baseline=float(np.median([np.linalg.norm(x[:3, 3]) for x in G])), median_rotation=float(np.median([np.degrees(Rotation.from_matrix(x[:3, :3]).magnitude()) for x in G])), rows=rows)
os.makedirs(f"{H}/out/e1d", exist_ok=True); json.dump(d, open(f"{H}/out/e1d/{name}_{s:.3f}.json", "w"), indent=1)
print(f"{name:44s} s={s:.3f} base {d['median_baseline']:.2f} m rot {d['median_rotation']:4.1f}  one {100*(d['one_pass']-1):+6.2f}%  revised {100*(d['revised']-1):+6.2f}%  pairs {len(c)}/{len(P)} {'accept' if ok else 'REFUSE'}", flush=True)
