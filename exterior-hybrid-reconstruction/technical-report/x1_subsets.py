#!/usr/bin/env python3
"""X1: image subsets with controlled overlap. Usage: x1_subsets.py <scene>      (writes out/x1_<scene>.json)

Overlap of two photos = share of laser points that both see, relative to the photo that sees fewer (visibility by a depth buffer, no image features).
The link of a subset is its weakest necessary overlap: the smallest edge of the maximum spanning tree. For every range of the link one subset of six photos
is drawn with a fixed seed. In addition: the 12 consecutive photos whose link is largest, for the dense test."""
from exlib import *
name = sys.argv[1]; S = Scene(name); X = S.scan(0.03, keep=600000); n = len(S.names); V = np.zeros((n, len(X)), bool)
for i in range(n):
    w = 252; s = w / S.size[i][0]; h = int(round(S.size[i][1] * s)); Q = S.K[i].copy(); Q[:2] *= s; u, v, z = project(X, S.R[i], S.t[i], Q); m = np.flatnonzero((z > 0.1) & (u >= 0) & (v >= 0) & (u < w) & (v < h)); k = v[m].astype(int) * w + u[m].astype(int)
    d = np.full(w * h, np.inf); np.minimum.at(d, k, z[m]); V[i, m[z[m] < d[k] * 1.03 + 0.02]] = True
c = V.sum(1); O = (V.astype(np.float32) @ V.T.astype(np.float32)) / np.minimum.outer(c, c).clip(1)


def link(ix):  # Prim's algorithm, largest edges first
    ix = list(ix); T = [ix[0]]; W = []
    while len(T) < len(ix): e = max(((O[a, b], b) for a in T for b in ix if b not in T)); W.append(e[0]); T.append(e[1])
    return float(min(W))


rng = np.random.default_rng(20261229 + SCENES.index(name)); BINS = [(0.40, 1.01), (0.25, 0.40), (0.15, 0.25), (0.08, 0.15), (0.03, 0.08)]; got = {}; tried = 0
while tried < 40000 and len(got) < len(BINS):
    tried += 1; lo = rng.uniform(0.02, 0.6); T = [int(rng.integers(n))]                                  # grow a subset whose new members overlap about "lo" with the best earlier member
    while len(T) < 6:
        q = np.array([O[T, j].max() if j not in T else -9 for j in range(n)]); p = np.argsort(np.abs(q - lo))[:4]; T.append(int(rng.choice(p)))
    if len(set(T)) < 6: continue
    L = link(T); b = next((k for k, (a, z) in enumerate(BINS) if a <= L < z), None)
    if b is not None and b not in got: got[b] = dict(images=sorted(T), link=L, bin=list(BINS[b]))
m = min(12, n); con = max(range(n - m + 1), key=lambda a: link(range(a, a + m))); P = [np.linalg.norm(a - b) for a in S.C for b in S.C]
out = dict(scene=name, outdoor=name in OUTDOOR, photos=n, laser_points=len(X), subsets=[got[k] for k in sorted(got)], consecutive=dict(images=list(range(con, con + m)), link=link(range(con, con + m))), all_link=link(range(n)), camera_spread_m=float(max(P)))
json.dump(out, open(f"{H}/out/x1_{name}.json", "w"), indent=1); print(name, n, "photos; links", {k: round(got[k]["link"], 3) for k in sorted(got)}, "consecutive", con, round(out["consecutive"]["link"], 3), "all", round(out["all_link"], 3), flush=True)
