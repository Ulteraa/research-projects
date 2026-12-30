#!/usr/bin/env python3
"""G5: one set of rays, many surfaces. Which depth is read from a ray decides about accuracy and completeness. Writes out/g5_extraction.json
A wall at depth 0 (its opacity varies from place to place), a second wall 40 mm behind it, and some thin floaters in front. Every ray gives weights and depths; the rules read a depth from them:
mean depth, or the depth where the ray has lost the share tau of its light (tau = 0.5: median depth; small tau: first surface). The wall is measured like a DTU mesh: distances above 20 mm are left out."""
import json, numpy as np
from scipy.spatial import cKDTree
H = __file__.rsplit("/", 1)[0]; rng = np.random.default_rng(0); N = 200000; L = 1000.0; x = np.sort(rng.uniform(0, L, N)); K = 24


def field(lo, hi, corr=15.0):  # smooth random opacity along the wall between lo and hi
    k = np.arange(1, int(L / corr)); a, b = rng.standard_normal((2, len(k))); s = sum(a[i] * np.sin(2 * np.pi * k[i] * x / L) + b[i] * np.cos(2 * np.pi * k[i] * x / L) for i in range(len(k))); s = np.argsort(np.argsort(s)) / N; return lo + (hi - lo) * s


def layers(o_lo, o_hi, thick, fl, fo):  # K samples of the front wall with total opacity o, spread with sd thick; one back wall; at most one floater per ray, in clumps
    o = field(o_lo, o_hi); z = np.sort(rng.normal(0, thick, (N, K)), 1); a = 1 - (1 - o) ** (1 / K); clump = field(0, 1, 8.0) > 1 - fl; zf = -rng.uniform(3, 30, N); zf = np.repeat(zf[::400], 400)[:N]; af = np.where(clump, fo, 0.0)
    Z = np.concatenate([zf[:, None], z, np.full((N, 1), 40.0)], 1); A = np.concatenate([af[:, None], np.repeat(a[:, None], K, 1), np.full((N, 1), 1.0)], 1); s = np.argsort(Z, 1); Z, A = np.take_along_axis(Z, s, 1), np.take_along_axis(A, s, 1); T = np.cumprod(np.concatenate([np.ones((N, 1)), 1 - A], 1), 1); return Z, T[:, :-1] * A


def score(z, cell=0.5):  # accuracy: distance of the read points to the wall; completeness: distance of wall points to the nearest read point; both without values above 20 mm, as in the DTU protocol
    ok = np.abs(z) < 60; acc = np.abs(z[ok]); nocut = acc.mean(); acc = acc[acc <= 20].mean(); g = np.arange(0, L, cell); d, _ = cKDTree(np.c_[x[ok], z[ok]]).query(np.c_[g, 0 * g]); far = (d > 20).mean(); d = d[d <= 20].mean(); return float(acc), float(d), float(0.5 * (acc + d)), float(far), float(nocut)          # the last value: accuracy without the limit of 20 mm


out = {}; TAU = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
for name, p in (("opaque wall, no floaters", (0.95, 0.999, 1.0, 0.0, 0.0)), ("partly transparent wall", (0.2, 0.999, 1.0, 0.0, 0.0)), ("floaters", (0.95, 0.999, 1.0, 0.1, 0.35)), ("both", (0.2, 0.999, 1.0, 0.1, 0.35))):
    Z, w = layers(*p); c = np.cumsum(w, 1); r = [score(Z[np.arange(N), (c >= t).argmax(1)]) for t in TAU]; m = score((w * Z).sum(1)); out[name] = dict(tau=TAU.tolist(), scores=r, mean_depth=m)
    print(f"{name:26s} mean depth acc {m[0]:.2f} comp {m[1]:.2f} CD {m[2]:.2f} | " + " ".join(f"{t:g}:{a:.2f}/{b:.2f}/{cd:.2f}" for t, (a, b, cd, f, u) in zip(TAU, r)), "| accuracy without the limit:", " ".join(f"{t:g}:{v[4]:.1f}" for t, v in zip(TAU, r)))
json.dump(out, open(f"{H}/out/g5_extraction.json", "w"), indent=1)
