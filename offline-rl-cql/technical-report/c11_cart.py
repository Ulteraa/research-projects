#!/usr/bin/env python3
"""C11: a small example that can be drawn, with the same fault (no data needed).   -> out/c11_cart.json
A cart on a line: position s from -1 to 1, push a from -1 to 1, next position s + 0.4 a, reward 1 minus the distance from the goal (0) after the push. The recorded controller pushes with -1.5 s plus noise. 300,000 episodes with six steps.
right: pairs as recorded. library: all positions are joined, all pushes are joined, and both are cut at the rows where the pushes end, as in the library. Critic: mean of r + 0.9 Q(next pair) in 33 x 33 cells, repeated until nothing changes; cells with fewer than 300 pairs stay empty."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); n, T, m, step, gamma, least = 300000, 6, 33, 0.4, 0.9, 300; g = np.random.default_rng(0); s = g.uniform(-1, 1, n); S, A, R = [s], [], []
for _ in range(T): a = np.clip(-1.5 * s + 0.35 * g.standard_normal(n), -1, 1); s = np.clip(s + step * a, -1, 1); S.append(s); A.append(a); R.append(1 - np.abs(s))
S, A, R = (np.array(v).T for v in (S, A, R)); edge = np.linspace(-1, 1, m + 1); C = (edge[1:] + edge[:-1]) / 2; cell = lambda v: np.clip(np.digitize(v, edge) - 1, 0, m - 1); out = dict(cells=[round(float(c), 4) for c in C])
for k in ("right", "library"):
    X = S[:, :T] if k == "right" else S.reshape(-1)[:n * T].reshape(n, T); x, u, r, y, b = (v.reshape(-1) for v in (X[:, :-1], A[:, :-1], R[:, :-1], X[:, 1:], A[:, 1:])); i, j, p, q = cell(x), cell(u), cell(y), cell(b); N = np.bincount(i * m + j, minlength=m * m).reshape(m, m); Q = np.zeros((m, m))
    for _ in range(150): Q = np.bincount(i * m + j, weights=r + gamma * Q[p, q], minlength=m * m).reshape(m, m) / np.maximum(N, 1)
    V = np.where(N >= least, Q, np.nan); best = np.array([C[np.nanargmax(v)] for v in V]); clone = np.array([u[i == c].mean() for c in range(m)]); paths = []
    for s0 in (-0.9, -0.55, -0.2, 0.4, 0.8):
        s = s0; P = [s]
        for _ in range(8): s = float(np.clip(s + step * np.interp(s, C, best), -1, 1)); P.append(round(s, 4))
        paths.append(P)
    out[k] = dict(critic=[[None if np.isnan(v) else round(float(v), 4) for v in row] for row in V], best=[round(float(v), 4) for v in best], clone=[round(float(v), 4) for v in clone], paths=paths); print(k, "best push from -1 to 1:", out[k]["best"][::4], "clone:", out[k]["clone"][::4], "ends:", [P[-1] for P in paths])
json.dump(out, open(f"{H}/out/c11_cart.json", "w"))
