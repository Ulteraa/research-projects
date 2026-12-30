#!/usr/bin/env python3
"""X7: can the multi-view test see a wrong depth scale? (needs X1; laser scan and reference cameras only, no network)
The laser depth of 12 consecutive photos is multiplied by 1 + e. The points then lie e * Z away from the surface, but the copies of two cameras differ only by e * (C_i - C_j).
Counted with the rule of the project: how many tested points find support, and how many are dropped at the share 0.33. Writes out/x7_blind.json."""
import time
from exlib import *
from x6_dense import refdepth, grid_K, project, STRIDE, ABS, REL, laser, unproject
from scipy.ndimage import map_coordinates
EPS = [-0.10, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.10]; out = {}; T0 = time.time()
for name in sys.argv[1:] or SCENES:
    S = Scene(name); ix = json.load(open(f"{H}/out/x1_{name}.json"))["consecutive"]["images"]; w = 518; h = int(round(S.size[ix[0]][1] * w / S.size[ix[0]][0])); X = laser(S).astype(float); K = [grid_K(S.K[i], S.size[i], w, h) for i in ix]; D = [refdepth(X, S.R[i], S.t[i], K[k], w, h) for k, i in enumerate(ix)]; n = len(ix); rows = []
    C = S.C[ix]; B = np.linalg.norm(C[:, None] - C[None], axis=2); Z = float(np.nanmedian(np.concatenate([d.ravel() for d in D])))
    for e in EPS:
        sup = con = ntest = drop = 0; move = []; gap = []
        for i in range(n):
            P, y, x = unproject(D[i] * (1 + e), K[i], S.R[ix[i]], S.t[ix[i]]); ok0 = np.isfinite(P).all(1); P = P[ok0]; move.append(abs(e) * D[i][y[ok0], x[ok0]]); s, f = np.zeros(len(P), int), np.zeros(len(P), int)
            for j in range(n):
                if j == i: continue
                u, v, z = project(P, S.R[ix[j]], S.t[ix[j]], K[j]); m = (z > 0) & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1); dj = np.full(len(P), np.nan); dj[m] = D[j][np.round(v[m]).astype(int), np.round(u[m]).astype(int)] * (1 + e); r = z - dj; tol = ABS + REL * dj; ok = np.isfinite(dj); s += ok & (np.abs(r) <= tol); f += ok & (r < -tol)
            t = s + f > 0; ntest += t.sum(); sup += s.sum(); con += f.sum(); drop += (t & (s < 0.33 * (s + f))).sum()
        rows.append(dict(eps=e, moved_cm=100 * float(np.median(np.concatenate(move))), support=float(sup / (sup + con)), dropped=float(drop / ntest)))
    out[name] = dict(distance=Z, baseline_next=float(np.median(np.diag(B, 1))), baseline_all=float(np.median(B[np.triu_indices(n, 1)])), rows=rows); print(f"{name:14s} Z {Z:.1f} m, step {out[name]['baseline_next']:.2f} m, all pairs {out[name]['baseline_all']:.2f} m | " + " ".join(f"{100*r['eps']:+.0f}%: {r['moved_cm']:.0f} cm sup {100*r['support']:.0f} drop {100*r['dropped']:.0f}" for r in rows), f"{time.time()-T0:.0f} s", flush=True)
json.dump(out, open(f"{H}/out/x7_blind.json", "w"), indent=1)
