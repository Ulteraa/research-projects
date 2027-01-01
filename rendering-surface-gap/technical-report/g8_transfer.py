#!/usr/bin/env python3
"""G8: from the paint back to the surface, in the plane. Uses the finished models that G4b has stored; no model is trained here. Usage: g8_transfer.py   ->  out/g8_transfer.json
A finished model renders its own images for the training cameras (own), or the photographs are taken (photos). Then its colours are made independent of the view, and a smooth displacement along the normals of the
splats (hat functions, one every 15 mm) is fitted together with new fixed colours by Gauss-Newton steps, so that these images come out again. Nothing in the fit knows the true surface. Read: the displacement at every hat, and the error that is left."""
import glob
from flatland import *
from g1_law import S, DS
torch.set_default_dtype(torch.float64); C0, C1, C2, C3 = 0.28209, 0.48860, 0.54627, 0.59004; CELL = 15.0; HALF = 120.0; USE = slice(40, W - 40); ROUNDS = 6


def colours(P, q, C):
    x, y = P["pos"].T; dx, dy = C[:, :1] - x, C[:, 1:] - y; r = np.hypot(dx, dy); sn, cn = dx / r, dy / r; b = np.stack([C1 * sn, C1 * cn, C2 * 2 * sn * cn, C2 * (cn * cn - sn * sn), C3 * (3 * sn - 4 * sn ** 3), C3 * (4 * cn ** 3 - 3 * cn)])[:2 * q]; return 0.5 + C0 * P["dc"][:, 0] + np.zeros((len(C), 1)) + sum(P["rest"][:, i] * b[i] for i in range(2 * q))


def weights(P, a, C, pos):
    sc, an, op = (P[k] for k in ("scale", "ang", "op")); ca, sa = np.cos(a), np.sin(a); dx, dy = pos[:, 0] - C[0], pos[:, 1] - C[1]; X = ca * dx - sa * dy; Z = -(sa * dx + ca * dy); u = F * X / Z + W / 2; c, s = np.cos(an[:, 0]), np.sin(an[:, 0]); L2, T2 = np.exp(2 * sc[:, 0]), np.exp(2 * sc[:, 1])
    A, B, D = c * c * L2 + s * s * T2, c * s * (L2 - T2), s * s * L2 + c * c * T2; jx, jz = F / Z, F * X / Z ** 2; gx, gy = jx * ca + jz * sa, -jx * sa + jz * ca; var = gx ** 2 * A + 2 * gx * gy * B + gy ** 2 * D + 0.25; o = np.argsort(Z); k = np.arange(W) + 0.5
    al = 1 / (1 + np.exp(-op[o, 0]))[:, None] * np.exp(-0.5 * (k - u[o][:, None]) ** 2 / var[o][:, None]); T = np.cumprod(np.vstack([np.ones(W), 1 - al]), 0); w = np.zeros_like(al); w[o] = T[:-1] * al; return w.T


def own_normals(P, k=7):  # line through the neighbours of every splat, weighted by the opacity
    x = P["pos"]; o = 1 / (1 + np.exp(-P["op"][:, 0])); j = np.argsort(((x[:, None] - x[None]) ** 2).sum(-1), 1)[:, :k]; w = o[j] + 1e-3; c = (w[..., None] * x[j]).sum(1) / w.sum(1)[:, None]; y = x[j] - c[:, None]; v = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", w, y, y))[1][:, :, 0]; return v * np.where(v[:, 1:] > 0, 1, -1)


def read(P, q, a, C, target=None, rounds=ROUNDS):
    col = colours(P, q, C); c = col.mean(0); N = own_normals(P); x = P["pos"][:, 0]; g = np.arange(-165, 166, CELL); B = np.maximum(0, 1 - np.abs(x[:, None] - g) / CELL); I = [weights(P, float(a[i]), C[i], P["pos"]) @ col[i] for i in range(len(a))] if target is None else target; d = np.zeros(len(g)); K = len(g); e = 0.05; path = []; mu = 1e-3; best = None
    def images(d, c): pos = P["pos"] + (B @ d)[:, None] * N; A = [weights(P, float(a[i]), C[i], pos) for i in range(len(a))]; return pos, A, np.concatenate([(I[i] - A[i] @ c)[USE] for i in range(len(a))])
    pos, A, Y = images(d, c); path.append(float(np.sqrt((Y ** 2).mean())))
    for _ in range(rounds):
        R = np.vstack([np.hstack([np.stack([(weights(P, float(a[i]), C[i], pos + e * B[:, k:k + 1] * N) @ c - weights(P, float(a[i]), C[i], pos - e * B[:, k:k + 1] * N) @ c) / (2 * e) for k in range(K)], 1), A[i]])[USE] for i in range(len(a))]); M = R.T @ R; s = np.trace(M[:K, :K]) / K; L = np.diff(np.eye(K), axis=0); M[:K, :K] += 0.1 * s * (L.T @ L) + 1e-6 * s * np.eye(K); r = R.T @ Y; r[:K] -= 0.1 * s * (L.T @ L) @ d; h = np.trace(M[K:, K:]) / (len(M) - K)
        for _ in range(6):                                                    # damping: a step that makes the images worse is not taken
            M2 = M.copy(); M2[range(K), range(K)] += mu * s; M2[range(K, len(M)), range(K, len(M))] += mu * h; t = np.linalg.solve(M2, r); d2, c2 = d + t[:K], c + t[K:]; p2, A2, Y2 = images(d2, c2)
            if (Y2 ** 2).mean() < (Y ** 2).mean(): d, c, pos, A, Y = d2, c2, p2, A2, Y2; mu = max(mu / 5, 1e-6); break
            mu *= 8
        path.append(float(np.sqrt((Y ** 2).mean())))
    return g, d, B, N, path


def error(P, B, N, g):  # signed distance of the splats from the true curve along its normal, averaged in every hat with the opacity as weight
    h = (P["pos"][:, 1] - S(P["pos"][:, 0])) * np.cos(np.arctan(DS(P["pos"][:, 0]))); o = B / (1 + np.exp(-P["op"])) ; return (o * h[:, None]).sum(0) / np.maximum(o.sum(0), 1e-9)


if __name__ == "__main__":
    from g4b_late import exact
    a, _ = cameras(15, 20); a = a.numpy(); C = np.stack([DIST * np.sin(a), DIST * np.cos(a)], 1); out = []
    for f in sorted(glob.glob(f"{H}/out/g4b_*.json")):
        d = json.load(open(f)); q = d["degree"]
        for phase, name in (("frozen", "on the wrong surface"), ("params", "after the repair")):
            if phase == "params" and "30000_1" in f or phase == "frozen" and "4000_40000" in f: continue
            P = {k: np.array(v) for k, v in d[phase].items()}; I = exact(torch.tensor(a), 0.12, d["seed"], 0.01, np.random.default_rng(d["seed"]))[0].numpy().astype(float); o = dict(file=f.rsplit("/", 1)[1], degree=q, seed=d["seed"], phase=phase)
            for kind, T in (("own", None), ("photos", I)):
                if kind == "own" and q == 0: continue
                g, D, B, N, path = read(P, q, a, C, T); m = np.abs(g) < HALF - 5; h = error(P, B, N, g); r = lambda v: float(np.sqrt((v[m] ** 2).mean())); o[kind] = dict(before=r(h), after=r(h + D), mean_true=float(-h[m].mean()), mean_read=float(D[m].mean()), path=path, read=D.tolist()); o["offset"] = h.tolist(); o["grid"] = g.tolist()
            out.append(o); print(f"{o['file']:24s} {name:21s}", " | ".join(f"{k}: read {o[k]['mean_read']:+.2f} of {o[k]['mean_true']:+.2f} mm, error {o[k]['before']:.2f} -> {o[k]['after']:.2f} mm, images {o[k]['path'][0]:.4f} -> {o[k]['path'][-1]:.4f}" for k in ("own", "photos") if k in o), flush=True); json.dump(out, open(f"{H}/out/g8_transfer.json", "w"))
