#!/usr/bin/env python3
"""G7: does the signature of a displacement survive in trained splats? Uses the models stored by G4b (surface exactly 4.00 mm too near in the first phase, partly repaired at the end) and G4.
Three ways to read it: (a) splat by splat; (b) from maps: the constant and the linear part of the colours are blended like an image for every camera, as in a rendering of features,
and the regression is done on the maps; (c) control: the same splats with ideal colours of degree one. Usage: g7_trained_signature.py"""
import glob
from flatland import *
from g1_law import S, DS
torch.set_default_dtype(torch.float64); HALF = 120.0; C0, C1, C2, C3 = 0.28209, 0.48860, 0.54627, 0.59004


def linear_colours(P, q, a, C):  # colour of every splat towards every camera, and its best linear function of the slope of the ray in the frame of the surface
    pos = np.array(P["pos"]); dc = np.array(P["dc"])[:, 0]; rest = np.array(P["rest"]); x, y = pos.T; dx, dy = C[:, :1] - x, C[:, 1:] - y; r = np.hypot(dx, dy); sn, cn = dx / r, dy / r
    b = np.stack([C1 * sn, C1 * cn, C2 * 2 * sn * cn, C2 * (cn * cn - sn * sn), C3 * (3 * sn - 4 * sn ** 3), C3 * (4 * cn ** 3 - 3 * cn)])[:2 * q]; col = 0.5 + C0 * dc + sum(rest[:, i] * b[i] for i in range(2 * q))
    n = np.arctan(DS(x)); tx, ty = np.cos(n), np.sin(n); p = -(dx * tx + dy * ty) / (-dx * ty + dy * tx)          # sideways motion of the ray along the surface per unit of depth below it
    pm, cm = p.mean(0), col.mean(0); c1 = ((p - pm) * (col - cm)).sum(0) / ((p - pm) ** 2).sum(0); return pos, cm - c1 * pm, c1


def weights(P, a, C):  # blending weights of all splats in all pixels of one camera, and the positions they stand for
    pos, sc, an, op = (np.array(P[k]) for k in ("pos", "scale", "ang", "op")); ca, sa = np.cos(a), np.sin(a); dx, dy = pos[:, 0] - C[0], pos[:, 1] - C[1]; X = ca * dx - sa * dy; Z = -(sa * dx + ca * dy); u = F * X / Z + W / 2; c, s = np.cos(an[:, 0]), np.sin(an[:, 0]); L2, T2 = np.exp(2 * sc[:, 0]), np.exp(2 * sc[:, 1])
    A, B, D = c * c * L2 + s * s * T2, c * s * (L2 - T2), s * s * L2 + c * c * T2; jx, jz = F / Z, F * X / Z ** 2; gx, gy = jx * ca + jz * sa, -jx * sa + jz * ca; var = gx ** 2 * A + 2 * gx * gy * B + gy ** 2 * D + 0.25; o = np.argsort(Z); k = np.arange(W) + 0.5
    al = 1 / (1 + np.exp(-op[o, 0]))[:, None] * np.exp(-0.5 * (k - u[o][:, None]) ** 2 / var[o][:, None]); T = np.cumprod(np.vstack([np.ones(W), 1 - al]), 0); w = np.zeros_like(al); w[o] = T[:-1] * al; return w


def estimate(P, q, a, C, ideal=None):
    pos, c0, c1 = linear_colours(P, q, a, C); x = pos[:, 0]
    if ideal is not None: h = pos[:, 1] - S(x); c0 = texture(torch.as_tensor(x), 0.12, ideal).numpy(); e = 0.05; c1 = h * (texture(torch.as_tensor(x + e), 0.12, ideal).numpy() - texture(torch.as_tensor(x - e), 0.12, ideal).numpy()) / (2 * e) / np.sqrt(1 + DS(x) ** 2)
    i = np.argsort(x); g = np.empty(len(x)); g[i] = np.gradient(c0[i], np.maximum(np.cumsum(np.r_[0, np.maximum(np.diff(x[i]), 1e-3)]), 0)); m = np.abs(x) < HALF; splat = float((c1 * g)[m].sum() / (g[m] ** 2).sum()); num = den = 0.0; win = {}
    for k in range(len(a)):
        w = weights(P, float(a[k]), C[k]); s = w.sum(0); v = s > 0.5; xm = np.where(v, (w * x[:, None]).sum(0) / np.maximum(s, 1e-9), np.nan); m0, m1 = (w * c0[:, None]).sum(0) / np.maximum(s, 1e-9), (w * c1[:, None]).sum(0) / np.maximum(s, 1e-9)
        t = np.sqrt(1 + DS(np.nan_to_num(xm)) ** 2); dxm = (xm[2:] - xm[:-2]) * t[1:-1]; gm = (m0[2:] - m0[:-2]) / dxm; ok = np.isfinite(gm) & (np.abs(dxm) > 0.3) & (np.abs(xm[1:-1]) < HALF); num += (m1[1:-1] * gm)[ok].sum(); den += (gm[ok] ** 2).sum()
        for b in range(12): z = ok & (xm[1:-1] >= -HALF + 20 * b) & (xm[1:-1] < -HALF + 20 * b + 20); u = win.setdefault(b, [0.0, 0.0]); u[0] += (m1[1:-1] * gm)[z].sum(); u[1] += (gm[z] ** 2).sum()
    return splat, float(num / den), [u[0] / u[1] for u in win.values()]


if __name__ == "__main__":
    a, _ = cameras(15, 20); a = a.numpy(); C = np.stack([DIST * np.sin(a), DIST * np.cos(a)], 1); out = []
    for f in sorted(glob.glob(f"{H}/out/g4b_*_*.json")) + sorted(glob.glob(f"{H}/out/g4_3_0_smooth.json")):
        d = json.load(open(f)); q = d["degree"]
        if q == 0: continue
        for phase in ("frozen", "params"):
            if phase not in d: continue
            P = d[phase]; pos = np.array(P["pos"]); h = pos[:, 1] - S(pos[:, 0]); m = np.abs(pos[:, 0]) < HALF; w = 1 / (1 + np.exp(-np.array(P["op"])[:, 0])); true = float((w * h)[m].sum() / w[m].sum()); s, r, win = estimate(P, q, a, C); o = dict(file=f.rsplit("/", 1)[1], degree=q, seed=d["seed"], phase=phase, true=true, splat=s, maps=r, windows=win)
            if phase == "frozen" and q == 1: o["ideal"] = estimate(P, q, a, C, ideal=d["seed"])[:2]
            out.append(o); print(f"{o['file']:26s} {phase:7s} true {true:5.2f} mm | splat by splat {s:6.2f} | maps {r:6.2f} | windows of 20 mm: median {np.median(win):5.2f}, range {min(win):5.2f} to {max(win):5.2f}", "| ideal colours %.2f, %.2f" % o["ideal"] if "ideal" in o else "", flush=True)
    json.dump(out, open(f"{H}/out/g7_trained_signature.json", "w"), indent=1)
