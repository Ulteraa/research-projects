#!/usr/bin/env python3
"""G1b: the same question for the real cameras of DTU Scan 24. Usage: g1b_real_cameras.py <folder results/raw of the project> <a ground-truth image of the scan> ; writes out/g1b_real_cameras.json
A point of a painted surface is moved by D along its normal n. Camera i then needs the colour  t(x + D p_i),  p_i = (tangential part)/(normal part) of its viewing direction.
The colour of the point may be a spherical harmonic of degree q in the viewing direction. For a random texture with contrast s and a Gaussian correlation of length L, the expected
squared residual is  trace((I - P_q) K) / m  with  K_ij = s^2 exp(-D^2 |p_i - p_j|^2 / (2 L^2)):  no rendering and no fit is needed.
Second part: the same with the autocovariance of a real image of the scan in place of the Gaussian model."""
import json, sys, numpy as np
try: from scipy.special import sph_harm
except ImportError:          # SciPy 1.17 and later: another name and another order of the arguments
    from scipy.special import sph_harm_y
    sph_harm = lambda m, l, azimuth, polar: sph_harm_y(l, m, polar, azimuth)
R = sys.argv[1]; H = __file__.rsplit("/", 1)[0]; c = json.load(open(f"{R}/vp0/cameras.json")); test = {"000000", "000008", "000016", "000024", "000032", "000040", "000048"}; C = np.array([x["position"] for x in c]); d = np.array([x["rotation"] for x in c])[:, :, 2]; train = np.array([x["img_name"] not in test for x in c])
A = sum(np.eye(3) - np.outer(v, v) for v in d); X = np.linalg.solve(A, sum((np.eye(3) - np.outer(v, v)) @ p for v, p in zip(d, C))); V = C - X; V /= np.linalg.norm(V, axis=1)[:, None]; n0 = V.mean(0) / np.linalg.norm(V.mean(0))          # directions from the centre to the cameras


def basis(v, n):  # local frame with n as third axis, slopes p, and real spherical harmonics up to degree 3
    e = np.cross(n, [0, 1, 0.1]); e /= np.linalg.norm(e); f = np.cross(n, e); a, b, z = v @ e, v @ f, v @ n; th, ph = np.arccos(np.clip(z, -1, 1)), np.arctan2(b, a); Y = []
    for l in range(4):
        for m in range(-l, l + 1): y = sph_harm(abs(m), l, ph, th); Y.append(np.sqrt(2) * (y.real if m > 0 else y.imag) if m else y.real)
    return np.stack([a / z, b / z], 1), np.stack(Y, 1)


out = {}; DL = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
for name, tilt, limit in (("all 42 training cameras, point faces their mean", 0, 90), ("cameras within 40 degrees of the normal", 0, 40), ("point tilted by 30 degrees, cameras within 60 degrees of its normal", 30, 60)):
    e = np.cross(n0, [0, 1, 0]); e /= np.linalg.norm(e); n = np.cos(np.radians(tilt)) * n0 + np.sin(np.radians(tilt)) * e; v = V[train]; v = v[np.degrees(np.arccos(v @ n)) < limit]; p, Y = basis(v, n); m = len(v); g2 = ((p[:, None] - p[None]) ** 2).sum(2); rows = []
    for q in range(4):
        k = (q + 1) ** 2; Q = np.linalg.qr(Y[:, :k])[0]; N = np.eye(m) - Q @ Q.T; first = np.sqrt(np.trace(p.T @ N @ p) / m); rows.append(dict(q=q, coefficients=k, first_order=float(first), residual=[float(np.sqrt(max(0, np.trace(N @ np.exp(-0.5 * D * D * g2)) / m))) for D in DL]))
    base = rows[0]["first_order"]; out[name] = dict(cameras=m, rows=rows, D_over_L=DL.tolist()); print(f"{name}: {m} cameras"); [print(f"   degree {r['q']} ({r['coefficients']:2d} numbers): first order {r['first_order']:.4f} ({100*r['first_order']/base:.1f}% of degree 0) | residual/contrast at D/L = " + " ".join(f"{D:g}:{x:.4f}" for D, x in zip(DL, r["residual"]))) for r in rows]
# the same with the real texture: K_ij = autocovariance of a ground-truth image at the distance D |p_i - p_j|, measured inside the object
import cv2, warnings; warnings.filterwarnings("ignore")
I = cv2.cvtColor(cv2.imread(sys.argv[2]), cv2.COLOR_BGR2RGB).astype(np.float64) / 255; px = 4.7522 * I.shape[1] / 1600; full = I.min(2) < 0.97; full = cv2.erode(cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))), np.ones((9, 9))) > 0          # the background is white
LAG = 80; h = np.arange(0, LAG + 1); num, den = np.zeros(LAG + 1), np.zeros(LAG + 1); M = full.astype(float); Ic = I - np.array([cv2.GaussianBlur(I[..., k] * M, (0, 0), 60) / np.maximum(cv2.GaussianBlur(M, (0, 0), 60), 1e-6) for k in range(3)]).transpose(1, 2, 0)          # slow shading removed (60 pixels)
for ax in (0, 1):
    for k in h: u = [slice(None)] * 2; v = [slice(None)] * 2; u[ax], v[ax] = slice(0, I.shape[ax] - k), slice(k, None); m = full[tuple(u)] & full[tuple(v)]; num[k] += (0.5 * (Ic[tuple(u)] - Ic[tuple(v)]) ** 2)[m].mean(); den[k] += 1
gamma = num / den; from scipy.interpolate import CubicSpline          # half the mean squared difference of two points at distance k pixels (all three channels)
g = CubicSpline(np.r_[-h[::-1], h[1:]], np.r_[gamma[::-1], gamma[1:]]); Dm = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10]); Df = np.exp(np.linspace(np.log(0.03), np.log(10), 600)); real = {}          # Dm: for the figure, Df: fine steps to read off the largest hidden displacement
for name, tilt, limit in (("all", 0, 90), ("within 40", 0, 40)):
    v = V[train]; v = v[np.degrees(np.arccos(v @ n0)) < limit]; p, Y = basis(v, n0); m = len(v); dist = np.sqrt(((p[:, None] - p[None]) ** 2).sum(2)); rows, fine = [], []; left = lambda N, D: float(np.sqrt(max(1e-30, -np.trace(N @ g(np.minimum(D * dist * px, LAG))) / m)))          # trace(N K) with K = K(0) - gamma, and N 1 = 0
    for q in range(4): Q = np.linalg.qr(Y[:, :(q + 1) ** 2])[0]; N = np.eye(m) - Q @ Q.T; rows.append([left(N, D) for D in Dm]); fine.append(np.maximum.accumulate([left(N, D) for D in Df]))
    real[name] = dict(cameras=m, rms=rows, farthest_px=float(Dm[-1] * dist.max() * px)); print(f"real texture, {m} cameras: PSNR of the best paint at D = " + " ".join(f"{d:g}" for d in Dm)); [print(f"   degree {q}: " + " ".join(f"{-20*np.log10(x):.1f}" for x in r)) for q, r in enumerate(rows)]
    f = lambda r, e: float(np.exp(np.interp(np.log(e), np.log(r), np.log(Df)))); real[name]["hidden_mm"] = {str(b): [f(r, 10 ** (-b / 20)) for r in fine] for b in (40, 35, 30, 29.1)}; print("   largest hidden displacement (mm), degree 0..3:", {k: [round(x, 2) for x in v] for k, v in real[name]["hidden_mm"].items()})
out["real_texture"] = dict(D_mm=Dm.tolist(), px_per_mm=px, object_share=float(full.mean()), gamma=gamma.tolist(), contrast=float(np.sqrt(gamma[-20:].mean())), gradient_per_mm=float(np.sqrt(2 * g(0.5)) / 0.5 * px), cases=real); print("contrast", out["real_texture"]["contrast"], "gradient per mm", out["real_texture"]["gradient_per_mm"], "object share", full.mean()); json.dump(out, open(f"{H}/out/g1b_real_cameras.json", "w"), indent=1)
