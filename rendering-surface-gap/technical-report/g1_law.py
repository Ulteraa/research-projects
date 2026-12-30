#!/usr/bin/env python3
"""G1: how far can a surface move while the images stay (almost) the same? Writes out/g1_law.json
An opaque curve with a painted texture is seen by n cameras. The curve is moved by D towards the cameras. Its new paint may depend on the camera angle as a polynomial of degree q.
The images are linear in the paint, so the best paint comes from an exact least-squares problem: no optimiser and no starting point can hide a better answer."""
from flatland import *
from scipy.interpolate import BSpline
import scipy.sparse as sp
from scipy.sparse.linalg import splu
AMP = 0.6; STEP = 1.0; HALF = 330.0; DD = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8])
CASES = {"base": (15, 20, 0.12), "weak texture": (15, 20, 0.03), "narrow arc": (15, 7, 0.12), "wide arc": (15, 35, 0.12), "5 cameras": (5, 20, 0.12), "49 cameras": (49, 20, 0.12)}
S = lambda x: surface(torch.as_tensor(x), AMP).numpy(); DS = lambda x: slope(torch.as_tensor(x), AMP).numpy()


def rays(n, half):  # slope of every pixel ray (sideways per unit towards the scene) and the camera centres
    a, C = cameras(n, half); a, C = a.numpy(), C.numpy(); v = (np.arange(W) + 0.5 - W / 2) / F; dx = np.cos(a)[:, None] * v[None] - np.sin(a)[:, None]; dy = -(np.sin(a)[:, None] * v[None] + np.cos(a)[:, None]); return a, C, dx / -dy          # x = X + p (Y - y)


def hit(C, p, D):  # first intersection with y = s(x) + D, from the camera side (Newton from a coarse search)
    y = np.linspace(D + 16, D - 16, 321)[:, None, None]; x = C[None, :, :1] + p[None] * (C[None, :, 1:] - y); k = (y - D - S(x) <= 0).argmax(0); x = np.take_along_axis(x, k[None], 0)[0]
    for _ in range(12): f = x - C[:, :1] - p * (C[:, 1:] - S(x) - D); x = x - f / (1 + p * DS(x))
    return x


def basis(x):  # cubic B-splines on the curve, one every STEP mm
    t = np.arange(-HALF - 3 * STEP, HALF + 3.5 * STEP, STEP); return BSpline.design_matrix(np.clip(x.ravel(), -HALF + 1e-6, HALF - 1e-6), t, 3)


def fit(x, a, y, q, lam=1e-7):
    B = basis(x); th = np.repeat(a / np.abs(a).max(), W); A = sp.hstack([sp.diags(th ** k) @ B for k in range(q + 1)]).tocsc(); G = (A.T @ A); G = G + lam * G.diagonal().mean() * sp.identity(G.shape[0]); c = splu(G.tocsc()).solve(A.T @ y); return A @ c - y, c.reshape(q + 1, -1)


def first_order(x, p, a, t1, q):  # RMS of the part of  p/(1 + p s') t'  that a polynomial of degree q in the angle cannot follow, per surface point
    f = p / (1 + p * DS(x)); w = t1; r, _ = fit(x, a, (f).ravel(), q); return float(np.sqrt(np.mean((r * w.ravel()) ** 2)))


if __name__ == "__main__":
    out = dict(displacement=DD.tolist(), cases={}); t0 = time.time(); T = lambda x, c: texture(torch.as_tensor(x), c).numpy(); H1 = 1e-3
    for name, (n, half, contrast) in CASES.items():
        a, C, p = rays(n, half); x0 = hit(C, p, 0.0); I = T(x0, contrast); t1 = (T(x0 + H1, contrast) - T(x0 - H1, contrast)) / (2 * H1); g = float(np.sqrt((0.25 * (I[:, 2:] - I[:, :-2]) ** 2).mean())); b = float((DIST * np.tan(a)).std()); law = F * b * g / DIST ** 2; rows = []
        for q in range(4 if n > 5 else 3):
            zero = float(np.sqrt((fit(x0, a, I.ravel(), q)[0] ** 2).mean())); r = [float(np.sqrt((fit(hit(C, p, D), a, I.ravel(), q)[0] ** 2).mean())) for D in DD]; k1 = first_order(x0, p, a, t1, q); rows.append(dict(q=q, rms=r, zero=zero, first_order=k1)); sl = np.diff(np.log(r)) / np.diff(np.log(DD))
            print(f"{name:13s} q={q} zero {zero:.1e} first order {k1:.2e} per mm | " + " ".join(f"{v:.1e}" for v in r) + " | slopes " + " ".join(f"{v:.1f}" for v in sl) + (f" | pixel law {law:.2e}" if q == 0 else ""), flush=True)
        out["cases"][name] = dict(cameras=n, half_angle=half, contrast=contrast, gradient=g, baseline_sd=b, pixel_law=law, rows=rows)
    json.dump(out, open(f"{H}/out/g1_law.json", "w"), indent=1); print(f"{time.time()-t0:.0f} s")
