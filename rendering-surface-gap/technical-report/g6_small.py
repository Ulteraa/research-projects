#!/usr/bin/env python3
"""G6: small computations for the text (needs G1 and G1b). Writes out/g6_small.json
a) splitting a splat; b) the largest displacement that stays below an image budget; c) the force that the images still put on the surface when the colours have converged, with and without a penalty on the higher degrees."""
from g1_law import *
from scipy.optimize import brentq
out = {}; w = np.linspace(0, 1, 20001)
for o in (0.1, 0.5, 0.95, 0.99):
    for m in (2, 4): om = 1 - (1 - o) ** (1 / m); e = 1 - (1 - om * w) ** m - o * w; out[f"split {o} {m}"] = float(np.abs(e).max()); print(f"opacity {o}: split into {m} with the same thickness at the centre: alpha wrong by up to {np.abs(e).max():.4f}; kept opacity: {float((1-(1-o*w)**m-o*w).max()):.3f}")
a = json.load(open(f"{H}/out/g1_law.json")); D = np.array(a["displacement"])


def hidden(case, q, rms, e):  # largest displacement whose best paint leaves an error of at most e: bracket from the table of G1, then exact solutions inside it
    y = np.maximum.accumulate(rms)
    if y[-1] <= e: return float("inf")
    n, half, contrast = CASES[case]; an, C, p = rays(n, half); I = texture(torch.as_tensor(hit(C, p, 0.0)), contrast).numpy().ravel(); i = int(np.argmax(y > e)); left = lambda x: float(np.log(np.sqrt((fit(hit(C, p, np.exp(x)), an, I, q)[0] ** 2).mean()) / e))
    return float(np.exp(brentq(left, np.log(D[i - 1]), np.log(D[i]), xtol=2e-4)))


for n, c in a["cases"].items():
    r0 = c["rows"][0]; h = [hidden(n, r["q"], r["rms"], 0.01) for r in c["rows"]]; out[n] = dict(law_ratio=c["pixel_law"] / r0["first_order"], at40=h); print(f"{n:13s} law/measured slope {c['pixel_law']/r0['first_order']:.3f}, measured at 0.4 mm / first order {r0['rms'][3]/0.4/r0['first_order']:.3f} | hidden at 40 dB " + " ".join(f"q{r['q']}:{x:.2f}" for r, x in zip(c["rows"], h)), flush=True)
b = json.load(open(f"{H}/out/g1b_real_cameras.json")); x = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
for n, c in b.items():
    if "rows" not in c: continue          # the entry with the real texture has another form
    h = [[float(np.exp(np.interp(np.log(e), np.log(np.maximum(r["residual"], 1e-12)), np.log(x)))) for e in (0.01, 0.05, 0.1)] for r in c["rows"]]; out[n] = h; print(n[:44], "D/L for a residual of 1, 5, 10% of the contrast:", [[round(v, 2) for v in r] for r in h])
ac, C, p = rays(15, 20); T = lambda x: texture(torch.as_tensor(x), 0.12).numpy(); I = T(hit(C, p, 0.0)).ravel()


def profile(D, q, pen):  # smallest value of  mean squared image error + pen * mean squared size of the higher degrees
    x = hit(C, p, D); B = basis(x); th = np.repeat(ac / np.abs(ac).max(), W); A = sp.hstack([sp.diags(th ** k) @ B for k in range(q + 1)]).tocsc(); n = B.shape[1]; G = A.T @ A / len(I); s = G.diagonal()[:n].mean(); reg = np.concatenate([np.full(n, 1e-9 * s)] + [np.full(n, 1e-9 * s + pen / n)] * q); c = splu((G + sp.diags(reg)).tocsc()).solve(A.T @ I / len(I)); return float(((A @ c - I) ** 2).mean() + pen * (c[n:] ** 2).sum() / n)


for q, pen in ((0, 0.0), (1, 0.0), (3, 0.0), (3, 1e-3), (3, 1e-2), (3, 1e-1)):
    v = [profile(d, q, pen) for d in (1.9, 2.0, 2.1)]; force = (v[2] - v[0]) / 0.2; out[f"force {q} {pen}"] = force; print(f"degree {q} penalty {pen:g}: loss at 2 mm {v[1]:.2e}, force {force:.2e} per mm")
json.dump(out, open(f"{H}/out/g6_small.json", "w"), indent=1)
