#!/usr/bin/env python3
"""G2: a displaced surface leaves a trace in its own view-dependent colours. Writes out/g2_signature.json
The degree-one colour of a surface point must equal  D * (dp/dangle) * (change of the paint along the surface).  So the displacement D can be read off by a regression, window by window.
Test: 11 displacements, image noise, and a second scene with real view-dependent light (a moving highlight) that does not come from a displacement."""
from g1_law import *
WIN = 20.0; EDGE = 130.0


def shading(x, a, amount):  # a soft highlight: its place on the surface moves with the camera; it is not a displacement
    c = np.repeat(60 * np.sin(a) / np.sin(np.abs(a).max()), W); return amount * np.exp(-0.5 * ((x.ravel() - c) / 25) ** 2)


def geometry(a, C, D):  # dp/dangle/(1 + p s')^2 at the points of a grid on the moved surface, in the mean over the cameras, per unit of the scaled angle
    g = np.arange(-EDGE, EDGE + 0.5, 1.0); p = (C[:, :1] - g[None]) / (C[:, 1:] - S(g)[None] - D); p = -p; th = a / np.abs(a).max(); f = p / (1 + p * DS(g)[None]); return g, np.stack([np.polyfit(th, f[:, i], 1)[0] for i in range(len(g))])


def estimate(c, a, C, D, noise_free=None):
    g, k = geometry(a, C, D); e = 0.5; c0 = lambda x: basis(x) @ c[0]; c1 = basis(g) @ c[1]; t1 = (c0(g + e) - c0(g - e)) / (2 * e); X = k * t1; w = [(g >= s) & (g < s + WIN) for s in np.arange(-EDGE, EDGE - WIN + 1, WIN)]
    return np.array([(X[m] @ c1[m]) / (X[m] @ X[m]) for m in w]), float((X @ c1) / (X @ X)), float(np.corrcoef(X, c1)[0, 1])


if __name__ == "__main__":
    t0 = time.time(); T = lambda x: texture(torch.as_tensor(x), 0.12).numpy(); rng = np.random.default_rng(0); a, C, p = rays(15, 20); x0 = hit(C, p, 0.0); out = []; DD = np.array([-8, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 8.0])
    for scene, noise, light, q in (("clean", 0, 0, 1), ("noise 0.01", 0.01, 0, 1), ("noise 0.01, degree 3", 0.01, 0, 3), ("noise and highlight", 0.01, 0.08, 1)):
        for D in DD:
            I = T(x0).ravel() + shading(x0, a, light) + noise * rng.standard_normal(x0.size); r, c = fit(hit(C, p, D), a, I, q, 1e-4); w, whole, rho = estimate(c, a, C, D); out.append(dict(scene=scene, D=float(D), whole=whole, windows=w.tolist(), correlation=rho, rms=float(np.sqrt((r ** 2).mean()))))
        s = [o for o in out if o["scene"] == scene]; e = np.array([o["whole"] - o["D"] for o in s]); ew = np.concatenate([np.array(o["windows"]) - o["D"] for o in s if abs(o["D"]) <= 3]); print(f"{scene:22s} estimates", " ".join(f"{o['D']:g}:{o['whole']:.2f}" for o in s), f"| windows (|D|<=3): median error {np.median(ew):+.2f}, median size {np.median(np.abs(ew)):.2f}, 90% {np.quantile(np.abs(ew), .9):.2f} mm | correlation {min(o['correlation'] for o in s if abs(o['D'])>=1):.2f}.. ")
    # repeated: estimate, move, paint again
    I = T(x0).ravel() + 0.01 * rng.standard_normal(x0.size); D = 6.0; path = [D]
    for _ in range(5): r, c = fit(hit(C, p, D), a, I, 1, 1e-4); D -= estimate(c, a, C, D)[1]; path.append(D)
    print("start 6 mm away, corrected with its own colours:", " ".join(f"{d:.3f}" for d in path)); json.dump(dict(rows=out, path=path), open(f"{H}/out/g2_signature.json", "w"), indent=1); print(f"{time.time()-t0:.0f} s")
