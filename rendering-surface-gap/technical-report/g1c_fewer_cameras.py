#!/usr/bin/env python3
"""G1c: how many cameras must see a point? Random subsets of the 42 training cameras, real texture, the computation of G1b (needs its result file).
Usage: g1c_fewer_cameras.py <folder results/raw of the project>   ->   out/g1c_fewer_cameras.json"""
import json, sys, numpy as np
from scipy.interpolate import CubicSpline
try: from scipy.special import sph_harm
except ImportError:          # SciPy 1.17 and later: another name and another order of the arguments
    from scipy.special import sph_harm_y
    sph_harm = lambda m, l, azimuth, polar: sph_harm_y(l, m, polar, azimuth)
R = sys.argv[1]; H = __file__.rsplit("/", 1)[0]; c = json.load(open(f"{R}/vp0/cameras.json")); test = {f"0000{i:02d}" for i in range(0, 49, 8)}; C = np.array([x["position"] for x in c]); d = np.array([x["rotation"] for x in c])[:, :, 2]; train = np.array([x["img_name"] not in test for x in c])
A = sum(np.eye(3) - np.outer(v, v) for v in d); X = np.linalg.solve(A, sum((np.eye(3) - np.outer(v, v)) @ p for v, p in zip(d, C))); V = C - X; V /= np.linalg.norm(V, axis=1)[:, None]; n0 = V.mean(0) / np.linalg.norm(V.mean(0)); V = V[train]
b = json.load(open(f"{H}/out/g1b_real_cameras.json"))["real_texture"]; px = b["px_per_mm"]; gamma = np.array(b["gamma"]); h = np.arange(len(gamma)); g = CubicSpline(np.r_[-h[::-1], h[1:]], np.r_[gamma[::-1], gamma[1:]])
e = np.cross(n0, [0, 1, 0.1]); e /= np.linalg.norm(e); f = np.cross(n0, e); x, y, z = V @ e, V @ f, V @ n0; P = np.stack([x / z, y / z], 1); th, ph = np.arccos(np.clip(z, -1, 1)), np.arctan2(y, x); Y = []
for l in range(4):
    for m in range(-l, l + 1): v = sph_harm(abs(m), l, ph, th); Y.append(np.sqrt(2) * (v.real if m > 0 else v.imag) if m else v.real)
Y = np.stack(Y, 1); D = np.exp(np.linspace(np.log(0.03), np.log(12), 600)); LAG = len(gamma) - 1; rng = np.random.default_rng(0)


def hidden(s, db):  # largest displacement (mm) whose best paint stays below the error level; nan: not reached up to 12 mm
    p = P[s]; m = len(s); q2 = np.sqrt(((p[:, None] - p[None]) ** 2).sum(2)); K = [g(np.minimum(t * q2 * px, LAG)) for t in D]; o = []
    for q in range(4):
        k = (q + 1) ** 2; N = np.eye(m) - (lambda Q: Q @ Q.T)(np.linalg.qr(Y[s][:, :k])[0]) if m > k else np.zeros((m, m)); r = np.array([np.sqrt(max(1e-30, -(N * k_).sum() / m)) for k_ in K]); w = 10 ** (-db / 20); o.append(float(np.exp(np.interp(np.log(w), np.log(np.maximum.accumulate(r)), np.log(D)))) if r.max() > w else float("nan"))
    return o


if __name__ == "__main__":
    out = {}; ang = np.degrees(np.arccos(z))
    for db in (29.1, 40):
        out[str(db)] = {"42": hidden(np.arange(len(V)), db), "within 40 degrees": hidden(np.where(ang < 40)[0], db)}
        for n in (30, 24, 20, 18): r = np.array([hidden(rng.choice(len(V), n, replace=False), db) for _ in range(40)]); med = np.where(np.isnan(r).mean(0) < 0.5, np.nanmedian(np.where(np.isnan(r), 99, r), 0), np.nan); out[str(db)][str(n)] = med.tolist()
        print(db, "dB:", {k: np.round(v, 2).tolist() for k, v in out[str(db)].items()}, flush=True)
    # displacement that costs 0.1 dB if the added error is independent of the error the model already has (29.1 dB)
    lim = -20 * np.log10(10 ** (-29.1 / 20) * np.sqrt(10 ** 0.01 - 1)); out["cost of 0.1 dB"] = dict(level_db=float(lim), hidden=hidden(np.arange(len(V)), lim)); out["other levels"] = {str(db): np.asarray(hidden(np.arange(len(V)), db)).tolist() for db in (30, 32, 35, 50)}; print("other levels:", out["other levels"]); print("from 30 to 50 dB the displacement falls by a factor of", np.round(np.divide(out["other levels"]["30"], out["other levels"]["50"]), 2)); print("0.1 dB:", round(lim, 1), "dB level,", np.round(out["cost of 0.1 dB"]["hidden"], 2).tolist()); json.dump(out, open(f"{H}/out/g1c_fewer_cameras.json", "w"), indent=1)
