#!/usr/bin/env python3
"""F6: when can the flat field grow? Among all linear functions a (n.x - b) with |n| = 1, the loss falls along the best one exactly if q = E_S|n.x - b| - w_O zeta'(m) E_O[n.x - b] < 2 w_E.
For every shape: the smallest q over all directions n and offsets b (search over directions, exact weighted median for b), and the best factor of this plane (the slope with which it is predicted to stop), and what the project's setting did in the stored runs (slope at the end).
Usage: GSSDF=... f6_plane_rule.py       -> out/f6_plane_rule.json"""
import glob, importlib, json, os, sys
import numpy as np, torch
import field, flat
H = os.path.dirname(os.path.abspath(__file__)); out = {}; M, WE, WO = 0.03, 0.05, 0.2; sg = float(torch.sigmoid(torch.tensor(M)))


def smallest(S, O, dirs):
    best = (9e9, None, None, None)
    for n in dirs:
        s = np.sort(S @ n); mo = float((O @ n).mean()); k = len(s); b = s[min(k - 1, max(0, int(round(k * (0.5 - 0.5 * WO * sg)))))]        # E|s-b| + c b has its minimum at the (1 - c)/2 quantile
        A = float(np.abs(s - b).mean()); q = A - WO * sg * (mo - b)
        if q < best[0]: best = (q, A, n.tolist(), float(b))
    return best


g = torch.Generator().manual_seed(0); D3 = torch.nn.functional.normalize(torch.randn(4000, 3, generator=g), dim=1).numpy(); D3 = np.concatenate([np.eye(3), D3]); a = np.linspace(0, 2 * np.pi, 720, endpoint=False); D2 = np.stack([np.cos(a), np.sin(a)], 1)
for space, mod, dirs, pat in (("space", field, D3, "out/f2/{}_project_?_w64_b256.json"), ("plane", flat, D2, "out/flat/{}_project_?.json")):
    for name in mod.SHAPES:
        S = mod.cloud(name, 5000, torch.Generator().manual_seed(0)); O = (mod.outside if hasattr(mod, "outside") else None)
        O = O(S, 20000, torch.Generator().manual_seed(1)).numpy() if O else None
        if O is None: print("no rule for outside points in", mod); break
        q, A, n, b = smallest(S.numpy(), O, dirs); u = np.linspace(0, 1.5, 1501); G = O[:8000] @ np.array(n) - b; best = float(u[np.argmin(u * A + WO * np.logaddexp(0, M - u[:, None] * G[None]).mean(1) + WE * (1 - u) ** 2)]); runs = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/{pat.format(name)}"))]; L_ = [r["log"][-1] for r in runs]
        out[name] = dict(space=space, smallest=q, mean_distance=A, direction=n, limit=2 * WE, best_slope=best, grows=bool(q < 2 * WE), slope_at_the_end=[round(x["slope"], 3) for x in L_], steps=[x["step"] for x in L_]); print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items() if k != "direction"}, np.round(n, 2))
json.dump(out, open(f"{H}/out/f6_plane_rule.json", "w"), indent=1)
