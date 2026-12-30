#!/usr/bin/env python3
"""G3: how far can a splatted surface move inside an image budget, and what does colour compensation buy? Usage: g3_steps.py <number of splats>; writes out/g3_steps_<number>.json
A Flatland model of 80 (or 240) splats sits D mm off the true surface; its colours (degree q in the camera angle) are the best ones for the images of the true surface. A geometry loss, the mean squared height
above the true surface, pulls it back. Two rules, both judged by rendering again: (a) positions only, along the geometry gradient; (b) positions and colours together, with the step
-(J'J/n + nu W)^-1 g  that keeps the predicted image change small (best of nine values of nu). Reported: mean motion towards the true surface at a given image change (RMS)."""
from flatland import *
from g1_law import AMP
N = int(sys.argv[1]); HALF = 120.0; NU = 10.0 ** np.arange(-9, 0); BUDGET = (0.001, 0.003, 0.01); gap = lambda P: P[:, 1] - surface(P[:, 0], AMP)


def setup(D, deg):
    T = make(N, 0.12, HALF, 0, 0.1, 0, 3.0, AMP); a, C = cameras(9, 20); I = render(T, a, C); P = make(N, 0.12, HALF, deg, 0.1, 0, 3.0, AMP); P[:, 1] += D; B = colour_part(P, a, C, deg); G = B.T @ B; G += 1e-6 * G.diagonal().mean() * torch.eye(len(G)); P[:, 6:] = torch.linalg.solve(G, B.T @ I.reshape(-1)).reshape(deg + 1, N).T; return P, a, C, I
def colour_part(P, a, C, deg): A = weights(P, a, C); th = a / 0.35; return torch.cat([A * th[:, None, None] ** k for k in range(deg + 1)], 2).reshape(-1, N * (deg + 1))          # images are linear in the colours


def curve(P, dp, dc, a, C, base, steps):  # exact image change and mean motion towards the truth
    m = P[:, 0].abs() < 90; h0 = gap(P)[m].mean(); out = []
    for s in steps: Q = P.clone(); Q[:, :2] += s * dp; Q[:, 6:] += s * dc; out.append((float((render(Q, a, C) - base).pow(2).mean().sqrt()), float(h0 - gap(Q)[m].mean())))
    return np.array(out)


def reach(c, b):  # largest motion before the image change first exceeds the budget
    k = np.argmax(c[:, 0] > b) if (c[:, 0] > b).any() else len(c); return 0.0 if k == 0 else float(c[k - 1, 1]) if k == len(c) else float(np.interp(b, c[k - 1:k + 1, 0], c[k - 1:k + 1, 1]))


out = {}; t0 = time.time()
for D in (1.0, 3.0)[:1 if N > 100 else 2]:
    for deg in (0, 1, 2):
        P, a, C, I = setup(D, deg); base = render(P, a, C); f = lambda p: render(torch.cat([p.reshape(N, 2), P[:, 2:]], 1), a, C).reshape(-1); p0 = P[:, :2].reshape(-1); E = torch.eye(2 * N); Jp = torch.cat([torch.func.jacfwd(lambda z: f(p0 + e.T @ z))(torch.zeros(len(e))) for e in E.split(max(4, 1600 // N))], 1); B = colour_part(P, a, C, deg); n = len(Jp); h = gap(P); g = torch.stack([-h * slope(P[:, 0], AMP), h], 1).reshape(-1) / N; steps = np.logspace(-2.5, 0, 26)
        gi = Jp.T @ (base - I).reshape(-1) / n; cos = float(gi @ g / gi.norm() / g.norm()); only = curve(P, (-g / g.abs().max() * D).reshape(N, 2), torch.zeros(N, deg + 1), a, C, base, steps); J = torch.cat([Jp, B], 1); M = J.T @ J / n; W = torch.cat([torch.ones(2 * N) * 1.0, torch.ones(N * (deg + 1)) * 100.0]); best = []
        for nu in NU: x = -torch.linalg.solve(M + nu * torch.diag(W), torch.cat([g, torch.zeros(N * (deg + 1))])); x = x / x[:2 * N].abs().max() * D; best.append(curve(P, x[:2 * N].reshape(N, 2), x[2 * N:].reshape(deg + 1, N).T, a, C, base, steps))
        r = dict(degree=deg, D=D, cosine=cos, start_rms=float((base - I).pow(2).mean().sqrt()), positions_only=[reach(only, b) for b in BUDGET], with_colours=[max(reach(c, b) for c in best) for b in BUDGET], nu=[float(NU[int(np.argmax([reach(c, b) for c in best]))]) for b in BUDGET]); out[f"{D:g} mm, degree {deg}"] = r
        print(f"D {D:g} degree {deg}: start RMS {r['start_rms']:.4f} cosine {cos:+.3f} | motion (mm) at image change " + "/".join(map(str, BUDGET)) + ": positions only " + "/".join(f"{x:.3f}" for x in r["positions_only"]) + " | with colours " + "/".join(f"{x:.3f}" for x in r["with_colours"]) + f" | nu {r['nu']} {time.time()-t0:.0f} s", flush=True)
json.dump(out, open(f"{H}/out/g3_steps_{N}.json", "w"), indent=1)
