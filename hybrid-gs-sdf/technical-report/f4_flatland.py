#!/usr/bin/env python3
"""F4: the whole system in the plane. A closed painted curve, 24 cameras all around with one-dimensional images, 400 Gaussians that start on a noisy cloud with 10% wrong points, the published learning rates, 10,000 steps with one image each;
the field starts at step 1,000 and the coupling at step 3,000 as in the project. No splitting or removal of Gaussians. Usage: GSSDF=... f4_flatland.py <shape|all> <variants|all> <seeds>   -> out/f4/<shape>_<variant>_<seed>.json, .npz
Variants: alone (no field) | project (losses, weights and coupling of the project, 256 inputs for the scene code) | both (repaired field, the coupling moves both sides) | centres (repaired field, the coupling moves the centres only) | true (exact distance, centres only)"""
from flat import *
import f2_flat
from f2_flat import Losses, field_for, fit_start
W, FOC, RAD, STEPS, N, NOISE = 200, 270.0, 2.0, 10000, 400, 0.01; ALL = ["alone", "project", "both", "centres", "true"]


def paint(x, seed):  # colour of the plane; the object shows it on its surface. Between about 0.2 and 0.9, waves of 0.06 to 0.5 (the object has size 1)
    r = np.random.default_rng(1000 + seed); v = 0
    for _ in range(12): k = 2 * np.pi / np.exp(r.uniform(np.log(0.06), np.log(0.5))); t = r.uniform(0, 2 * np.pi); v = v + float(r.uniform(0.5, 1)) * torch.sin(float(k * np.cos(t)) * x[..., 0] + float(k * np.sin(t)) * x[..., 1] + float(r.uniform(0, 6.28)))
    return 0.55 + 0.09 * v.clamp(-3.8, 3.8)


def rays(t): c = RAD * torch.stack([torch.sin(t), torch.cos(t)], -1); f = -c / RAD; r = torch.stack([-f[..., 1], f[..., 0]], -1); u = (torch.arange(W) + 0.5 - W / 2) / FOC; d = f[:, None] + u[None, :, None] * r[:, None]; return c, f, r, d


def photo(shape, t, seed):  # images and depths of the true object
    c, f, r, d = rays(t); l = L(d); u = d / l[..., None]; s = torch.full(l.shape, RAD - 0.95); D = SHAPES[shape]
    for _ in range(200): s = s + D(c[:, None] + s[..., None] * u)
    p = c[:, None] + s[..., None] * u; hit = (D(p).abs() < 1e-3) & (s < 3.2); return torch.where(hit, paint(p, seed), torch.zeros(())), torch.where(hit, s / l, torch.full((), float("nan")))


def shot(P, c, f, r, depth=False):
    d = P["pos"] - c; X, Z = d @ r, d @ f; u = FOC * X / Z + W / 2; co, si = torch.cos(P["ang"][:, 0]), torch.sin(P["ang"][:, 0]); A, B = torch.exp(2 * P["scale"][:, 0]), torch.exp(2 * P["scale"][:, 1]); g = (FOC / Z)[:, None] * r[None] - (FOC * X / Z ** 2)[:, None] * f[None]
    var = (g[:, 0] * co + g[:, 1] * si) ** 2 * A + (-g[:, 0] * si + g[:, 1] * co) ** 2 * B + 0.25; o = torch.argsort(Z.detach()); al = torch.sigmoid(P["op"][o, 0])[:, None] * torch.exp(-0.5 * (torch.arange(W) + 0.5 - u[o][:, None]) ** 2 / var[o][:, None]); T = torch.cumprod(torch.cat([torch.ones(1, W), 1 - al]), 0); w = T[:-1] * al
    if depth: return (w * Z[o][:, None]).sum(0) / w.sum(0).clamp(min=1e-6), Z[o][(T[1:] < 0.5).int().argmax(0)], T[-1]
    return (w * (0.5 + 0.28209 * P["dc"][o, 0])[:, None]).sum(0)


def run(shape, variant, seed):
    D = f"{H}/out/f4"; os.makedirs(D, exist_ok=True); out = f"{D}/{shape}_{variant}_{seed}"
    if os.path.exists(out + ".json"): return
    t0 = time.time(); g = torch.Generator().manual_seed(900 + seed); rng = np.random.default_rng(seed); tr = torch.arange(24) * 2 * math.pi / 24; te = tr + math.pi / 24; I, _ = photo(shape, tr, seed); J, ZJ = photo(shape, te, seed); I = I + NOISE * torch.randn(I.shape, generator=g); c, f, r, _ = rays(tr); ct, ft, rt, _ = rays(te)
    S = cloud(shape, 5000, g); a, b = box_of(S); S = S + 0.01 * torch.randn(S.shape, generator=g); wrong = torch.rand(len(S), generator=g) < 0.1; S[wrong] = torch.rand(int(wrong.sum()), 2, generator=g) * (b - a) + a                   # the noisy cloud: start of the Gaussians and data of the field
    x = S[:N]; e = torch.sort(torch.cdist(x, x), 1).values[:, 1:4].mean(1); P = dict(pos=x.clone(), scale=e.clamp(min=1e-4).log()[:, None].repeat(1, 2), ang=torch.zeros(N, 1), op=torch.full((N, 1), -2.197), dc=((paint(x, seed) - 0.5) / 0.28209)[:, None]); P = {k: v.requires_grad_(True) for k, v in P.items()}; lr = dict(pos=1.6e-4 * 2.2, scale=0.005, ang=0.001, op=0.05, dc=0.0025); opt = torch.optim.Adam([dict(params=[P[k]], lr=lr[k]) for k in P], eps=1e-15)
    F_ = None
    if variant in ("project", "both", "centres"):
        on = {"project"} if variant == "project" else {"rays", "start", "eik", "sharp", "strong"}; F_, lrf, _ = field_for(on, seed); fit_start(F_, S, a, b, g) if "start" in on else None; M = Losses(shape, on, S, g, cloud_true=False); of = torch.optim.Adam(F_.net.parameters(), lr=lrf, betas=(0.9, 0.99))
    log = []; order = []

    def look(k):
        with torch.no_grad():
            m = [float(((shot(P, ct[i], ft[i], rt[i]) - J[i]) ** 2).mean()) for i in range(len(te))]; q = [shot(P, ct[i], ft[i], rt[i], True) for i in range(len(te))]; ok = ~torch.isnan(ZJ); e1 = torch.stack([v[0] for v in q])[ok] - ZJ[ok]; e2 = torch.stack([v[1] for v in q])[ok] - ZJ[ok]; op = torch.sigmoid(P["op"][:, 0]); dist = SHAPES[shape](P["pos"]).abs(); vis = op > 0.05
        R = dict(step=k, heldout=float(np.mean([-10 * math.log10(v) for v in m])), mean_depth=float(e1.abs().mean()), median_depth=float(e2.abs().median()), depth_far=float((e2.abs() > 0.05).float().mean()), distance=float((dist * op)[vis].sum() / op[vis].sum()), far=float((dist[vis] > 0.03).float().mean()), visible=int(vis.sum()), wrong_distance=float(dist[wrong[:N]].mean()), wrong_far=float(((dist > 0.03) & vis)[wrong[:N]].float().mean()))
        if F_ is not None: R.update(coupling=float(evaluate(F_, P["pos"].detach()).abs().mean()), field=measure(F_, shape, cloud(shape, 3000, torch.Generator().manual_seed(1))))
        log.append(R)
    look(0)
    for k in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = lr["pos"] * 0.01 ** (k / STEPS)
        if not order: order = list(rng.permutation(len(tr)))
        i = order.pop(); loss = (shot(P, c[i], f[i], r[i]) - I[i]).abs().mean()
        if F_ is not None and k > 1000: loss = loss + M(F_)[0]
        if k > 3000 and variant != "alone":
            if variant == "true": z = SHAPES[shape](P["pos"])
            elif variant == "centres": v = [p.requires_grad_(False) for p in F_.net.parameters()]; z = F_(P["pos"]); [p.requires_grad_(True) for p in v]
            else: z = F_(P["pos"])
            loss = loss + 0.5 * z.abs().mean()
        opt.zero_grad(set_to_none=True); 
        if F_ is not None: of.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        if F_ is not None and k > 1000: of.step()
        if k in (1000, 3000, 5000, 10000): look(k)
    X, _ = grid(); Q = {k: v.detach().numpy() for k, v in P.items()}; np.savez_compressed(out + ".npz", value=evaluate(F_, X).numpy().astype(np.float32) if F_ is not None else np.zeros(1), wrong=wrong[:N].numpy(), first=x.numpy(), **Q); json.dump(dict(shape=shape, variant=variant, seed=seed, log=log, seconds=time.time() - t0), open(out + ".json", "w"))
    e = log[-1]; print(shape, variant, seed, round(time.time() - t0), "s", {k: round(v, 4) for k, v in e.items() if isinstance(v, float)}, {k: round(v, 3) for k, v in e.get("field", {}).items() if k in ("iou", "slope", "chamfer")}, flush=True)


if __name__ == "__main__":
    for s in map(int, sys.argv[3].split(",")):
        for h in (list(SHAPES) if sys.argv[1] == "all" else sys.argv[1].split(",")):
            for v in (ALL if sys.argv[2] == "all" else sys.argv[2].split(",")): run(h, v, s)
