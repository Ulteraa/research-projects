#!/usr/bin/env python3
"""F3, plane: the coupling loss alone, without images. 1,000 centres (900 near the curve with noise 0.01, 100 floating anywhere in the box, at least 0.05 from the curve) and a trained field of f2_flat.py.
Loss = the losses of the field + 0.5 * mean |f(centre)| (the project's weight). Usage: GSSDF=... f3_flat.py <shape|all> <seeds>   -> out/f3/<shape>_<case>_<seed>.json
Cases: flat (field of the "project" run, both sides move, the project's losses) | both (field of the repair, both sides move) | centres (the same, the field gets no gradient from the coupling)."""
from flat import *
from f2_flat import Losses, field_for
STEPS, N, NF = 3000, 1000, 100


def crossing(f, X, r=0.03):
    """Share of the points X that have a zero of the field within the distance r (the sign of f changes on a small circle, or |f| is below r with slope one)."""
    t = torch.arange(16) * 2 * math.pi / 16; R = r * torch.stack([torch.cos(t), torch.sin(t)], 1); v = evaluate(f, torch.cat([X[:, None], X[:, None] + R[None]], 1)); return ((v.min(1).values < 0) & (v.max(1).values > 0))


def run(shape, case, seed):
    D = f"{H}/out/f3"; os.makedirs(D, exist_ok=True); out = f"{D}/{shape}_{case}_{seed}.json"
    if os.path.exists(out): return
    g = torch.Generator().manual_seed(500 + seed); S = cloud(shape, 5000, g); src = "project" if case == "flat" else "rays+start+eik+sharp+strong"; on = set(src.split("+")); f, lrf, _ = field_for(on, seed); w = f"{H}/out/flat/{shape}_{src}_{seed}.json"
    while not os.path.exists(w): time.sleep(5)                                   # the training run of the field may still be going
    f.net.load_state_dict(torch.load(w[:-5] + ".pt")); d = SHAPES[shape]; a, b = box_of(S)
    x = S[:N - NF] + 0.01 * torch.randn(N - NF, 2, generator=g); q = torch.rand(20000, 2, generator=g) * (b - a) + a; q = q[d(q).abs() > 0.05][:NF]; mu = torch.cat([x, q]).clone().requires_grad_(True); start = mu.detach().clone(); M = Losses(shape, on, S, g); lr = 1.6e-4 * 2.2
    of = torch.optim.Adam(f.net.parameters(), lr=lrf, betas=(0.9, 0.99)); om = torch.optim.Adam([mu], lr=lr, eps=1e-15); log = []

    def look(k):
        e = d(mu.detach()).abs(); z = crossing(f, start[-NF:]); log.append(dict(step=k, near=float(e[:-NF].mean()), floaters=float(e[-NF:].mean()), floaters_median=float(e[-NF:].median()), moved_near=float(L(mu.detach() - start)[:-NF].mean()), moved_floaters=float(L(mu.detach() - start)[-NF:].mean()), arrived=float((e[-NF:] < 0.02).float().mean()), coupling=float(evaluate(f, mu.detach()).abs().mean()), false_zero=float(z.float().mean()), field=measure(f, shape, S)))
    look(0)
    for k in range(1, STEPS + 1):
        om.param_groups[0]["lr"] = lr * 0.01 ** (k / 30000)                   # the published schedule over 30,000 steps
        loss, _ = M(f)
        if case == "centres":
            v = [p.requires_grad_(False) for p in f.net.parameters()]; c = f(mu).abs().mean(); [p.requires_grad_(True) for p in v]
        else: c = f(mu).abs().mean()
        of.zero_grad(set_to_none=True); om.zero_grad(set_to_none=True); (loss + 0.5 * c).backward(); of.step(); om.step()
        if k in (300, 1000, 2000, 3000): look(k)
    X, _ = grid(); np.savez_compressed(out[:-5] + ".npz", value=evaluate(f, X).numpy().astype(np.float32), start=start.numpy(), end=mu.detach().numpy()); json.dump(dict(shape=shape, case=case, seed=seed, log=log), open(out, "w"))
    A, B = log[0], log[-1]; print(shape, case, seed, {k: (round(A[k], 3), round(B[k], 3)) for k in A if k not in ("step", "field")}, "iou", round(A["field"]["iou"], 3), round(B["field"]["iou"], 3), "chamfer", round(A["field"].get("chamfer", -1), 4), round(B["field"].get("chamfer", -1), 4), flush=True)


if __name__ == "__main__":
    for s in map(int, sys.argv[2].split(",")):
        for h in (list(SHAPES) if sys.argv[1] == "all" else sys.argv[1].split(",")):
            for c in ("flat", "both", "centres"): run(h, c, s)
