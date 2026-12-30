#!/usr/bin/env python3
"""A10: small facts for the text. Usage: a10_checks.py <seeds ...>  -> out/a10_checks.json      (needs the policies of a2_seed.py state <seed>)
  demonstrations   number of steps, and the step at which the task is solved for the first time
  bound            step of the adapted actor against the bound of the report, d / (2 lambda) times the length of the gradient of the advice at the actor's own action (the bound holds for the exact minimiser, not for a network)
  steps            real length of the step of 0.1 along the gradient, against it and in random directions, after the action is cut to [-1, 1]"""
from arm import *
out = dict(demonstrations={}, seeds={})
for task in ("lift", "can"):
    f = h5py.File(f"{D}/{task}_low_dim.hdf5", "r")["data"]; T = np.array([len(f[d]["rewards"]) for d in f]); w = np.array([int(np.argmax(f[d]["rewards"][:] > 0)) + 1 for d in f]); q = lambda v: dict(median=float(np.median(v)), max=int(v.max()), min=int(v.min())); out["demonstrations"][task] = dict(n=len(T), rows=int(T.sum()), steps=q(T), solved_after=q(w), all_solved=bool(all((f[d]["rewards"][:] > 0).any() for d in f)), later_than_limit=float((w > STEPS[task]).mean())); print(task, out["demonstrations"][task])
data = Data("lift", cams=())
for s in map(int, sys.argv[1:]):
    tr = trainer(data); w = torch.load(f"{W}/pol/state_{s}_rec.pt", weights_only=True); [getattr(tr, k).load_state_dict(v) for k, v in w.items()]
    with torch.no_grad(): z = tr.bc_encoder(torch.zeros(data.n, 0), data.x); b = tr.bc_policy(z); p = tr.actor(z)
    def grad(a, mu):
        A = a.clone().requires_grad_(True); Q = tr.critics(z, A); return torch.autograd.grad((Q.mean(0) - mu * Q.std(0, unbiased=False)).sum(), A)[0]
    G = grad(p, tr.lambda_unc).norm(dim=1); step = (p - b).norm(dim=1); r = step / (7 / (2 * tr.lambda_bc) * G); g = grad(b, 0.0); u = g / g.norm(dim=1, keepdim=True); R = torch.randn(b.shape, generator=torch.Generator().manual_seed(s)); R = R / R.norm(dim=1, keepdim=True); L = lambda v: float(((b + 0.1 * v).clamp(-1, 1) - b).norm(dim=1).mean())
    out["seeds"][s] = dict(share_over_bound=float((r > 1).float().mean()), largest_ratio=float(r.max()), median_ratio=float(r.median()), step=float(step.mean()), bound=float(7 / (2 * tr.lambda_bc) * G.mean()), gradient_at_actor=float(G.mean()), gradient_max=float(G.max()), real_length=dict(up=L(u), down=L(-u), random=L(R))); print(s, json.dumps(out["seeds"][s]))
json.dump(out, open(f"{H}/out/a10_checks.json", "w"), indent=1)
