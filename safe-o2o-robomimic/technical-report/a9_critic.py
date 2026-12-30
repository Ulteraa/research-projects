#!/usr/bin/env python3
"""A9: the critic of the recorded recipe, trained longer (plan: out/plan_after.txt, A3). Usage: a9_critic.py <seed> [starts]  -> out/a9/critic_<seed>.json      (needs the policies of a2_seed.py state <seed>)
The recorded recipe (weight 20, rate 2e-5, one actor step for four critic steps) runs for 160 epochs instead of 10. After 10, 20, 40, 80 and 160 epochs: the values against the time until success, and the gradient with respect to the action.
Rollouts with the critics of 40 and 160 epochs: the adapted actor (rec), and the cloned action moved by 0.1 along the gradient (up) or against it (down). The starts are those of a2_seed.py, so its results for 10 epochs can be compared."""
from arm import *
seed = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 100; t0 = time.time(); log = lambda *a: print(f"[critic {seed} {round(time.time() - t0)}s]", *a, flush=True); os.makedirs(f"{H}/out/a9", exist_ok=True)
data = Data("lift", cams=()); set_seed(seed); np.random.default_rng(seed); tr = trainer(data); bc = torch.load(f"{W}/pol/state_{seed}_bc.pt", weights_only=True)[40]; [getattr(tr, k).load_state_dict(v) for k, v in bc.items()]; tr.initialize_rl_from_bc(); code = codes(tr, data)
ends = np.cumsum(data.T); win = np.concatenate([np.full(k, int(np.argmax(data.r.numpy()[e - k:e] > 0))) for e, k in zip(ends, data.T)]); go = torch.from_numpy(np.maximum(win - data.t, 0)); early = torch.from_numpy(data.t < 20); same = torch.from_numpy(data.demo[1:] == data.demo[:-1]); STAGE = (10, 20, 40, 80, 160); info, keep = {}, {}
frozen = lambda net: copy.deepcopy(net).requires_grad_(False).eval()


def watch(e, tr, z, b):
    if e not in STAGE: return
    A = b.clone().requires_grad_(True); g = torch.autograd.grad(tr.critics(z, A).mean(0).sum(), A)[0]; u = g / (g.norm(dim=1, keepdim=True) + 1e-12); m = u.mean(0); before = go > 0
    with torch.no_grad(): q = tr.critics(z, data.a).mean(0); true = 0.99 ** go.float(); a = tr.actor(z)
    info[e] = dict(steps=tr.update_index, values=[[k, float(q[go == k].mean()), 0.99 ** k] for k in range(0, 50, 5)], error=float((q - true)[before].pow(2).mean().sqrt()), mean_value=float(q[before].mean()), mean_true=float(true[before].mean()), correlation=float(np.corrcoef(q[before], true[before])[0, 1]), mean_unit=float(m.norm()), direction=(m / m.norm()).tolist(), early=u[early].mean(0).tolist(), cosine_next=float((u[1:] * u[:-1]).sum(1)[same].mean()), gradient=float(g.norm(dim=1).mean()), moved=float((a - b).norm(dim=1).mean()))
    log(e, {k: round(v, 3) for k, v in info[e].items() if isinstance(v, float)}, "up %.2f grip %.2f | first 20 steps: up %.2f grip %.2f" % (info[e]["direction"][2], info[e]["direction"][6], info[e]["early"][2], info[e]["early"][6]))
    if e == 10: w = torch.load(f"{W}/pol/state_{seed}_rec.pt", weights_only=True); d = max(float((w["critics"][k] - v).abs().max()) for k, v in tr.critics.state_dict().items()); info["difference_to_the_recorded_critic"] = d; log("largest difference of the weights to the critic of a2_seed", d)
    keep[e] = frozen(tr.critics), frozen(tr.actor)


adapt(tr, data, np.random.default_rng(1000 + seed), max(STAGE), code=code, watch=watch); json.dump(dict(seed=seed, info=info), open(f"{H}/out/a9/values_{seed}.json", "w")); enc, pol = frozen(tr.bc_encoder), frozen(tr.bc_policy)


def push(critic, way):
    def f(im, x):
        with torch.enable_grad(): z = enc(im, x); a = pol(z).detach().requires_grad_(True); u = torch.autograd.grad(critic(z, a).mean(), a)[0]
        return (a.detach() + way * 0.1 * u / (u.norm() + 1e-12)).clamp(-1, 1)
    return f


acts = {}
for e in (40, 160): c, p = keep[e]; acts.update({f"up{e}": push(c, 1), f"down{e}": push(c, -1), f"rec{e}": lambda im, x, p=p: p(enc(im, x))})
out = evaluate(Player(data), acts, starts("lift", n), log=log); json.dump(dict(seed=seed, starts=n, info=info, play=out), open(f"{H}/out/a9/critic_{seed}.json", "w")); log("DONE", {k: float(np.mean(v["success"])) for k, v in out.items()})
