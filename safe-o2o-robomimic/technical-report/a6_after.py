#!/usr/bin/env python3
"""A6: two tests that were added after the first results of the plan had been seen; their own plan is out/plan_after.txt.
Usage: a6_after.py direction <seed> [starts]                 -> out/a6/direction_<seed>.json      (needs the policies of a2_seed.py state <seed>)
       a6_after.py inputs <lift|can> <seed> [starts]         -> out/a6/inputs_<task>_<seed>.json
direction: steps with a constant direction, to be compared with up0.1 and rnd0.1 of a2_seed.py on the same starts, and how constant the critic's gradient is.
inputs: the policy without joint positions, joint speeds and finger speeds; everything else as in a2_seed.py (setting state) and a4_can.py."""
from arm import *
what = sys.argv[1]; t0 = time.time(); os.makedirs(f"{H}/out/a6", exist_ok=True)
if what == "direction":
    seed, n = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 100; log = lambda *a: print(f"[direction {seed} {round(time.time() - t0)}s]", *a, flush=True); data = Data("lift", cams=()); set_seed(seed); tr = trainer(data); w = torch.load(f"{W}/pol/state_{seed}_rec.pt", weights_only=True); [getattr(tr, k).load_state_dict(w[k]) for k in ("bc_encoder", "bc_policy", "critics")]; [getattr(tr, k).eval() for k in ("bc_encoder", "bc_policy", "critics")]
    with torch.no_grad(): z = tr.bc_encoder(torch.zeros(data.n, 0), data.x); b = tr.bc_policy(z)
    A = b.clone().requires_grad_(True); g = torch.autograd.grad(tr.critics(z, A).mean(0).sum(), A)[0]; u = g / (g.norm(dim=1, keepdim=True) + 1e-12); m = u.mean(0); same = torch.from_numpy(data.demo[1:] == data.demo[:-1]); first = torch.from_numpy(data.t < 20)
    info = dict(length_of_mean_unit_gradient=float(m.norm()), cosine_next_step=float((u[1:] * u[:-1]).sum(1)[same].mean()), mean_direction=(m / m.norm()).tolist(), share_hand=float((u[:, :3] ** 2).sum(1).mean()), share_rotation=float((u[:, 3:6] ** 2).sum(1).mean()), share_gripper=float((u[:, 6] ** 2).mean()), first20_mean=u[first].mean(0).tolist(), gradient_mean=float(g.norm(dim=1).mean())); log(json.dumps(info)); m = m / m.norm(); R = np.random.default_rng(177 + seed); cur = {}

    def push(direction, length):
        def f(im, x): return (tr.bc_policy(tr.bc_encoder(im if im is not None else torch.zeros(1, 0), x)) + length * (cur["u"] if direction is None else direction)).clamp(-1, 1)
        return f
    acts = {"const0.1": push(None, 0.1), "const0.3": push(None, 0.3), "mean+0.1": push(m, 0.1), "mean-0.1": push(m, -0.1)}; P = Player(data); out = {k: dict(success=[], steps=[]) for k in acts}
    for j, k in enumerate(starts("lift", n)):
        v = torch.from_numpy(R.normal(size=7)).float(); cur["u"] = v / v.norm()                                        # one direction for the whole episode
        for a, f in acts.items(): s, t = P.play(f, k); out[a]["success"].append(int(s)); out[a]["steps"].append(t)
        if (j + 1) % 25 == 0: log(f"{j + 1} starts", {a: round(100 * float(np.mean(q["success"]))) for a, q in out.items()})
    json.dump(dict(seed=seed, starts=n, info=info, play=out), open(f"{H}/out/a6/direction_{seed}.json", "w"))
else:
    task, seed = sys.argv[2], int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else dict(lift=100, can=50)[task]; log = lambda *a: print(f"[inputs {task} {seed} {round(time.time() - t0)}s]", *a, flush=True); data = Data(task, cams=(), drop=("robot0_joint_pos", "robot0_joint_vel", "robot0_gripper_qvel")); set_seed(seed); rng = np.random.default_rng(seed); tr = trainer(data); P = Player(data); e, out, loss = 0, {}, []
    for c in map(int, os.environ.get("ARM_CURVE", "40,160").split(",")):
        loss += fit_bc(tr, data, rng, c - e); e = c; f = policy(tr, "bc"); r = dict(success=[], steps=[])
        for k in starts(task, n): a, b = P.play(f, k, steps=dict(lift=100, can=400)[task]); r["success"].append(int(a)); r["steps"].append(b)
        s, st = np.array(r["success"]), np.array(r["steps"]); out[c] = r; log(c, "epochs, loss", round(loss[-1], 5), "success", s.mean(), "within the project's limit", ((s == 1) & (st <= STEPS[task])).mean()); tr.bc_encoder.train(); tr.bc_policy.train()
        json.dump(dict(task=task, seed=seed, starts=n, loss=loss, play=out), open(f"{H}/out/a6/inputs_{task}_{seed}.json", "w"))
log("DONE")
