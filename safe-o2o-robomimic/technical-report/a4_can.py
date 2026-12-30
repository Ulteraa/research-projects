#!/usr/bin/env python3
"""A4: why does the feed-forward policy fail on Can? Usage: a4_can.py <seed> [starts]      -> out/a4/can_<seed>.json
The project's network without the camera, cloned for 40 epochs (the project's length) and longer. Every episode has 400 steps, so the success within the project's limit of 150 steps can be read from the same run.
Kept for every episode: success, number of steps, and the best stage reached (reach, grasp, lift, hover) from the simulator's own staged measure."""
from arm import *
seed = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 50; os.makedirs(f"{H}/out/a4", exist_ok=True); os.makedirs(f"{W}/pol", exist_ok=True); t0 = time.time(); log = lambda *a: print(f"[can {seed} {round(time.time() - t0)}s]", *a, flush=True)
data = Data("can", cams=()); set_seed(seed); rng = np.random.default_rng(seed); tr = trainer(data); P = Player(data); out, e, loss = {}, 0, []; CURVE = [int(x) for x in os.environ.get("ARM_CURVE", "40,160,500").split(",")]
for c in CURVE:
    loss += fit_bc(tr, data, rng, c - e); e = c; log("cloning", c, "loss", round(loss[-1], 5)); f = policy(tr, "bc"); r = dict(success=[], steps=[], stage=[])
    for k in starts("can", n):
        best = np.zeros(4)

        def watch(t, im, x, a, o):
            if t % 5 == 0: np.maximum(best, P.env.staged_rewards(), out=best)
        a, b = P.play(f, k, steps=400, watch=watch); r["success"].append(int(a)); r["steps"].append(b); r["stage"].append(best.round(3).tolist())
    s, st, g = np.array(r["success"]), np.array(r["steps"]), np.array(r["stage"]); out[c] = r; log(c, "epochs: success within 400 steps", s.mean(), "within 150", ((s == 1) & (st <= 150)).mean(), "| grasped", (g[:, 1] > 0).mean(), "lifted", (g[:, 2] > 0.35).mean(), "median steps", np.median(st[s == 1]) if s.any() else None); tr.bc_encoder.train(); tr.bc_policy.train(); torch.save({k: getattr(tr, k).state_dict() for k in ("bc_encoder", "bc_policy")}, f"{W}/pol/can_{seed}_{c}.pt")
    json.dump(dict(seed=seed, starts=n, loss=loss, demo_lengths=dict(min=int(data.T.min()), median=float(np.median(data.T)), max=int(data.T.max())), play=out), open(f"{H}/out/a4/can_{seed}.json", "w"))
log("DONE")
