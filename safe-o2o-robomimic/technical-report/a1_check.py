#!/usr/bin/env python3
"""A1: the test bench itself. (1) Our batches equal those of the project's own data class. (2) The same start number gives the same scene, whatever was played before. (3) Speed. Usage: a1_check.py"""
from arm import *
import tempfile
from safe_o2o_robomimic import RoboMimicOfflineDataset
t0 = time.time(); d = Data("lift", cams=["agentview"]) if json.load(open(f"{H}/out/a0_lift.json"))["demos"] == 200 else Data("lift", cams=()); print("data", d.n, "rows", round(time.time() - t0, 1), "s", d.x.shape, "lengths", d.T.min(), d.T.max())
if d.cams:
    with tempfile.TemporaryDirectory(dir=W) as T:                      # a small file in the layout that the project's class expects
        f = h5py.File(f"{D}/lift_low_dim.hdf5")["data"]
        with h5py.File(f"{T}/image.hdf5", "w") as g:
            q = 0; names = sorted(f, key=lambda k: int(k[5:]))[:9]     # nine demonstrations: the project sorts the names as text, which is the same order for fewer than ten
            for n in names:
                G = g.create_group(f"data/{n}"); T_ = len(f[n]["actions"]); [G.create_dataset(k, data=f[n][k][:]) for k in ("actions", "rewards", "dones")]
                for o, im in (("obs", d.img), ("next_obs", d.nxt)): O = G.create_group(o); [O.create_dataset(k, data=f[n][o][k][:]) for k in KEYS]; O.create_dataset("agentview_image", data=im[q:q + T_, 0].numpy().transpose(0, 2, 3, 1))
                q += T_
        p = RoboMimicOfflineDataset(f"{T}/image.hdf5", ["agentview_image"], KEYS, normalize_robot_state=False); b = [p[i] for i in range(len(p))]; me = d.batch(torch.arange(len(p))); st = lambda k: torch.stack([v[k] for v in b]); un = lambda z: z * torch.from_numpy(d.std) + torch.from_numpy(d.mean)
        E = dict(images=st("images") - me["images"], next_images=st("next_images") - me["next_images"], state=st("robot_state") - un(me["robot_state"]), next_state=st("next_robot_state") - un(me["next_robot_state"]), action=st("action") - me["action"], reward=st("reward") - me["reward"], done=st("done") - me["done"]); print("largest difference to the project's data class:", {k: float(v.abs().max()) for k, v in E.items()})
e = make("lift"); seed_env(e, 1000); e.reset(); V = []
for _ in range(8): o = e.step(np.r_[np.ones(3) * .3, np.zeros(4)])[0]; q = np.abs(o["agentview_image"].astype(int) - picture(e, "agentview")); V.append([q.max(), (q > 8).mean()])
print("sensor picture against our own: largest difference, share of values that differ by more than 8:", np.array(V).max(0))
P = Player(d); zero = lambda im, x: torch.zeros(1, 7); S = []
for k in (1000, 1001, 1000): P.k = None; o = P.start(k); S.append(np.concatenate([o["object-state"], o["robot0_joint_pos"]])); [P.env.step(np.random.default_rng(1).normal(size=7) * .3) for _ in range(5)]
act = lambda seed: (lambda g: (lambda im, x: g.uniform(-1, 1, 7)))(np.random.default_rng(seed)); trace = []
def rec(k, seed, sink): return P.play(act(seed), k, steps=60, watch=lambda t, im, x, a, o: sink.append(np.r_[x[0].numpy(), im.sum() if im is not None else 0]))
A, B, C = [], [], []; rec(1005, 7, A); rec(1005, 8, C); rec(1005, 7, B); P.k = None; F = []; rec(1005, 7, F); print("60 random steps from the same start, again without building the scene:", np.abs(np.array(A) - np.array(B)).max(), " after building it again:", np.abs(np.array(A) - np.array(F)).max(), " other actions:", np.abs(np.array(A) - np.array(C)).max())
t0 = time.time(); [P.start(1005) for _ in range(5)]; print("start without building:", round((time.time() - t0) / 5 * 1000), "ms")
print("same start number:", np.abs(S[0] - S[2]).max(), " another number:", np.abs(S[0] - S[1]).max()); t0 = time.time(); print(P.play(zero, 1000)); print("rollout of 100 steps:", round(time.time() - t0, 2), "s")
tr = trainer(d); t0 = time.time(); rng = np.random.default_rng(0); [tr.train_bc_step(d.batch(i)) for i in loader(d, rng)[:20]]; print("cloning step", round((time.time() - t0) / 20 * 1000), "ms"); tr.initialize_rl_from_bc(); t0 = time.time(); [tr.train_rl_step(d.batch(i)) for i in loader(d, rng)[:20]]; print("critic step", round((time.time() - t0) / 20 * 1000), "ms")

# (4) our fast adaptation step equals the project's step
import copy as cp
torch.manual_seed(0); a = trainer(d); [a.train_bc_step(d.batch(i)) for i in loader(d, rng)[:30]]; a.initialize_rl_from_bc(); b = trainer(d)
for k in ("bc_encoder", "bc_policy", "rl_encoder", "actor", "critics", "target_rl_encoder", "target_actor", "target_critics"): getattr(b, k).load_state_dict(cp.deepcopy(getattr(a, k).state_dict()))
[p.requires_grad_(False) for m in (b.bc_encoder, b.bc_policy, b.rl_encoder) for p in m.parameters()]; L = loader(d, np.random.default_rng(3))[:40]; [a.train_rl_step(d.batch(i)) for i in L]; import arm; keep = arm.loader; arm.loader = lambda *q, **k: L; t0 = time.time(); adapt(b, d, None, epochs=1); arm.loader = keep; print("40 fast steps", round(time.time() - t0, 1), "s with the codes")
print("largest difference after 40 steps:", {k: max(float((p - q).abs().max()) for p, q in zip(getattr(a, k).parameters(), getattr(b, k).parameters())) for k in ("actor", "critics", "target_critics")}, " moved by", max(float((p - q).abs().max()) for p, q in zip(a.actor.parameters(), a.bc_policy.parameters())))
