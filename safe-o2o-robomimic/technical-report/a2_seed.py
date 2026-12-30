#!/usr/bin/env python3
"""A2: one training seed on Lift. Usage: a2_seed.py <setting> <seed> [starts]      (writes out/a2/<setting>_<seed>.json; policies in $ARM_WORK/pol)
Settings (inputs of the policy)
  state     numbers of the arm and of the cube, no camera
  image     the project's inputs: the same numbers and the camera
  noobj     only the numbers of the arm (a blind policy)
  imgnoobj  camera and numbers of the arm, no numbers of the cube
From the policy cloned for 40 epochs (the project's length) the adaptation starts in several versions. All use the same cloned policy, the same first critics and the same order of the data:
  rec  the recorded recipe (weight 20, rate 2e-5, one actor step per four critic steps, 10 epochs)      rec-  the same, but the actor follows the critic in the opposite direction      rec0  without the critic's advice
  mid  weight 2, rate 1e-4, every step, 20 epochs, with mid-      far  weight 0.2, otherwise like mid, with far-
Direct test of the critic: at every step the cloned action is moved by the length 0.1 or 0.3 along the critic's gradient (up), against it (down) or in a random direction (rnd).
All policies of one seed play the same start states; bc40, rec, rec- and rec0 play all of them, the others the first half."""
from arm import *
setting, seed = sys.argv[1], int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 200; tag = f"{setting}_{seed}"; os.makedirs(f"{H}/out/a2", exist_ok=True); os.makedirs(f"{W}/pol", exist_ok=True); t0 = time.time(); log = lambda *a: print(f"[{tag} {round(time.time() - t0)}s]", *a, flush=True)
cams, drop = dict(state=((), ()), image=(("agentview",), ()), noobj=((), ("object",)), imgnoobj=(("agentview",), ("object",)))[setting]; data = Data("lift", cams=cams, drop=drop); set_seed(seed); rng = np.random.default_rng(seed); tr = trainer(data); first = copy.deepcopy(tr.critics.state_dict())
CURVE = [1, 2, 40] if os.environ.get("ARM_QUICK") else [10, 20, 40, 80, 160, 320] if setting == "state" else [40]; loss, bc, e = [], {}, 0
for c in CURVE: loss += fit_bc(tr, data, rng, c - e); e = c; bc[c] = {k: copy.deepcopy(getattr(tr, k).state_dict()) for k in ("bc_encoder", "bc_policy")}; log("cloning", c, "epochs, loss", round(loss[-1], 5))
torch.save(bc, f"{W}/pol/{tag}_bc.pt"); acts, kws, info = {}, {}, dict(loss=loss)
frozen = lambda net: copy.deepcopy(net).requires_grad_(False).eval()


def cloned(c):
    tr.bc_encoder.load_state_dict(bc[c]["bc_encoder"]); tr.bc_policy.load_state_dict(bc[c]["bc_policy"]); E, F_ = frozen(tr.bc_encoder), frozen(tr.bc_policy); return lambda im, x: F_(E(im, x))


for c in CURVE: acts[f"bc{c}"] = cloned(c)
ADAPT = dict(state=("rec", "rec-", "rec0", "mid", "mid-", "far", "far-"), image=("rec", "rec-"), noobj=(), imgnoobj=())[setting]
KW = dict(rec=(dict(), 10), mid=(dict(lambda_bc=2.0, actor_lr=1e-4, actor_update_freq=1), 20), far=(dict(lambda_bc=0.2, actor_lr=1e-4, actor_update_freq=1), 20))
if ADAPT:
    cloned(40); base = {k: copy.deepcopy(getattr(tr, k).state_dict()) for k in ("bc_encoder", "bc_policy")}
    for v in ADAPT:
        kw, ep = KW[v[:3]]; ep = 1 if os.environ.get("ARM_QUICK") else ep; q = trainer(data, **kw); q.critics.load_state_dict(first); [getattr(q, k).load_state_dict(s) for k, s in base.items()]; q.initialize_rl_from_bc(); code = codes(q, data); L = adapt(q, data, np.random.default_rng(1000 + seed), ep, sign={"-": -1.0, "0": 0.0}.get(v[3:], 1.0), code=code)
        z, _, b = code; a = q.actor(z).detach(); A = b.clone().requires_grad_(True); Q = q.critics(z, A); g = torch.autograd.grad(Q.mean(0).sum(), A)[0]; h = torch.autograd.grad(q.critics(z, A).std(0, unbiased=False).sum(), A)[0]; want = 7 / (2 * q.lambda_bc) * ({"-": -1.0, "0": 0.0}.get(v[3:], 1.0) * g - q.lambda_unc * h)
        with torch.no_grad(): Qa = q.critics(z, a); sd = Qa.std(0, unbiased=False); dist = (a - b).norm(dim=1); left = torch.from_numpy(data.T[data.demo] - data.t - (data.T[data.demo] - 0) * 0).float()
        first_r = torch.from_numpy(np.concatenate([np.full(k, int(np.argmax(data.r.numpy()[s:s + k] > 0))) for s, k in zip(np.cumsum(data.T) - data.T, data.T)])).float(); go = first_r - torch.from_numpy(data.t).float(); before = go >= 0
        info[v] = dict(critic_loss=[float(np.mean(L[k:k + 151])) for k in range(0, len(L), 151)], moved_mean=float(dist.mean()), moved_p95=float(dist.quantile(.95)), gradient_mean=float(g.norm(dim=1).mean()), wanted_mean=float(want.norm(dim=1).mean()), cosine_to_wanted=float((((a - b) * want).sum(1) / (dist * want.norm(dim=1) + 1e-9)).mean()), std_mean=float(sd.mean()), std_max=float(sd.max()), over_std=float((sd > .5).float().mean()), over_dist=float((dist > .5).float().mean()), q_min=float(Qa.min()), q_max=float(Qa.max()), error_to_demo_bc=float(((b - data.a) ** 2).mean()), error_to_demo_actor=float(((a - data.a) ** 2).mean()),
                       q_against_time=[[float(k), float(Q.mean(0)[(go == k)].mean()), float(0.99 ** k)] for k in range(0, 50, 5) if (go == k).any()], largest_weight_change=float(max((p - r).abs().max() for p, r in zip(q.actor.parameters(), q.bc_policy.parameters()))))
        log(v, {k: round(x, 4) for k, x in info[v].items() if isinstance(x, float)}); E, F_ = frozen(q.rl_encoder), frozen(q.actor); acts[v] = lambda im, x, E=E, F_=F_: F_(E(im, x))
        if v == "rec": critic, enc, pol = frozen(q.critics), frozen(q.bc_encoder), frozen(q.bc_policy); torch.save({k: getattr(q, k).state_dict() for k in ("bc_encoder", "bc_policy", "actor", "critics")}, f"{W}/pol/{tag}_rec.pt")
if setting == "state":
    R = np.random.default_rng(77 + seed)

    def push(way, length):
        def f(im, x):
            with torch.enable_grad():
                z = enc(im, x); a = pol(z).detach().requires_grad_(True); u = torch.autograd.grad(critic(z, a).mean(), a)[0] if way else torch.from_numpy(R.normal(size=(1, 7))).float()
            return (a.detach() + (way or 1) * length * u / (u.norm() + 1e-12)).clamp(-1, 1)
        return f
    for l in (0.1, 0.3): acts.update({f"up{l}": push(1, l), f"down{l}": push(-1, l), f"rnd{l}": push(0, l)})
P = Player(data)
if cams:                                                               # the evaluator of the project gives the pictures upside down; upright = as in the training data
    for v in list(acts): acts[v + "|upright"], acts[v + "|black"] = acts[v], acts[v]; kws[v + "|upright"], kws[v + "|black"] = dict(upright=True), dict(image="black")
    [acts.pop(k) for k in ("rec-|upright", "rec-|black", "rec|black") if k in acts]
MAIN = ("bc40", "rec", "rec-", "rec0"); out = evaluate(P, acts, starts("lift", n), kws, log, {k: n // 2 for k in acts if k not in MAIN}); json.dump(dict(setting=setting, seed=seed, starts=n, info=info, play=out), open(f"{H}/out/a2/{tag}.json", "w")); log("DONE", {k: float(np.mean(v["success"])) for k, v in out.items()})
