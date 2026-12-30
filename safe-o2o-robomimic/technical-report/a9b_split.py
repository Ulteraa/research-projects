#!/usr/bin/env python3
"""A9b: which part of the small step does the harm? (plan: out/plan_after.txt, A4). Usage: a9b_split.py <seed> [starts]  -> out/a9b/split_<seed>.json      (needs the policies of a2_seed.py state <seed>)
The training of a9_critic.py is repeated (same first weights, same order of the data). Then only a part of the change of the adapted actor (160 epochs) is added to the cloned action: its three rotations (rot160), or the other four numbers (rest160).
Check of the test itself: the cloned policy and the complete adapted actor play the first 25 starts again and must give the stored results."""
from arm import *
seed = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 100; t0 = time.time(); log = lambda *a: print(f"[split {seed} {round(time.time() - t0)}s]", *a, flush=True); os.makedirs(f"{H}/out/a9b", exist_ok=True)
data = Data("lift", cams=()); set_seed(seed); tr = trainer(data); bc = torch.load(f"{W}/pol/state_{seed}_bc.pt", weights_only=True)[40]; [getattr(tr, k).load_state_dict(v) for k, v in bc.items()]; tr.initialize_rl_from_bc(); code = codes(tr, data)
frozen = lambda net: copy.deepcopy(net).requires_grad_(False).eval(); keep, info = {}, {}; ROT = torch.tensor([0, 0, 0, 1, 1, 1, 0.0]); early = torch.from_numpy(data.t < 20)


def watch(e, tr, z, b):
    if e not in (10, 40, 160): return
    with torch.no_grad(): d = tr.actor(z) - b
    s = (d ** 2).mean(0); info[e] = dict(moved=float(d.norm(dim=1).mean()), mean_change=d.mean(0).tolist(), share=(s / s.sum()).tolist(), share_rotation=float(s[3:6].sum() / s.sum()), length_of_mean_change=float(d.mean(0).norm()), p95=float(d.norm(dim=1).quantile(.95)))
    keep[e] = frozen(tr.actor); log(e, "mean step %.4f, share of the rotation %.2f, mean change" % (info[e]["moved"], info[e]["share_rotation"]), np.round(info[e]["mean_change"], 4).tolist())


adapt(tr, data, np.random.default_rng(1000 + seed), 160, code=code, watch=watch); old = json.load(open(f"{H}/out/a9/values_{seed}.json"))["info"]
for e in (10, 40, 160): info[e]["difference_to_a9"] = abs(info[e]["moved"] - old[str(e)]["moved"])
log("difference of the mean step to a9:", [info[e]["difference_to_a9"] for e in (10, 40, 160)]); enc, pol, act = frozen(tr.bc_encoder), frozen(tr.bc_policy), keep[160]; torch.save(act.state_dict(), f"{W}/pol/state_{seed}_rec160.pt")


def part(mask):
    def f(im, x): z = enc(im, x); b = pol(z); return b + mask * (act(z) - b)
    return f


acts = dict(rot160=part(ROT), rest160=part(1 - ROT), bc40=lambda im, x: pol(enc(im, x)), rec160=lambda im, x: act(enc(im, x))); out = evaluate(Player(data), acts, starts("lift", n), log=log, limit=dict(bc40=25, rec160=25))
same = {k: int(sum(a == b for a, b in zip(out[k]["success"], json.load(open(f))["play"][k]["success"]))) for k, f in (("bc40", f"{H}/out/a2/state_{seed}.json"), ("rec160", f"{H}/out/a9/critic_{seed}.json")) if os.path.exists(f)}
json.dump(dict(seed=seed, starts=n, info=info, play=out, same_result=same), open(f"{H}/out/a9b/split_{seed}.json", "w")); log("DONE", {k: float(np.mean(v["success"])) for k, v in out.items()}, "equal results of 25:", same)
