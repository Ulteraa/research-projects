#!/usr/bin/env python3
"""A12: how far does the hand leave the path of the cloned policy? Usage: a12_paths.py <seed> [starts]  -> out/a12/paths_<seed>.json      (needs the policies of a2_seed.py state <seed> and a9b_split.py <seed>)
Added on 2026-12-30 for the drawings of the report; no new claim about the success rests on it. Every policy starts from the starts of a2_seed.py. At every step the place and the orientation of the hand are compared with those of the cloned policy at the same time.
  rnd     cloned action + a step of 0.1 in a new random direction at every time step      const   the same with one direction for a whole episode (directions of a6_after.py)
  up      cloned action + a step of 0.1 along the gradient of the recorded critic         rec, rec160   adapted actor after 10 and 160 epochs
Compared are the first 34 steps, in which no episode has ended. Check: the results of the policies that were tested before must agree with the stored ones."""
from scale import *
seed = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 100; T = 34; t0 = time.time(); log = lambda *a: print(f"[paths {seed} {round(time.time() - t0)}s]", *a, flush=True); os.makedirs(f"{H}/out/a12", exist_ok=True)
data = inputs("lift"); net = stored(data, f"state_{seed}_rec"); late = copy.deepcopy(net["actor"]); late.load_state_dict(torch.load(f"{W}/pol/state_{seed}_rec160.pt", weights_only=True)); enc, pol = net["bc_encoder"], net["bc_policy"]; R, C = np.random.default_rng(277 + seed), np.random.default_rng(177 + seed); cur = {}
unit = lambda v: v / (v.norm() + 1e-12); rand = lambda r, **k: unit(torch.from_numpy(r.normal(**k)).float())


def up(im, x): z = enc(im, x); a = pol(z); return (a + 0.1 * unit(gradient(net, z, a)[1])).clamp(-1, 1)


acts = dict(clone=lambda im, x: pol(enc(im, x)), rnd=lambda im, x: (pol(enc(im, x)) + 0.1 * rand(R, size=(1, 7))).clamp(-1, 1), const=lambda im, x: (pol(enc(im, x)) + 0.1 * cur["u"]).clamp(-1, 1), up=up, rec=lambda im, x: net["actor"](enc(im, x)), rec160=lambda im, x: late(enc(im, x)))
P = Player(data); far, turn, won = ({k: [] for k in acts} for _ in range(3))
for k in starts("lift", n):
    cur["u"] = rand(C, size=7); home = None
    for a, f in acts.items():
        p, q = [], []; s, _ = P.play(f, k, watch=lambda t, im, x, u, o: (p.append(np.array(o["robot0_eef_pos"])), q.append(np.array(o["robot0_eef_quat"])))); p, q = np.array(p[:T + 1]), np.array(q[:T + 1]); home = home or (p, q); m = min(len(p), len(home[0])); won[a].append(int(s)); d = np.full(T + 1, np.nan); w = d.copy()
        d[:m] = np.linalg.norm(p[:m] - home[0][:m], axis=1); w[:m] = np.degrees(2 * np.arccos(np.clip(np.abs((q[:m] * home[1][:m]).sum(1)), 0, 1))); far[a].append(d); turn[a].append(w)
old = [json.load(open(f"{H}/out/{f}_{seed}.json"))["play"] for f in ("a2/state", "a6/direction", "a9/critic")]; look = dict(clone=old[0]["bc40"], const=old[1]["const0.1"], up=old[0]["up0.1"], rec=old[0]["rec"], rec160=old[2]["rec160"]); same = {k: int(sum(a == b for a, b in zip(won[k], v["success"]))) for k, v in look.items()}
q = lambda v: dict(mean=np.nanmean(v, 0).round(5).tolist(), low=np.nanquantile(v, 0.25, axis=0).round(5).tolist(), high=np.nanquantile(v, 0.75, axis=0).round(5).tolist())
json.dump(dict(seed=seed, starts=n, success={k: float(np.mean(v)) for k, v in won.items()}, equal_to_the_stored_results=same, distance_m={k: q(v) for k, v in far.items()}, angle_deg={k: q(v) for k, v in turn.items()}), open(f"{H}/out/a12/paths_{seed}.json", "w"))
log("success", {k: float(np.mean(v)) for k, v in won.items()}, "equal results of", n, same, "| distance after 30 steps (cm)", {k: round(100 * float(np.nanmean(v, 0)[30]), 2) for k, v in far.items()}, "| angle (deg)", {k: round(float(np.nanmean(v, 0)[30]), 2) for k, v in turn.items()}); sys.stdout.flush(); os._exit(0)
