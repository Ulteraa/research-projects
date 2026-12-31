#!/usr/bin/env python3
"""A13: the networks that the project itself stored (plan: out/plan_after.txt, A5).
Usage: a13_stored.py play <can|lift> <bc|actor> <evaluator|upright|black> <first> <last>      -> out/a13/<task>_<policy>_<pictures>_<first>.json
       a13_stored.py values <stored policy of a4> <epochs>                                    -> out/a13/values_<policy>.json
can.pt is the recorded run on Can with two cameras; lift.pt is an earlier version of the project on Lift (weaker tie, trainable encoder). Both lie in ARM_SCALE.
play: the starts of the other tests (number 0 is start 1000), Lift 100 steps, Can 400 steps; the success within 150 steps is read from the number of steps. At every fifth step also: distance between the actor and the clone, disagreement of the critics, gradient at the cloned action. With upright pictures also the value that the critics give to every played action.
values: a cloned policy without a camera (a4_can.py) plays the starts of Can that it solves; the recorded critic gives the value of every played action, with upright pictures."""
import numpy.core.multiarray as ma
from scale import *
torch.serialization.add_safe_globals([ma._reconstruct, np.ndarray, np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]); os.makedirs(f"{H}/out/a13", exist_ok=True); LIMIT = dict(lift=100, can=400)


def project(task):
    """The stored networks of the project, in its own classes."""
    data = Scale(task, cams=ENV[task][1]); c = torch.load(f"{os.environ['ARM_SCALE']}/{task}.pt", map_location="cpu", weights_only=True); n = nets(data, c["args"]["num_critics"])
    for k in ("bc_encoder", "bc_policy", "rl_encoder", "actor", "critics"): n[k].load_state_dict(c[k])
    return data, {k: v.requires_grad_(False).eval() for k, v in n.items()}, c["args"]


class Player13(Player):
    def look(s, o, upright=False, image="camera"):
        """Black pictures are not drawn first."""
        if image != "black": return super().look(o, upright, image)
        c, s.cams = s.cams, []
        try: _, x = super().look(o)
        finally: s.cams = c
        return torch.zeros(1, len(c), 3, 84, 84), x


def play(task, name, kind, first, last):
    data, net, args = project(task); P = Player13(data); t0 = time.time(); r = dict(success=[], steps=[], stage=[], moved=[], std=[], gradient=[], length=[], value=[]); kw = dict(upright=kind == "upright", image="black" if kind == "black" else "camera")
    clone = lambda im, x: net["bc_policy"](net["bc_encoder"](im, x)); actor = lambda im, x: net["actor"](net["rl_encoder"](im, x)); f = clone if name == "bc" else actor
    for k in starts(task, last)[first:]:
        best, M, V = np.zeros(4), [], []

        def watch(t, im, x, a, o):
            if kind == "upright": V.append(float(net["critics"](net["rl_encoder"](im, x), torch.as_tensor(np.asarray(a))[None]).mean()))
            if t % 5: return
            b, p, z = clone(im, x), actor(im, x), net["rl_encoder"](im, x); M.append([float((p - b).norm()), float(net["critics"](z, p).std(0, unbiased=False)), float(gradient(net, z, b)[1].norm()), float(b.norm())])
            if task == "can": np.maximum(best, P.env.staged_rewards(), out=best)
        a, n = P.play(f, k, steps=LIMIT[task], watch=watch, **kw); r["success"].append(int(a)); r["steps"].append(n); r["stage"].append(best.round(3).tolist()); r["value"].append(np.round(V, 4).tolist())
        for q, v in zip(("moved", "std", "gradient", "length"), np.round(M, 5).T.tolist()): r[q].append(v)
        if len(r["steps"]) % 10 == 0: print(f"[{task} {name} {kind} {first} {time.time() - t0:.0f}s]", len(r["steps"]), "starts", sum(r["success"]), "successes, step %.4f, disagreement %.4f" % (np.mean(sum(r["moved"], [])), np.mean(sum(r["std"], []))), flush=True)
    json.dump(dict(task=task, policy=name, pictures=kind, first=first, last=last, settings={q: args.get(q) for q in ("seed", "bc_epochs", "rl_epochs", "actor_lr", "lambda_bc", "lambda_unc", "tau", "freeze_rl_encoder")}, play=r), open(f"{H}/out/a13/{task}_{name}_{kind}_{first}.json", "w")); print("DONE", flush=True)


def values(own, epochs):
    data, net, _ = project("can"); P = Player(data); w = nets(Scale("can")); s = torch.load(f"{W}/pol/{own}_{epochs}.pt", weights_only=True); [w[k].load_state_dict(s[k]) for k in ("bc_encoder", "bc_policy")]; e, p = w["bc_encoder"].eval(), w["bc_policy"].eval(); R = []
    won = [k for k, a in zip(starts("can", 50), json.load(open(f"{H}/out/a4/{own}.json"))["play"][epochs]["success"]) if a]
    for k in won:
        V = []

        def watch(t, im, x, a, o): V.append(float(net["critics"](net["rl_encoder"](im, x), torch.as_tensor(np.asarray(a))[None]).mean()))
        ok, t = P.play(lambda im, x: p(e(None, x)), k, steps=400, upright=True, watch=watch); R.append(dict(start=k, success=int(ok), steps=t, value=np.round(V, 4).tolist())); print(own, k, ok, t, "last values", np.round(V[-20::4], 2).tolist(), flush=True)
    json.dump(dict(policy=own, epochs=epochs, episodes=R), open(f"{H}/out/a13/values_{own}_{epochs}.json", "w")); print("DONE", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1:
    m, a = sys.argv[1], sys.argv[2:]; play(a[0], a[1], a[2], int(a[3]), int(a[4])) if m == "play" else values(a[0], a[1])
