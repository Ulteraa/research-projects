#!/usr/bin/env python3
"""A2c: the tests of the policies with a camera. Usage: a2c_camera.py <image|imgnoobj> <seed> [starts]      -> out/a2/<setting>_<seed>.json
The policies were trained by a2_seed.py (settings image and imgnoobj) and stored in $ARM_WORK/pol. The computer ran out of memory during their tests, so the stored policies are tested here from the first start on. Same starts, same player.
bc40 = policy cloned for 40 epochs, rec = after the recorded adaptation (the encoder stays frozen in it). The project's evaluator gives the pictures upside down; upright = as in the training data; black = black pictures."""
import ast
from arm import *
setting, seed = sys.argv[1], int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 100; tag = f"{setting}_{seed}"; t0 = time.time(); log = lambda *a: print(f"[cam {tag} {round(time.time() - t0)}s]", *a, flush=True)
data = Data("lift", cams=("agentview",), drop=() if setting == "image" else ("object",)); set_seed(seed); tr = trainer(data); frozen = lambda net: copy.deepcopy(net).requires_grad_(False).eval()
bc = torch.load(f"{W}/pol/{tag}_bc.pt", weights_only=True)[40]; [getattr(tr, k).load_state_dict(v) for k, v in bc.items()]; enc, pol = frozen(tr.bc_encoder), frozen(tr.bc_policy); f = lambda im, x: pol(enc(im, x)); acts = {"bc40": f, "bc40|upright": f, "bc40|black": f}; kws = {"bc40|upright": dict(upright=True), "bc40|black": dict(image="black")}; info = {}
if setting == "image":
    w = torch.load(f"{W}/pol/{tag}_rec.pt", weights_only=True); same = max(float((w[k][q] - v).abs().max()) for k in ("bc_encoder", "bc_policy") for q, v in getattr(tr, k).state_dict().items()); log("largest difference between the two stored copies of the cloned policy:", same); assert same == 0
    tr.initialize_rl_from_bc(); tr.actor.load_state_dict(w["actor"]); act = frozen(tr.actor); g = lambda im, x: act(enc(im, x)); acts.update({"rec": g, "rec|upright": g}); kws["rec|upright"] = dict(upright=True)
L = f"{H}/out/logs/{tag}.txt"
for l in open(L, errors="replace") if os.path.exists(L) else []:                            # what a2_seed.py printed about the training
    q = l.split("s] ", 1)[-1]
    if l.startswith(f"[{tag} ") and q.startswith(("rec {", "rec- {")): k, v = q.split(" ", 1); info[k] = ast.literal_eval(v.strip())
out = evaluate(Player(data), acts, starts("lift", n), kws, log); json.dump(dict(setting=setting, seed=seed, starts=n, info=info, play=out), open(f"{H}/out/a2/{tag}.json", "w")); log("DONE", {k: float(np.mean(v["success"])) for k, v in out.items()})
