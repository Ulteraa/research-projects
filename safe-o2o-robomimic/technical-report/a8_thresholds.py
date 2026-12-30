#!/usr/bin/env python3
"""A8: which thresholds would let the safety filter act in one percent of the states? Distribution of the disagreement of the critics and of the step (adapted minus cloned action) over all states of the demonstrations, for the policies of the recorded recipe.
Usage: a8_thresholds.py [seed ...]   -> out/a8_thresholds.json      (needs the policies of a2_seed.py state <seed>)"""
from arm import *
import glob
seeds = [int(s) for s in sys.argv[1:]] or sorted(int(os.path.basename(f).split("_")[1]) for f in glob.glob(f"{W}/pol/state_*_rec.pt")); data = Data("lift", cams=()); out = {}
for s in seeds:
    set_seed(s); q = trainer(data); w = torch.load(f"{W}/pol/state_{s}_rec.pt", weights_only=True); [getattr(q, k).load_state_dict(w[k]) for k in ("bc_encoder", "bc_policy", "actor", "critics")]; [getattr(q, k).eval() for k in ("bc_encoder", "bc_policy", "actor", "critics")]
    with torch.no_grad(): z = q.bc_encoder(torch.zeros(data.n, 0), data.x); b, a = q.bc_policy(z), q.actor(z); sd = q.critics(z, a).std(0, unbiased=False); step = (a - b).norm(dim=1)
    p = lambda x: {k: float(x.quantile(v)) for k, v in (("median", .5), ("p95", .95), ("p99", .99), ("max", 1.0))}; out[s] = dict(states=data.n, disagreement=p(sd), step=p(step), action_length=float(b.norm(dim=1).mean())); print(s, json.dumps(out[s]), flush=True)
json.dump(out, open(f"{H}/out/a8_thresholds.json", "w"), indent=1)
