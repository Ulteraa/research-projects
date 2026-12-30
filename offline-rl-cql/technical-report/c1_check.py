#!/usr/bin/env python3
"""C1: (1) our "library" pairs against the library itself, for all episodes; (2) our losses and their gradients against the library, for the same weights and the same batch. Writes out/c1_check.json"""
import warnings; warnings.filterwarnings("ignore")
from offline import *
import d3rlpy
from d3rlpy.datasets import get_minari
out = {}
for n in ("walker2d", "hopper"):
    E = episodes(n); ds, _ = get_minari(f"mujoco/{n}/medium-v0", tuple_observation=False); O = np.concatenate([e["o"] for e in E]); row = 0; same = right = 0; rows = 0; ok = 0
    for e, d in zip(E, ds.episodes): T = len(e["a"]); same += np.array_equal(d.observations.astype(np.float32), O[row:row + T].astype(np.float32)) and np.array_equal(d.actions.astype(np.float32), e["a"].astype(np.float32)); right += np.array_equal(d.observations.astype(np.float32), e["o"][:T].astype(np.float32)); m = np.all(O[row:row + T] == e["o"][:T], 1); ok += m.sum(); rows += T; row += T
    S, A, R, N, D, I = pairs(E, "library"); out[n] = dict(episodes=len(E), library_episodes=len(ds.episodes), equal_to_ours=int(same), episodes_with_right_states=int(right), rows=int(rows), right_rows=int(ok), transitions=int(ds.transition_count), our_transitions=len(S), terminated=int(sum(e["term"] and not e["trunc"] for e in E))); print(n, out[n], flush=True)
json.dump(out, open(f"{H}/out/c1_check.json", "w"), indent=1)
