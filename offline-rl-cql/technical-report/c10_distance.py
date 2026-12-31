#!/usr/bin/env python3
"""C10: how far is the state that the library joins to an action from the state in which the action was taken? For every episode: root mean square over the 17 (11) numbers of the state and over the steps, every number in units of its standard deviation.
Two random states of the data have the distance 1.41 (the square root of two).   -> out/c10_distance.json"""
from offline import *
out = {}
for e in ("walker2d", "hopper"):
    E = episodes(e); O = np.concatenate([x["o"] for x in E]); sd = O.std(0); T = [len(x["a"]) for x in E]; row = np.concatenate([[0], np.cumsum(T)]); D = np.array([np.sqrt((((O[row[i]:row[i] + T[i]] - x["o"][:T[i]]) / sd) ** 2).mean()) for i, x in enumerate(E)])
    p = np.random.default_rng(0).permutation(len(O)); out[e] = dict(every_episode=[round(float(v), 3) for v in D], median_from_episode_20=round(float(np.median(D[20:])), 3), random_pairs=round(float(np.sqrt((((O[p] - O) / sd) ** 2).mean())), 3))
    print(e, {k: v for k, v in out[e].items() if k != "every_episode"}, "episodes 0, 1, 5, 10, 20:", [out[e]["every_episode"][i] for i in (0, 1, 5, 10, 20)])
json.dump(out, open(f"{H}/out/c10_distance.json", "w"))
