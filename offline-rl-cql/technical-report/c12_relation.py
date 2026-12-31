#!/usr/bin/env python3
"""C12: are state and action really independent in the pairs of the library? Usage: c12_relation.py <folder with the stored policies of offline.py>  -> out/c12_relation.json
  periodic  correlation of a recorded action with the one k steps later (mean over the joints). Walking is periodic, so it comes back after one stride
  change    change of the action within one step, recorded and cloned, as a share of the variance of the actions (all episodes)
  trees     share of the variance of the action that boosted trees explain from the state. An eighth of the episodes, spread over the whole file, is kept for the test. "own" uses only the rows of the library that hold a state of the same episode
  groups    the same share with a regression on the numbers of the state and their squares, for these rows in groups of episodes; the distance between state and action is the number of the episode
  clones    the clones that were trained with the pairs of the library: how much their output varies, and the unexplained share on the held-out episodes of offline.py (the last 5% of the file) and on the pairs of all episodes"""
from offline import *
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(7); out = {}; POL = sys.argv[1]


def act(p, x):
    x = ((x - p["mu"]) / p["sd"]).astype(np.float32)
    for i in range(3): x = x @ p[f"w{i}"].T + p[f"b{i}"]; x = np.maximum(x, 0) if i < 2 else x
    return (np.tanh(x) + 1) / 2 * (p["hi"] - p["lo"]) + p["lo"]


for name in ("walker2d", "hopper"):
    E = episodes(name); o = out[name] = {}; T = np.array([len(e["a"]) for e in E]); n = np.repeat(np.arange(len(E)), T); O = np.concatenate([e["o"] for e in E]).astype(float); A = np.concatenate([e["a"] for e in E]).astype(float); row = np.arange(len(A))
    own = row >= np.repeat(np.cumsum(T + 1) - (T + 1), T); wrong, right = O[row], O[row + n]; m, v = A.mean(0), A.var(0)
    L = [e["a"].astype(float) - m for e in E if len(e["a"]) > 700]; C = {k: float((sum((a[k:] * a[:-k]).sum(0) for a in L) / sum(len(a) - k for a in L) / v).mean()) for k in range(1, 201)}; first = max(range(50, 121), key=C.get)
    o["periodic"] = dict(correlation={k: C[k] for k in (1, 2, 5, 10, 20, 30, 40, 50, first, 100, 200)}, one_stride=first, after_one_stride=C[first])
    p = np.load(f"{POL}/{name}_bc_right_0_30000.npz"); d = lambda q: float((np.concatenate([np.diff(x, axis=0) for x in q]) ** 2).mean(0).sum() / v.sum()); o["change"] = dict(recorded=d([e["a"].astype(float) for e in E]), clone=d([act(p, e["o"][:-1]) for e in E]))
    test = np.zeros(len(E), bool); test[rng.permutation(len(E))[:len(E) // 8]] = True; tr, te = np.flatnonzero(~test[n]), np.flatnonzero(test[n])
    def trees(X, mask):
        a, b = tr[mask[tr]], te[mask[te]]; a, b = rng.choice(a, min(150000, len(a)), replace=False), rng.choice(b, min(60000, len(b)), replace=False)
        r = sum(((A[b, j] - HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=31, early_stopping=True, random_state=0).fit(X[a], A[a, j]).predict(X[b])) ** 2).mean() for j in range(A.shape[1])); return float(1 - r / ((A[b] - A[a].mean(0)) ** 2).mean(0).sum())
    every = np.ones(len(A), bool); o["trees"] = dict(right=trees(right, every), library=trees(wrong, every), own=trees(wrong, own), rows_own=float(own.mean()))
    def line(X, a, b): mu, sd = X[a].mean(0), X[a].std(0) + 1e-9; Z = lambda i: np.c_[np.ones(len(i)), (X[i] - mu) / sd, ((X[i] - mu) / sd) ** 2]; w = np.linalg.lstsq(Z(a), A[a], rcond=None)[0]; return float(1 - ((A[b] - Z(b) @ w) ** 2).sum() / ((A[b] - A[a].mean(0)) ** 2).sum())
    o["groups"] = {}
    for lo, hi in ((1, 20), (21, 50), (51, 100), (101, 200), (201, 400), (401, 900)): M = own & (n >= lo) & (n <= hi); o["groups"][f"{lo}-{hi}"] = line(wrong, tr[M[tr]], te[M[te]])
    un = lambda y, a: float(((a - y) ** 2).sum() / ((a - a.mean(0)) ** 2).sum()); last = np.flatnonzero(n >= .95 * len(E)); q = rng.choice(len(A), 200000, replace=False); o["clones"] = []
    for s in (0, 1, 2): p = np.load(f"{POL}/{name}_bc_library_{s}_30000.npz"); y = act(p, right[q]); o["clones"].append(dict(output_variance=float(y.var(0).sum() / v.sum()), unexplained_last=un(act(p, wrong[last]), A[last]), unexplained_all=un(act(p, wrong[q]), A[q]), correlation_with_the_right_action=float(((y - y.mean(0)) * (A[q] - m)).mean(0).sum() / np.sqrt(y.var(0).sum() * v.sum()))))
    print(name, json.dumps(o, indent=1), flush=True)
json.dump(out, open(f"{H}/out/c12_relation.json", "w"), indent=1)
