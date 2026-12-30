#!/usr/bin/env python3
"""C7: numbers for the theory part of the report. Usage: c7_checks.py <folder with the stored policies of offline.py (POL)>  -> out/c7_checks.json
  reward   held-out share of the variance of the reward that a small regression explains from the action alone, from the state alone and from both, for the right pairs and those of the library; the action alone also with boosted trees
  shift    how much the right answer of the policy changes within one step: 2 (1 - correlation) of the recorded actions (contains their noise), and the change of the cloned policy (without the noise), both as a share of the variance of the actions
  rows     where the states of the library come from: the same episode (at a fixed distance, the number of the episode) or an earlier one
  weights  what the weights of IQL prefer: the mean action if every action is weighted with exp(3 x advantage) (at most 100), where the advantage is what the action alone tells about the reward
  constant_actions   return of a policy that always gives the same action: the mean action, the weighted mean action, and the mean output of the IQL policy that was trained with the pairs of the library"""
from offline import *
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0); out = {}; POL = sys.argv[1]


def fit(X, Y, tr, te):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = lambda i: np.c_[(X[i] - mu) / sd, ((X[i] - mu) / sd) ** 2, np.ones(len(i))]; A = Z(tr); m = Y[tr].mean(0); w = np.linalg.solve(A.T @ A + 1e-5 * len(tr) * np.eye(A.shape[1]), A.T @ (Y[tr] - m)); r = Y[te] - m - Z(te) @ w; return float(1 - (r ** 2).sum() / ((Y[te] - m) ** 2).sum()), Z(np.arange(len(X))) @ w


for name in ("walker2d", "hopper"):
    E = episodes(name); o = out[name] = {}; T = np.array([len(e["a"]) for e in E]); n = np.arange(len(E)); same = np.maximum(T - n, 0); o["rows"] = dict(same_episode=float(same.sum() / T.sum()), episodes_without_an_own_state=int((T <= n).sum()), episodes=len(E))
    for mode in ("right", "library"):
        S, A, R, N, D, I = pairs(E, mode); k = I >= 0.9 * len(E); tr, te = rng.choice(np.flatnonzero(~k), 150000, replace=False), rng.choice(np.flatnonzero(k), 40000, replace=False); y = R[:, None]; a, fa = fit(A, y, tr, te); s, _ = fit(S, y, tr, te); b, _ = fit(np.c_[S, A], y, tr, te); o[mode] = dict(reward_sd=float(R.std()), from_action=a, from_state=s, from_both=b)
        if mode == "right": h = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=63, random_state=0).fit(A[tr], R[tr]); o["reward_from_action_trees"] = float(h.score(A[te], R[te])); adv = h.predict(A) - R.mean()
        if mode == "library": w = np.minimum(np.exp(3 * (h.predict(A) - R.mean())), 100); lo, hi = A.min(0), A.max(0); z = (A - lo) / (hi - lo) * 2 - 1; o["weights"] = dict(mean=float(w.mean()), sd=float(w.std()), mean_action=A.mean(0).tolist(), weighted_mean_action=((w[:, None] * A).sum(0) / w.sum()).tolist(), scaled_mean_square=float((z ** 2).mean()), scaled_variance=float(z.var(0).mean()))
    v = np.concatenate([e["a"] for e in E]).var(0); p = np.load(f"{POL}/{name}_bc_right_0_30000.npz")
    def act(x):
        L = [(p[f"w{i}"], p[f"b{i}"]) for i in range(3)]; x = ((x - p["mu"]) / p["sd"]).astype(np.float32)
        for i, (w, b) in enumerate(L): x = x @ w.T + b; x = np.maximum(x, 0) if i < 2 else x
        return (np.tanh(x) + 1) / 2 * (p["hi"] - p["lo"]) + p["lo"]
    J = rng.choice(len(E), 200, replace=False); d1 = np.concatenate([np.diff(E[j]["a"], axis=0) for j in J]); m = [act(E[j]["o"][:-1]) for j in J]; d2 = np.concatenate([np.diff(q, axis=0) for q in m]); mean_part = np.concatenate([q for q in m]); aa = np.concatenate([E[j]["a"] for j in J])
    o["shift"] = dict(recorded_each=((d1 ** 2).mean(0) / v).tolist(), recorded_mean=float(((d1 ** 2).mean(0) / v).mean()), recorded_total=float((d1 ** 2).mean(0).sum() / v.sum()), clone_total=float((d2 ** 2).mean(0).sum() / v.sum()), clone_unexplained=float(((aa - mean_part) ** 2).mean(0).sum() / v.sum()))
    p = np.load(f"{POL}/{name}_iql_library_0_30000.npz"); X = np.concatenate([E[j]["o"][:-1] for j in J]); y = act(X); mid = y.mean(0); o["iql_library_policy"] = dict(mean_action=mid.tolist(), variance_over_states=float(y.var(0).sum() / v.sum())); o["constant_actions"] = {}
    for k, u in (("mean action", o["weights"]["mean_action"]), ("mean action, weighted with the reward", o["weights"]["weighted_mean_action"]), ("mean output of IQL with the pairs of the library", mid)): q = np.clip(np.array(u), -1, 1); R_, L_ = rollout(lambda s, q=q: q, name, 100, 7000); o["constant_actions"][k] = dict(ret=float(np.mean(R_)), sd=float(np.std(R_)), length=float(np.mean(L_)))
    print(name, json.dumps(o, indent=1), flush=True)
json.dump(out, open(f"{H}/out/c7_checks.json", "w"), indent=1)
