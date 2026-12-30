#!/usr/bin/env python3
"""C9: the smallest penalty that CQL can reach. With 3n sampled actions (n random ones, n of the policy at each of two states) and many samples, the penalty is log(3n) + H(a|x) + KL, with H the differential entropy of the recorded action given the state
in the data. Here: H(a) of the recorded actions (all states mixed), and an upper estimate of H(a|x) for the right pairs, the entropy of what a cloned policy leaves over. Entropies with the nearest-neighbour estimator of Kozachenko and Leonenko (k = 5),
actions scaled to [-1, 1] as in the library. A Gaussian test with a known entropy comes first.   Usage: c9_penalty.py <folder with saved policies>   -> out/c9_penalty.json"""
import sys
from offline import *
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln


def entropy(x, k=5, m=60000, seed=0):
    """Nearest-neighbour estimate in nats."""
    x = np.asarray(x, float); x = x[np.random.default_rng(seed).permutation(len(x))[:m]]; n, d = x.shape; r = cKDTree(x).query(x, k + 1)[0][:, -1]; zero = float((r == 0).mean()); r = r[r > 0]
    return float(digamma(n) - digamma(k) + d / 2 * math.log(math.pi) - gammaln(d / 2 + 1) + d * np.log(r).mean()), zero


g = np.random.default_rng(1); s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]); t = entropy(g.standard_normal((60000, 6)) * s)[0]; true = float(0.5 * np.log(2 * math.pi * math.e * s ** 2).sum()); print(f"test with a Gaussian: {t:.3f}, exact {true:.3f}"); out = dict(gaussian_test=dict(estimate=t, exact=true))
for e in ("walker2d", "hopper"):
    D = Data(episodes(e), "right"); o, a = D.held[0].numpy(), D.held[1].numpy(); p = np.load(f"{sys.argv[1]}/{e}_bc_right_0_30000.npz"); x = o.astype(np.float32); L = sum(k.startswith("w") for k in p.files)
    for i in range(L): x = x @ p[f"w{i}"].T + p[f"b{i}"]; x = np.maximum(x, 0) if i < L - 1 else x
    b = np.tanh(x[:, :D.da]); h, z = entropy(a); R, _ = entropy(a - b); d = D.da; n = 20
    out[e] = dict(entropy_of_the_actions=h, rows_with_five_equal_actions=z, entropy_left_by_the_clone=R, unexplained=float(((a - b) ** 2).sum() / ((a - a.mean(0)) ** 2).sum()), uniform=d * math.log(2), smallest_penalty=dict(library=math.log(3 * n) + h, right=math.log(3 * n) + R, constant_critic=math.log(3 * n) + d * math.log(2)))
    print(e, json.dumps(out[e]))
json.dump(out, open(f"{H}/out/c9_penalty.json", "w"), indent=1)
