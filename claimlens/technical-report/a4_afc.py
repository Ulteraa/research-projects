#!/usr/bin/env python3
"""A4: test of the proposition "two alternatives are easier than yes or no" on the re-test. For every claim with its own figure the evidence is log p(SUPPORT) - log p(CONTRADICT) of the direct answer.
Compared: balanced accuracy of the single judge (threshold 0), best balanced accuracy over all thresholds, the area under the ROC curve over all claims (predicts the choice between two claims drawn independently), and the observed choice inside the pairs.
Usage: a4_afc.py <test_set.jsonl> <2B|4B|8B ...>   -> out/a4_afc.json"""
import importlib.util, sys, os, json
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); data, tags = sys.argv[1], sys.argv[2:]; R = {}
for tag in tags:
    sys.argv = ["b2_analyse.py", data, tag]; s = importlib.util.spec_from_file_location("b2", f"{H}/b2_analyse.py"); m = importlib.util.module_from_spec(s); m.__name__ = "b2"
    src = open(f"{H}/b2_analyse.py").read(); cut = src.index("def units("); ns = dict(__name__="b2", __file__=f"{H}/b2_analyse.py"); exec(compile(src[:cut], "b2", "exec"), ns); D = ns["load"]("full"); T = ns["table"](D, "full") if D else None
    if T is None: print(tag, "not complete"); continue
    e = np.array([[np.log(r["own", "S"][k, 0]) - np.log(r["own", "S"][k, 1]) for k in (0, 1)] for r in T]); t, f = e[:, 0], e[:, 1]; bal = lambda c: (np.mean(t > c) + np.mean(f <= c)) / 2; auc = np.mean((t[:, None] > f[None]) + 0.5 * (t[:, None] == f[None])); obs = np.mean((t > f) + 0.5 * (t == f)); paper = np.array([r["paper"] for r in T]); P = np.unique(paper); rng = np.random.default_rng(0); B = []
    for _ in range(2000): k = np.concatenate([np.flatnonzero(paper == p) for p in rng.choice(P, len(P))]); a, b = t[k], f[k]; B.append((np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])), np.mean((a > b) + 0.5 * (a == b))))
    B = np.array(B); q = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    R[tag] = dict(single_threshold0=float(bal(0)), single_best_threshold=float(max(bal(c) for c in np.concatenate([t, f]))), auc_all=float(auc), pair_choice=float(obs), pair_minus_auc=float(obs - auc), auc95=q(B[:, 0]), pair95=q(B[:, 1]), pair_minus_auc95=q(B[:, 1] - B[:, 0]), correlation=float(np.corrcoef(t, f)[0, 1])); print(tag, R[tag])
json.dump(R, open(f"{H}/out/a4_afc.json", "w"), indent=1)
