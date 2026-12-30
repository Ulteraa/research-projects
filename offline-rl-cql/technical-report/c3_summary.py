#!/usr/bin/env python3
"""C3: summary of all training runs. "Late" return = mean of all tests in the last quarter of the training (never the best test). The table uses only the runs of full length. Usage: c3_summary.py   -> out/c3_summary.json and ../tables/main.tex
Also: how fast the actions change (correlation of an action with the one k steps later)."""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = {}
for f in sorted(glob.glob(f"{H}/out/runs/*.json")):
    d = json.load(open(f)); n = d["steps"]; T = [(h["step"], float(np.mean(h["returns"])), float(np.mean(h["lengths"])), h["held_unexplained"]) for h in d["history"] if "returns" in h]; T = [(n * (i + 1) // len(T), *t[1:]) for i, t in enumerate(T)]; late = [t for t in T if t[0] > 0.75 * n]          # equally spaced tests; the log holds each one in the last line before it
    k = "|".join([d["env"], d["algo"] + "".join(f"-{a}{b}" for a, b in d["options"].items()), d["mode"]]); R.setdefault(k, []).append(dict(seed=d["seed"], updates=n, late=float(np.mean([t[1] for t in late])), length=float(np.mean([t[2] for t in late])), best=max(t[1] for t in T), unexplained=T[-1][3], tests=[(t[0], round(t[1], 1)) for t in T], minutes=d["seconds"] / 60))
A = {}
try:
    from offline import episodes
    for e in ("walker2d", "hopper"):
        E = [q["a"] for q in episodes(e) if len(q["a"]) > 200][::10]; m = np.concatenate(E).mean(0); v = np.mean([((a - m) ** 2).mean(0) for a in E], 0); A[e] = {k: float(np.mean(np.mean([((a[k:] - m) * (a[:len(a) - k] - m)).mean(0) for a in E], 0) / v)) for k in (1, 2, 3, 5, 10, 20)}
except Exception as x: print("no data for the actions:", x)
json.dump(dict(runs=R, action_correlation=A), open(f"{H}/out/c3_summary.json", "w"), indent=1); print("correlation of the action with the one k steps later", A)
for k, v in R.items(): print(f"{k:34s}", "late", [round(x["late"]) for x in v], "best", [round(x["best"]) for x in v], "unexplained", [round(x["unexplained"], 3) for x in v], "min", [round(x["minutes"]) for x in v])
N = {"bc": "cloning", "td3bc": "TD3+BC", "iql": "IQL", "cql-n20-sub64": "CQL, adapted weight", "cql-n20-sub64-weight10-alr0": "CQL, fixed weight"}; os.makedirs(f"{H}/../tables", exist_ok=True); rows = []
for a in N:
    c = []
    for e in ("walker2d", "hopper"):
        for m in ("right", "library"):
            q = R.get(f"{e}|{a}|{m}", []); v = [x["late"] for x in q if x["updates"] == max(y["updates"] for y in q)]; w = f"{np.mean(v):,.0f}" if v else "--"; c.append(f"${w}$" if w[0] == "-" and v else w)
    if any(x != "--" for x in c): rows.append(" & ".join([N[a]] + c) + r"\\")
open(f"{H}/../tables/main.tex", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
