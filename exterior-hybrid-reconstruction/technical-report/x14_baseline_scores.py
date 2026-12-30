#!/usr/bin/env python3
"""X14: the classical baseline with three focal lengths and three seeds (X13), scored like X5 and compared with the network and the hybrid. Writes out/x14_baseline.json.
Values are means over the three seeds. Differences: 95% interval from drawing whole scenes (all their sets together), 20,000 times."""
from exlib import *
W = ("default", "network", "known"); TH = (1, 5); rows = []
for n in SCENES:
    f = f"{H}/out/x13_{n}.json"
    if not os.path.exists(f): print("missing", n); continue
    S = Scene(n); X = json.load(open(f)); P = {r["set"]: r for r in json.load(open(f"{H}/out/x5_poses.json")) if r["scene"] == n}
    for tag, x in X.items():
        ix = np.array(x["images"]); m = len(ix); names = [S.names[i] for i in ix]; r = dict(scene=n, set=tag, link=P[tag]["link"], photos=m, groups=P[tag]["used_groups"], net={str(a): P[tag]["network"]["solved"][str(a)] for a in TH}, hyb={str(a): P[tag]["hybrid"]["solved"][str(a)] for a in TH}, old={str(a): P[tag]["classical"]["solved"][str(a)] for a in TH}, old_registered=P[tag]["registered"])
        for k in W:
            s, reg = {str(a): [] for a in TH}, []
            for run in x[k]:
                R, t, ok = np.tile(np.eye(3), (m, 1, 1)), np.zeros((m, 3)), np.zeros(m, bool)
                for q in run: i = names.index(q["name"]); R[i], t[i], ok[i] = np.array(q["R"]), np.array(q["t"]), True
                w = pair_errors(R, t, S.R[ix], S.t[ix], ok).max(1); reg.append(int(ok.sum())); [s[str(a)].append(float((w <= a).mean())) for a in TH]
            r[k] = dict(solved={a: float(np.mean(v)) for a, v in s.items()}, runs=s, registered=reg)
        rows.append(r)
out = dict(rows=rows); BIN = ["s0", "s1", "s2", "s3", "s4", "c12"]; val = lambda r, k, a: (r["net"] if k == "net" else r["hyb"] if k == "hyb" else r["old"] if k == "old" else r[k]["solved"])[a]
for a in ("1", "5"):
    print(f"pairs right within {a} degrees, percent"); out[f"table_{a}"] = {}
    for b in BIN + ["six"]:
        q = [r for r in rows if (r["set"] == b if b != "six" else r["set"][0] == "s")]
        if q: v = {k: 100 * float(np.mean([val(r, k, a) for r in q])) for k in ("old",) + W + ("net", "hyb")}; out[f"table_{a}"][b] = dict(sets=len(q), link=float(np.mean([r["link"] for r in q])), **v); print(f"  {b:4s} {len(q):3d} sets " + " ".join(f"{k} {x:5.1f}" for k, x in v.items()))
six = [r for r in rows if r["set"][0] == "s"]; out["empty"] = {k: float(np.mean([[reg == 0 for reg in r[k]["registered"]] for r in six]) * len(six)) for k in W}; out["all_six"] = {k: float(np.mean([[reg == 6 for reg in r[k]["registered"]] for r in six]) * len(six)) for k in W}; out["empty"]["old"] = sum(r["old_registered"] == 0 for r in six); print("sets without any photo (mean of the seeds)", out["empty"], "| all six placed", out["all_six"], "of", len(six))
out["rescued"] = {}                                                      # sets in which the classical method places no photo with any seed: does the hybrid refine a group there?
for k in W: q = [r for r in six if max(r[k]["registered"]) == 0]; out["rescued"][k] = dict(empty=len(q), group=sum(bool(r["groups"]) for r in q), three=sum(max(r["groups"], default=0) >= 3 for r in q), hybrid_1=100 * float(np.mean([r["hyb"]["1"] for r in q])), hybrid_5=100 * float(np.mean([r["hyb"]["5"] for r in q]))); print("nothing placed with any seed,", k, out["rescued"][k])
c12 = [r for r in rows if r["set"] == "c12"]; out["c12_registered"] = {k: float(np.mean([np.mean(r[k]["registered"]) / r["photos"] for r in c12])) for k in W}; print("share of photos placed in the sets of twelve", out["c12_registered"])
rng = np.random.default_rng(0); sc = sorted({r["scene"] for r in six}); pick = rng.integers(0, len(sc), (20000, len(sc))); out["gain"] = {}
for a in ("1", "5"):
    for x, y in (("hyb", "default"), ("hyb", "network"), ("hyb", "known"), ("hyb", "net"), ("known", "net"), ("network", "default"), ("known", "network")):
        D = [np.array([val(r, x, a) - val(r, y, a) for r in six if r["scene"] == s]) for s in sc]; u, c = np.array([d.sum() for d in D]), np.array([len(d) for d in D]); B = 100 * u[pick].sum(1) / c[pick].sum(1); g = dict(points=float(100 * u.sum() / c.sum()), low=float(np.percentile(B, 2.5)), high=float(np.percentile(B, 97.5))); out["gain"][f"{x} - {y} @{a}"] = g; print(f"within {a}: {x:7s} - {y:7s} {g['points']:+5.1f} [{g['low']:+.1f}, {g['high']:+.1f}]")
print("spread of the three seeds, sets of six, within 1 degree:", {k: [round(100 * float(np.mean([r[k]["runs"]["1"][s] for r in six])), 1) for s in range(3)] for k in W})
json.dump(out, open(f"{H}/out/x14_baseline.json", "w"), indent=1)
