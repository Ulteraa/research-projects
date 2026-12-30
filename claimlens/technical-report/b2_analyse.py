#!/usr/bin/env python3
"""B2: analysis of the CPU re-test. Usage: b2_analyse.py <test_set.jsonl> <model tag, e.g. 2B> [dev]      (reads out/b1_*.jsonl, writes out/b2_<tag>.json)
Systems, all from the same probabilities:
  D   direct verdict, every claim alone (argmax of SUPPORT / CONTRADICT / NEUTRAL)
  Dc  the same two direct answers decoded together: exactly one of the two claims is right, or the figure does not address them (no new model call)
  B   blind probe: masked statement, two symmetric options, both orders averaged          B1  the same with one order only (one call per pair)
  P   both full statements shown, both orders averaged"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cl_lib import *
from finished import finished
data, tag = sys.argv[1:3]; dev = "dev" in sys.argv[3:]; T = [t for t in triplets(data) if (t["part"] == "dev") == dev]; T = T if dev else finished(T, tag); NB = 10000; SYS = ("D", "Dc", "B", "B1", "P")


def load(cond):
    f = f"{H}/out/b1_{tag}_{cond}{'_dev' if dev else ''}.jsonl"
    if not os.path.exists(f): return None
    # p has six digits, so a probability below 5e-7 was stored as 0. The logarithm is used if it was stored (8B, and b1c_digits.py for the pairs that would be undefined), otherwise 5e-7 (see out/b_plan_notes.txt)
    exact = lambda r: np.exp(np.array(r["lp"])) if "lp" in r else np.maximum(np.array(r["p"], float), 5e-7)
    d = {(r["id"], r["fig"], r["q"]): exact(r) for r in map(json.loads, open(f))}; g = f"{H}/out/b1c_{tag}_{cond}.jsonl"; d.update({(r["id"], r["fig"], r["q"]): exact(r) for r in map(json.loads, open(g))} if os.path.exists(g) and not dev else {}); d["mass"] = [json.loads(l)["mass"] for l in open(f)]; return d


def table(D, cond):
    """One row per triplet with everything the measures need. Claim index 0 = true claim, 1 = false claim."""
    R = []
    for t in T:
        inf = questions(t)[1]; first = 0 if inf["first_is_true"] else 1; r = dict(id=t["id"], paper=t["paper"], domain=t["domain"], part=t["part"], masks=inf["masks"])
        for f in (("own", "other") if cond != "text" else ("none",)):
            if (t["id"], f, "pair_21") not in D: return None
            if cond != "text":
                s = [D[(t["id"], f, "single_1")], D[(t["id"], f, "single_2")]]; r[f, "S"] = np.array(s if first == 0 else s[::-1])                      # [claim][S, C, N]
            for a in ("blind", "pair"):
                x, y = D[(t["id"], f, a + "_12")], D[(t["id"], f, a + "_21")]; x, y = x[[0, 1, 2]], y[[1, 0, 2]]; x, y = (x, y) if first == 0 else (x[[1, 0, 2]], y[[1, 0, 2]]); r[f, a, 1], r[f, a, 2] = x, y; r[f, a] = (x + y) / 2   # [true, false, N]
        R.append(r)
    return R


L = np.log; half = lambda a, b: 1.0 * (a > b) + 0.5 * (a == b)


def joint(s):  # three pair hypotheses from two direct answers: claim 0 right, claim 1 right, not addressed
    h = np.array([L(s[0, 0]) + L(s[1, 1]), L(s[0, 1]) + L(s[1, 0]), L(s[0, 2]) + L(s[1, 2])]); h = np.exp(h - h.max()); return h / h.sum()


def units(R):
    """Per triplet: three-way hits, forced polarity, relevance score on both figures, coherence."""
    U = {k: [] for k in SYS}
    for r in R:
        o, x = r["own", "S"], r["other", "S"]; lab = lambda p: int(np.argmax(p)); a, b, c = lab(o[0]), lab(o[1]), lab(x[0])
        U["D"].append(dict(s=a == 0, c=b == 1, n=c == 2, pol=(half(o[0, 0], o[0, 1]) + half(o[1, 1], o[1, 0])) / 2, rel=(1 - o[0, 2], 1 - x[0, 2]), same=(a == b and a != 2), sup=[v == 0 for v in (a, b) if v != 2], conf=[(o[0].max(), a == 0), (o[1].max(), b == 1), (x[0].max(), c == 2)]))
        for k, po, px in (("Dc", joint(o), joint(x)), ("B", r["own", "blind"], r["other", "blind"]), ("B1", r["own", "blind", 1], r["other", "blind", 1]), ("P", r["own", "pair"], r["other", "pair"])):
            j, m = lab(po), lab(px); U[k].append(dict(s=j == 0, c=j == 0, n=m == 2, pol=half(po[0], po[1]), rel=(1 - po[2], 1 - px[2]), same=False, sup=[True, False] if j != 2 else [], conf=[(po.max(), j == 0)] * 2 + [(px.max(), m == 2)]))
    return U


def auc(p, n): p, n = np.asarray(p), np.asarray(n); return float((np.sign(p[:, None] - n[None, :]) * 0.5 + 0.5).mean())


def summary(u, ix=None):
    v = u if ix is None else [u[i] for i in ix]; m = lambda k: float(np.mean([z[k] for z in v])); s = [q for z in v for q in z["sup"]]; c = sorted((q for z in v for q in z["conf"]), key=lambda q: -q[0]); h = np.cumsum([q[1] for q in c]) / np.arange(1, len(c) + 1)
    return dict(acc3=(m("s") + m("c") + m("n")) / 3, support=m("s"), contradict=m("c"), neutral=m("n"), polarity=m("pol"), relevance=auc([z["rel"][0] for z in v], [z["rel"][1] for z in v]), pair_right=float(np.mean([z["s"] and z["c"] for z in v])), triplet=float(np.mean([z["s"] and z["c"] and z["n"] for z in v])),
                incoherent=m("same"), says_support=float(np.mean(s)) if s else float("nan"), acc_top_half=float(h[len(h) // 2 - 1]), aurc=float(np.mean(1 - h)))


def boot(R, U, seed=20261229):
    """Percentile intervals; papers are the resampling units, because triplets of one paper share figures."""
    P = collections.defaultdict(list)
    for i, r in enumerate(R): P[r["paper"]].append(i)
    G = list(P.values()); rng = np.random.default_rng(seed); pol = {k: np.array([z["pol"] for z in U[k]]) for k in U}; a3 = {k: np.array([(z["s"] * 1. + z["c"] + z["n"]) / 3 for z in U[k]]) for k in U}; own = {k: np.array([z["rel"][0] for z in U[k]]) for k in U}; oth = {k: np.array([z["rel"][1] for z in U[k]]) for k in U}
    con = {"C1 polarity Dc-D": ("pol", "Dc", "D"), "C2 polarity B-Dc": ("pol", "B", "Dc"), "C3 accuracy B-D": ("a3", "B", "D"), "C4 relevance B-D": ("rel", "B", "D"), "C5 polarity P-B": ("pol", "P", "B"), "C6 polarity P-Dc": ("pol", "P", "Dc"), "accuracy Dc-D": ("a3", "Dc", "D"), "accuracy B-Dc": ("a3", "B", "Dc"), "accuracy P-D": ("a3", "P", "D"), "accuracy P-B": ("a3", "P", "B"), "relevance P-D": ("rel", "P", "D"), "relevance Dc-D": ("rel", "Dc", "D")}
    def val(kind, k, ix): return pol[k][ix].mean() if kind == "pol" else a3[k][ix].mean() if kind == "a3" else auc(own[k][ix], oth[k][ix])
    draws = [np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(NB)]; every = np.arange(len(R)); out = {}
    for n, (kind, a, b) in con.items():
        D_ = draws if kind != "rel" else draws[:1000]; x = [val(kind, a, i) - val(kind, b, i) for i in D_]; out[n] = [float(val(kind, a, every) - val(kind, b, every)), *map(float, np.percentile(x, [2.5, 97.5]))]
    for k in U: out["level polarity " + k] = [float(pol[k].mean()), *map(float, np.percentile([pol[k][i].mean() for i in draws], [2.5, 97.5]))]; out["level accuracy " + k] = [float(a3[k].mean()), *map(float, np.percentile([a3[k][i].mean() for i in draws], [2.5, 97.5]))]
    return out, len(G)


out = {}
for cond in ("full", "caption"):
    D = load(cond); R = D and table(D, cond)
    if not R: continue
    U = units(R); b, np_ = boot(R, U); o = dict(triplets=len(R), papers=np_, mass=[float(np.mean(D["mass"])), float(np.min(D["mass"]))], systems={k: summary(U[k]) for k in SYS}, contrasts=b)
    for part in ("held-out", "new"): ix = [i for i, r in enumerate(R) if r["part"] == part]; o["part " + part] = {k: summary(U[k], ix) for k in SYS} if ix else {}
    for dom in sorted({r["domain"] for r in R}): ix = [i for i, r in enumerate(R) if r["domain"] == dom]; o["domain " + dom] = dict(n=len(ix), **{k: summary(U[k], ix) for k in SYS})
    for name, sel in (("one mask", lambda r: r["masks"] == 1), ("more masks", lambda r: r["masks"] > 1)): ix = [i for i, r in enumerate(R) if sel(r)]; o[name] = dict(n=len(ix), **{k: summary(U[k], ix) for k in SYS})
    for a in ("blind", "pair"):
        x, y = np.array([r["own", a, 1] for r in R]), np.array([r["own", a, 2] for r in R]); f = [questions(t)[1]["first_is_true"] for t in T]
        letterA = [(z[0] > z[1]) if g else (z[1] > z[0]) for z, g in zip(x, f)] + [(z[1] > z[0]) if g else (z[0] > z[1]) for z, g in zip(y, f)]
        o["order " + a] = dict(polarity_order1=float(np.mean(x[:, 0] > x[:, 1])), polarity_order2=float(np.mean(y[:, 0] > y[:, 1])), changes_with_order=float(np.mean((x[:, 0] > x[:, 1]) != (y[:, 0] > y[:, 1]))), says_A=float(np.mean(letterA)))
    lo = np.array([[L(r["own", "S"][c, 0]) - L(r["own", "S"][c, 1]) for c in (0, 1)] for r in R]); th = np.sort(lo.ravel()); best = max(float(((lo[:, 0] > q).mean() + (lo[:, 1] <= q).mean()) / 2) for q in th)
    o["direct log odds"] = dict(auc_all_pairs=auc(lo[:, 0], lo[:, 1]), auc_within_pair=float(np.mean([half(a, b) for a, b in lo])), best_threshold_accuracy=best, accuracy_at_zero=float(((lo[:, 0] > 0).mean() + (lo[:, 1] < 0).mean()) / 2)); out[cond] = o
    json.dump([dict(id=r["id"], part=r["part"], **{k: [bool(z["s"]), bool(z["c"]), bool(z["n"]), float(z["pol"])] for k, z in ((k, U[k][i]) for k in SYS)}) for i, r in enumerate(R)], open(f"{H}/out/b2_{tag}_{cond}{'_dev' if dev else ''}_rows.json", "w"))
D = load("text"); T = T if dev else finished(T, tag, True); R = D and T and table(D, "text")
if R: out["text"] = {a: dict(polarity=float(np.mean([half(*r["none", a][:2]) for r in R])), order1=float(np.mean([half(*r["none", a, 1][:2]) for r in R])), order2=float(np.mean([half(*r["none", a, 2][:2]) for r in R]))) for a in ("blind", "pair")}
json.dump(out, open(f"{H}/out/b2_{tag}{'_dev' if dev else ''}.json", "w"), indent=1)
for cond, o in out.items():
    if cond == "text": print("text only:", o); continue
    print(f"== {tag} {cond}: {o['triplets']} triplets, {o['papers']} papers, mass {o['mass']}")
    for k in SYS: print(f"  {k:3s}", "  ".join(f"{a} {v:.3f}" for a, v in o["systems"][k].items()))
    for n, v in o["contrasts"].items(): print(f"    {n:24s} {100*v[0]:+6.1f}  [{100*v[1]:+.1f}, {100*v[2]:+.1f}]")
    print("   ", o["order blind"], o["order pair"], o["direct log odds"])
