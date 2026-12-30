#!/usr/bin/env python3
"""A6: further checks, made after an independent reading of the report. Usage: a6_checks.py <test_set.jsonl> 2B 4B [8B]     (writes out/a6_checks.json)
history   the selection that the project's rule gives without the filter for conflicting inputs (used before the audit), and its overlap with the later sets
recorded  the direct answers decoded as pairs, with one scoring rule for both systems; the loss on SUPPORT split into refusals and directions; the run without the text rule
retest    contrasts that isolate the hiding (blind against both statements shown), the effect of the figure on each, the 288 triplets outside the held-out set alone, the effect of the later repair of zeros,
          and the part of the gain that a better threshold would explain. Intervals: 95% percentile bootstrap, over triplets (recorded) or papers (re-test)."""
import collections, json, os, random, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from cl_lib import triplets, questions, TOK; from finished import finished
out = {}; PR = f"{H}/project_results"; ids = lambda p: list(dict.fromkeys(json.loads(l)["base_claim_id"] for l in open(f"{PR}/{p}/selection.jsonl")))
# ---- history
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]; fig = lambda p: p.replace("jacs_data_", "chem_"); sig = lambda r: (r["claim_text"].strip(), fig(r["associated_figure_filepath"]), (r.get("caption") or "").strip()); S = collections.defaultdict(list); [S[sig(r)].append(r) for r in rows]
conflict = {r["base_claim_id"] for v in S.values() if len({x["label_3class"].upper() for x in v}) > 1 for r in v}; dev, held = ids("dev21_v4_3"), ids("heldout300_v4_3")


def select(n, excluded, seed=20260829):          # the selection rule of the project, written again
    by = collections.OrderedDict(); [by.setdefault(r["base_claim_id"], []).append(r) for r in rows if r["base_claim_id"] not in excluded]; dom = collections.defaultdict(list)
    for b, g in by.items(): dom[next(x for x in g if x["label_3class"].upper() == "SUPPORT")["domain"].strip().lower()].append(b)
    ds, rng = sorted(dom), random.Random(seed); [rng.shuffle(dom[d]) for d in ds]; sel, off = [], dict.fromkeys(ds, 0)
    while len(sel) < n:
        for d in ds:
            if off[d] < len(dom[d]) and len(sel) < n: sel.append(dom[d][off[d]]); off[d] += 1
    rng.shuffle(sel); return sel


first = select(7, set()); out["history"] = dict(stored_development_set_reproduced=select(7, conflict) == dev, stored_heldout_set_reproduced=select(100, conflict | set(dev)) == held, first_development_set=first, conflicting=[b for b in first if b in conflict], in_later_development_set=[b for b in first if b in dev], in_heldout_set=[b for b in first if b in held], among_the_288=[b for b in first if b not in conflict and b not in dev and b not in held]); print("history", {k: (v if not isinstance(v, list) or len(v) < 4 else len(v)) for k, v in out["history"].items()})
early = set(first) - conflict; T0 = {b: {r["label_3class"].upper(): r for r in rows if r["base_claim_id"] == b} for b in first}
# the project's note names the conflict in that set: the same input with the panel marks "Panel E" (SUPPORT) and "Panel C" (NEUTRAL). Only one triplet of the file has these marks.
out["history"]["conflict_named_in_the_note"] = [b for b in first if T0[b]["SUPPORT"]["associated_figure_panels"] == ["Panel E"] and T0[b]["NEUTRAL"]["associated_figure_panels"] == ["Panel C"] and sig(T0[b]["SUPPORT"]) == sig(T0[b]["NEUTRAL"])]; print("history", out["history"]["conflict_named_in_the_note"])
# ---- recorded run
Y = collections.defaultdict(dict); RAW = {}; L = ("SUPPORT", "CONTRADICT", "NEUTRAL")
for r in map(json.loads, open(f"{PR}/heldout300_v4_3/predictions.jsonl")): Y[r["system"], r["base_claim_id"]][r["ground_truth"]] = r["prediction"]["label"]; RAW[r["system"], r["base_claim_id"], r["ground_truth"]] = r
B = sorted({b for _, b in Y}); n = len(B); IX = np.random.default_rng(6).integers(0, n, (20000, n)); ci = lambda x: [float(100 * np.mean(x)), *map(float, np.percentile(100 * np.asarray(x, float)[IX].mean(1), [2.5, 97.5]))]


def decode(s, b):
    t, f = Y[s, b]["SUPPORT"], Y[s, b]["CONTRADICT"]
    if t not in L[:2] and f not in L[:2]: return "refused"
    v = (t == "SUPPORT") - (t == "CONTRADICT") + (f == "CONTRADICT") - (f == "SUPPORT"); return "right" if v > 0 else "wrong" if v < 0 else "tie"


Dd, Da = ([decode(s, b) for b in B] for s in ("baseline", "agent")); sc = lambda v, tie, ref: np.array([dict(right=1.0, wrong=0.0, tie=tie, refused=ref)[x] for x in v]); d, a = collections.Counter(Dd), collections.Counter(Da)
R = dict(direct_decoded=dict(d), claimlens=dict(a), clearly_right=ci(sc(Dd, 0, 0) - sc(Da, 0, 0)), half_credit_on_both_sides=ci(sc(Dd, .5, .5) - sc(Da, .5, .5)), per_decided_pair=100 * (d["right"] + d["tie"] / 2) / (n - d["refused"]))
A = {g: collections.Counter(Y["agent", b][g] for b in B) for g in L}; D = {g: collections.Counter(Y["baseline", b][g] for b in B) for g in L}; ref = lambda c: c["NEUTRAL"] + c["ABSTAIN"]
cnt = lambda s, ix: (sum(Y[s, B[i]][g] == g for i in ix for g in L[:2]), sum(Y[s, B[i]][g] in L[:2] for i in ix for g in L[:2])); share = lambda s, ix: cnt(s, ix)[0] / cnt(s, ix)[1]
R["direction_of_answered_claims"] = dict(claimlens=cnt("agent", range(n)), direct=cnt("baseline", range(n)), difference=[100 * (share("agent", range(n)) - share("baseline", range(n))), *map(float, np.percentile([100 * (share("agent", i) - share("baseline", i)) for i in IX[:5000]], [2.5, 97.5]))])
keep = np.array([b not in first for b in B]); e_ = np.array([np.mean([(Y["agent", b][g] == g) * 1.0 - (Y["baseline", b][g] == g) for g in L]) for b in B]); R["without_the_triplet_of_the_first_set"] = dict(triplets=int(keep.sum()), difference=float(100 * e_[keep].mean()))
R["support_loss"] = dict(claims=D["SUPPORT"]["SUPPORT"] - A["SUPPORT"]["SUPPORT"], more_refusals=ref(A["SUPPORT"]) - ref(D["SUPPORT"]), more_contradict=A["SUPPORT"]["CONTRADICT"] - D["SUPPORT"]["CONTRADICT"])
W = json.load(open(f"{PR}/heldout300_v4_3/metrics.json")); found = []


def walk(x, p=""):
    if isinstance(x, dict): [walk(v, p + "/" + k) for k, v in x.items()]
    elif isinstance(x, list) and len(x) == 2 and p.endswith("delta_95ci"): found.append([100 * float(v) for v in x])


walk(W); R["interval_of_the_protocol"] = found


def verdict(r, raw):          # the fixed rule of the project, with the ticks after (raw=False) or before (raw=True) its text rule
    t = r["prediction"]["trace"]; e = t["probe_evidence"]; rows = json.loads(t["probe_raw"][t["probe_raw"].index("{"):t["probe_raw"].rindex("}") + 1])["probes"] if raw else e["probes"]; got = {x["probe_id"]: x["answer"].strip().upper() for x in rows}; P = t["probe_plan"]["probes"]; v = [got[p["probe_id"]] for p in P]
    v = ["A" if p["kind"] == "choice" and a == p["option_a"].upper() else "B" if p["kind"] == "choice" and a == p["option_b"].upper() else a for p, a in zip(P, v)]; exp = ["A" if p["claim_value"].casefold() == p["option_a"].casefold() else "B" for p in P]
    if e["relevance"] == "NOT_ADDRESSED": return "NEUTRAL"
    if "UNREADABLE" in v: return "ABSTAIN"
    ok = [a == x for a, x in zip(v, exp) if a != "NOT_ADDRESSED"]; return "CONTRADICT" if not all(ok) else "NEUTRAL" if "NOT_ADDRESSED" in v else "SUPPORT"


same = sum(verdict(RAW["agent", b, g], False) == Y["agent", b][g] for b in B for g in L); Z = {b: {g: verdict(RAW["agent", b, g], True) for g in L} for b in B}; assert same == 3 * n, same
R["pairs_changed_by_the_text_rule"] = {b: dict(with_rule=Y["agent", b], without=Z[b]) for b in B if Z[b] != Y["agent", b]}; ok = np.array([[Z[b][g] == g for g in L] for b in B], float); bo = np.array([[Y["baseline", b][g] == g for g in L] for b in B], float)
R["without_the_text_rule"] = dict(accuracy=100 * ok.mean(), difference=ci((ok - bo).mean(1)), pairs=float(ok[:, :2].prod(1).sum()), triplets=float(ok.prod(1).sum())); out["recorded"] = R
for k, v in R.items(): print("recorded", k, v)
# ---- re-test
ALL = [t for t in triplets(sys.argv[1]) if t["part"] != "dev"]; half = lambda x, y: 1.0 * (x > y) + 0.5 * (x == y); lg = np.log


def use(X, seed=11):          # the triplets of one model (all 388 for 2B and 4B, see finished.py) and the draws for the intervals
    global T, G, new, late, FI, DR
    T = X; paper = np.array([t["paper"] for t in T]); G = [np.flatnonzero(paper == p) for p in np.unique(paper)]; new = np.array([t["part"] == "new" for t in T]); late = np.array([t["id"] not in early for t in T]); FI = [questions(t)[1]["first_is_true"] for t in T]; g = np.random.default_rng(seed); DR = [np.concatenate([G[j] for j in g.integers(0, len(G), len(G))]) for _ in range(5000)]


pc = lambda x, m=None: [float(100 * (x if m is None else x[m]).mean()), *map(float, np.percentile([100 * (x[i].mean() if m is None else x[i][m[i]].mean()) for i in DR], [2.5, 97.5]))]
auc = lambda p, q: float((np.sign(p[:, None] - q[None]) * 0.5 + 0.5).mean()); val = lambda r: np.exp(np.array(r["lp"])) if "lp" in r else np.maximum(np.array(r["p"], float), 5e-7)


def answers(m, cond, repair=True):
    D = {}
    for f in (f"b1_{m}_{cond}.jsonl",) + ((f"b1c_{m}_{cond}.jsonl",) if repair else ()):
        if os.path.exists(f"{H}/out/{f}"): D.update({(r["id"], r["fig"], r["q"]): val(r) for r in map(json.loads, open(f"{H}/out/{f}"))})
    return D


def measures(D):          # index 0 = true claim
    U = collections.defaultdict(lambda: collections.defaultdict(list)); lo = []
    for t, s in zip(T, FI):
        single = {f: [D[t["id"], f, q] for q in (("single_1", "single_2") if s else ("single_2", "single_1"))] for f in ("own", "other")}; o = single["own"]; lo.append([lg(o[0][0]) - lg(o[0][1]), lg(o[1][0]) - lg(o[1][1])])
        def J(x): h = np.array([lg(x[0][0]) + lg(x[1][1]), lg(x[0][1]) + lg(x[1][0]), lg(x[0][2]) + lg(x[1][2])]); h = np.exp(h - h.max()); return h / h.sum()
        def two(f, k): x, y = D[t["id"], f, k + "_12"], D[t["id"], f, k + "_21"][[1, 0, 2]]; return (x, y) if s else (x[[1, 0, 2]], y[[1, 0, 2]])
        P = dict(Dc=[J(single[f]) for f in ("own", "other")], B=[np.mean(two(f, "blind"), 0) for f in ("own", "other")], P=[np.mean(two(f, "pair"), 0) for f in ("own", "other")], B1=[two(f, "blind")[0] for f in ("own", "other")])
        for k, (p, q) in P.items(): u = U[k]; u["pol"].append(half(p[0], p[1])); u["acc"].append((2 * (np.argmax(p) == 0) + (np.argmax(q) == 2)) / 3); u["own"].append(1 - p[2]); u["oth"].append(1 - q[2]); u["neu"].append(np.argmax(q) == 2)
        x = single["other"][0]; u = U["D"]; u["pol"].append((half(o[0][0], o[0][1]) + half(o[1][1], o[1][0])) / 2); u["acc"].append((1.0 * (np.argmax(o[0]) == 0) + (np.argmax(o[1]) == 1) + (np.argmax(x) == 2)) / 3); u["own"].append(1 - o[0][2]); u["oth"].append(1 - x[2]); u["neu"].append(np.argmax(x) == 2)
    return {k: {a: np.array(b, float) for a, b in v.items()} for k, v in U.items()}, np.array(lo)


def guess(D, a): v = []; [v.append((lambda m_: half(m_[0], m_[1]) if s else half(m_[1], m_[0]))((D[t["id"], "none", a + "_12"] + D[t["id"], "none", a + "_21"][[1, 0, 2]]) / 2)) for t, s in zip(T, FI)]; return np.array(v)


out["retest"] = {}
for m in sys.argv[2:]:
    use(finished(ALL, m)); D = answers(m, "full")
    if len(T) < 40: print(m, "only", len(T), "complete triplets"); continue
    U, lo = measures(D); q = dict(triplets=len(T), papers=len(G)); pol = lambda x, y: U[x]["pol"] - U[y]["pol"]; rel = lambda x, y: [100 * (auc(U[x]["own"], U[x]["oth"]) - auc(U[y]["own"], U[y]["oth"])), *map(float, np.percentile([100 * (auc(U[x]["own"][i], U[x]["oth"][i]) - auc(U[y]["own"][i], U[y]["oth"][i])) for i in DR[:1500]], [2.5, 97.5]))]
    q["direction: blind - both shown"] = pc(pol("B", "P")); q["other figures recognised"] = {k: float(100 * U[k]["neu"].mean()) for k in ("D", "Dc", "B", "P")}; q["relevance: blind - both shown"] = rel("B", "P"); q["accuracy: blind - both shown"] = pc(U["B"]["acc"] - U["P"]["acc"]); q["accuracy: both shown - pair known"] = pc(U["P"]["acc"] - U["Dc"]["acc"]); q["direction: blind, two orders - one"] = pc(pol("B", "B1"))
    q["new 288: pair known - direct"] = pc(pol("Dc", "D"), new); q["new 288: blind - pair known"] = pc(pol("B", "Dc"), new); q["without the first development set: pair known - direct"] = pc(pol("Dc", "D"), late); q["without the first development set: blind - pair known"] = pc(pol("B", "Dc"), late)
    if os.path.exists(f"{H}/out/b1c_{m}_full.jsonl"): V, _ = measures(answers(m, "full", False)); q["zeros replaced, nothing asked again: pair known - direct"] = pc(V["Dc"]["pol"] - V["D"]["pol"]); q["zeros replaced, nothing asked again: blind - pair known"] = pc(V["B"]["pol"] - V["Dc"]["pol"]); q["pairs asked again"] = sum(1 for _ in open(f"{H}/out/b1c_{m}_full.jsonl")) // 2; q["pairs with another direction"] = int((V["Dc"]["pol"] != U["Dc"]["pol"]).sum())
    X = answers(m, "text")
    if len(finished(T, m, True)) == len(T):
        gb, gp = guess(X, "blind"), guess(X, "pair"); q["no figure: both shown"] = pc(gp); q["no figure: blind"] = pc(gb); q["effect of the figure: blind minus both shown"] = pc((U["B"]["pol"] - gb) - (U["P"]["pol"] - gp)); [q.__setitem__(f"direction: {k} - guess with both shown", pc(U[k]["pol"] - gp)) for k in ("Dc", "B", "P")]; best = max((gb, gp), key=np.mean); q["better guess"] = "blind" if best is gb else "both shown"; [q.__setitem__(f"direction: {k} - better guess", pc(U[k]["pol"] - best)) for k in ("Dc", "B", "P")]
    t, f = lo[:, 0], lo[:, 1]; bal = lambda c: ((t > c).mean() + (f <= c).mean()) / 2; base, best = bal(0), max(bal(c) for c in lo.ravel()); q["gain"] = dict(threshold_zero=100 * base, best_threshold=100 * best, area=100 * auc(t, f), pair=100 * float(half(t, f).mean()), part_of_the_threshold=100 * (best - base), whole_gain=100 * (float(half(t, f).mean()) - base)); out["retest"][m] = q; print("==", m)
    for k, v in q.items(): print("  ", k, [round(z, 1) for z in v] if isinstance(v, list) else {a: round(b, 1) for a, b in v.items()} if isinstance(v, dict) else v)
json.dump(out, open(f"{H}/out/a6_checks.json", "w"), indent=1)
