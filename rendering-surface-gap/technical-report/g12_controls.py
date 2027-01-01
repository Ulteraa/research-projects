#!/usr/bin/env python3
"""G12: controls for the reading of G11, calculated from the files that G11 has stored in WORK3D.   ->  out/g12_controls.json
(1) One common shift: every splat of a model is moved outwards by the same length, by one pixel or by the length that is best for this model. Is the reading better than that?
(2) The surface that the model shows by its median depth, next to its centres.
(3) How much of a displacement the reading finds in splats that are held beside the surface, compared with splats of the same degree that are held on it."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); O = f"{H}/out"; W3 = os.environ.get("WORK3D", "/tmp/work3d"); PIXEL = json.load(open(f"{O}/g10_theory.json"))["mm_per_pixel"]; med = lambda v: float(np.median(v))


def middle(x, w): i = np.argsort(x); c = np.cumsum(w[i]); return float(x[i][np.searchsorted(c, c[-1] / 2)])


def model(f):
    """Mean absolute offset (mm) of the splats of one model, and the offset of its typical splat (weighted median), after each kind of correction. layer: every centre is first put into the plane of its neighbours, as the reading does."""
    z = np.load(f"{W3}/read_{f}_own.npz"); h, a, g, d = (z[k].astype(float) for k in "hagd"); w = z["w"].astype(float); w[w <= 0] = 0; V = dict(centres=h, layer=a, centres_pixel=h + PIXEL, layer_pixel=a + PIXEL, centres_best=h - middle(h, w), layer_best=a - middle(a, w), reading=g); u = w > 0.1; c = np.cov(-a[u], d[u], aweights=w[u])
    return dict(model=f, mean={k: float(np.average(np.abs(v), weights=w)) for k, v in V.items()}, typical={k: middle(np.abs(v), w) for k, v in V.items()}, correlation=float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])))


def group(L, same=()):
    M = [model(r["model"]) for r in L]; out = dict(models=len(M), median_depth=dict(median=med([r["error"] for r in L]), low=min(r["error"] for r in L), high=max(r["error"] for r in L)), correlation=med([m["correlation"] for m in M]))
    for k in ("mean", "typical"): out[k] = {n: med([m[k][n] for m in M]) for n in M[0][k]}
    K = [m for m in M if m["model"] not in same]; out["different"] = dict(models=len(K), before=med([m["mean"]["centres"] for m in K]), after=med([m["mean"]["reading"] for m in K]), best=med([m["mean"]["layer_best"] for m in K])); out["each"] = [dict(model=m["model"], **{k: round(m["mean"][k], 3) for k in ("centres", "layer_best", "reading")}) for m in M]; out["reading_beats_best_shift"] = sum(m["mean"]["reading"] < m["mean"]["layer_best"] for m in M); return out


L = json.load(open(f"{O}/g11_read.json")); E = [r for r in L if r["way"] == "own" and r["model"][:4] in ("end_", "lear")]; R = dict(pixel=PIXEL, finished=group(E, ("end_d2_0_0_reset", "end_wave1_0_0_reset")), glaze=group([r for r in json.load(open(f"{O}/g11_gloss.json")) if r["way"] == "own" and r["model"].startswith("end_")]))
A = {(r["model"], r["way"]): r["after"]["mean"] for r in L}; R["found"] = {way: {q: dict(on_the_surface=A[f"hold_d0_{q}_0", way], **{f"{D} mm": 1 - (A[f"hold_d{D}_{q}_0", way] - A[f"hold_d0_{q}_0", way]) / D for D in (1, 2, 4)}) for q in (0, 1, 3)} for way in ("own", "photos")}
S = {c: {q: {w: json.load(open(f"{O}/g9/repair_{c}_{q}_0.json"))[w] for w in ("on", "reset")} for q in (0, 1, 3) if os.path.exists(f"{O}/g9/repair_{c}_{q}_0.json")} for c in ("d0", "d2", "in", "wave1", "wave2")}; R["reset"] = {c: {q: {k: [v[w][k] for w in ("on", "reset")] for k in ("test", "error", "offset")} for q, v in T.items()} for c, T in S.items()}
json.dump(R, open(f"{O}/g12_controls.json", "w"), indent=1); print(json.dumps({k: {n: x for n, x in v.items() if n != "each"} if isinstance(v, dict) else v for k, v in R.items()}, indent=1))
