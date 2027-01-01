#!/usr/bin/env python3
"""The command `read` on the finished models of the report (Section 6.3), against the true surface and against the values of the report.

Usage: compare_with_report.py jar [model ...]    the 38 models of the jar   -> results/reading_38_models.json
       compare_with_report.py bird               the two models of the bird -> results/reading_bird.json
The environment is the one of technical-report/README.md. WORK3D holds the models that g9_jar.py, g10_sink.py and g14_bird.py write.
Every model is read twice: with its depth maps and its coverage, as in the report, and with its images only (8 bits for each colour).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "technical-report"
sys.path[:0] = [str(ROOT), str(REPORT)]
import surface_gap as sg  # noqa: E402
import torch  # noqa: E402
from train3d import W3, Views, load, offsets, point  # noqa: E402


def jar_weight(m, V) -> np.ndarray:
    """The weights of the report: the opacity, for splats that at least 40% of the cameras see."""
    P, N = point(m.a, m.l)
    v = np.array([V.K[i].eye for i in V.train])[:, None] - P
    return torch.sigmoid(m.o).detach().numpy() * (((v * N).sum(-1) / np.linalg.norm(v, axis=-1) > 0.2).mean(0) >= 0.4)


def one(V, name: str, weight) -> dict:
    """Mean distance of the centres to the true surface, before and after the two readings."""
    m = load(f"{W3}/{name}.pt")
    K, w = [V.K[i] for i in V.train], weight(m, V)
    mean = lambda h: float(np.average(np.abs(h), weights=w))
    images, coverage, depth = [], [], []
    for k in K:
        with torch.no_grad():
            I, more = m(k)
        images.append(I.numpy())
        coverage.append(1 - np.asarray(more["passes"]))
        depth.append(np.asarray(more["depth"]))
    cams = [sg.Camera(str(i), k.R, k.eye, k.f, k.f, k.cx, k.cy, k.w, k.h) for i, k in enumerate(K)]
    x, opacity, out = m.x.detach().numpy().astype(float), torch.sigmoid(m.o).detach().numpy(), dict(before=mean(offsets(m, V)))
    for way, data in (("with depth maps", (images, coverage, depth)), ("images only", ([np.rint(255 * I.clip(0, 1)) / 255 for I in images],))):
        R = sg.read_surface(x, opacity, cams, *data)
        out[way] = mean(offsets(m, V, R["layer"] + R["offset"][:, None] * R["normal"]))
    return out


if __name__ == "__main__":
    what, wanted = (sys.argv[1:2] or ["jar"])[0], sys.argv[2:]
    if what == "bird":
        from g14_bird import BirdViews, weight
        report = {f.stem[9:]: json.loads(f.read_text()) for f in (REPORT / "out").glob("g14_read_*.json")}
        V, file = BirdViews(), "reading_bird.json"
    elif what == "jar":
        report = {r["model"]: r for r in json.loads((REPORT / "out" / "g11_read.json").read_text()) if r["way"] == "own" and r["model"].startswith(("end_", "learn_"))}
        V, weight, file = Views(), jar_weight, "reading_38_models.json"
    else:
        sys.exit(__doc__)
    rows = {}
    for n in wanted or sorted(report):
        rows[n] = one(V, n, weight) | dict(report=report[n]["after"]["absolute"])
        print(n, {k: round(v, 3) for k, v in rows[n].items()}, flush=True)
    if len(rows) == len(report):
        medians = {k: float(np.median([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}
        out = dict(unit="mm, mean absolute distance to the true surface", models=len(rows), medians=medians, rows=rows)
        (ROOT / "results" / file).write_text(json.dumps(out, indent=1))
        print("medians", medians)
