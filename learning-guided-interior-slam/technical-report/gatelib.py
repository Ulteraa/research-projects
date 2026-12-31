"""Runs the project's own acceptance script, unchanged, on any mesh (only its input path is replaced and its plots are skipped)."""
import contextlib, io, json, os, re, tempfile
import numpy as np
HERE, NAME = os.path.dirname(os.path.abspath(__file__)), "assess_room_positive_control_fullmesh_envelope_confidence.py"
SRC = next((p for p in (os.environ.get("GATE_SCRIPT", ""), f"{HERE}/{NAME}", f"{HERE}/../src/{NAME}") if os.path.isfile(p)), None)
if SRC is None:
    raise SystemExit(f"{NAME} not found: it is in the folder src of the repository; set GATE_SCRIPT to this file")
_t = open(SRC, encoding="utf-8").read()
_t = re.sub(r"MESH_PATH = \(.*?\n\)", "MESH_PATH = Path(_IN)", _t, count=1, flags=re.S)
_t = re.sub(r"OUTPUT_DIR = \(.*?\n\)", "OUTPUT_DIR = Path(_OUT)", _t, count=1, flags=re.S)
_a = _t.index("fig, ax = plt.subplots("); _b = _t.index("summary = {", _a)
_t = _t[:_a] + _t[_b:]
CODE = compile(_t.replace("from __future__ import annotations", ""), "gate", "exec")


def run_gate(mesh):
    import open3d as o3d
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/m.ply"; o3d.io.write_triangle_mesh(p, mesh)
        ns = {"_IN": p, "_OUT": d, "__name__": "gate"}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(CODE, ns)
        except RuntimeError as e:                      # no floor or too little evidence: the script stops with an error
            return dict(decision="ABSTAIN_ERROR", reasons=[str(e)])
        return ns["summary"]


def box_world(s):
    """Accepted footprint as four corners in the world frame."""
    e = s.get("candidate_envelope")
    if not e:
        return None
    return corners(e["x_min_m"], e["x_max_m"], e["y_min_m"], e["y_max_m"], s["manhattan"]["angle_rad"])


def corners(x0, x1, y0, y1, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ np.array([[c, s], [-s, c]])


def forced_box(s):
    """The answer of a system without the gate: outermost candidate planes on both axes, persistent or not."""
    x, y = s.get("x_plane_candidates") or [], s.get("y_plane_candidates") or []
    if len(x) < 2 or len(y) < 2:
        return None
    X = [c["coordinate_m"] for c in x]; Y = [c["coordinate_m"] for c in y]
    return corners(min(X), max(X), min(Y), max(Y), s["manhattan"]["angle_rad"])


def area(P):
    x, y = P[:, 0], P[:, 1]; return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def iou(P, Q):
    """Overlap of two convex quadrilaterals (Sutherland-Hodgman clipping)."""
    if P is None or Q is None:
        return 0.0
    def ccw(A):
        x, y = A[:, 0], A[:, 1]; return A if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) > 0 else A[::-1]
    P, Q = ccw(P), ccw(Q); out = [p for p in P]
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]; inp, out = out, []
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]; sp, sq = side(p), side(q)
            if sp >= 0: out.append(p)
            if sp * sq < 0: out.append(p + (q - p) * sp / (sp - sq))
        if not out: return 0.0
    I = area(np.array(out)); return I / (area(P) + area(Q) - I)
