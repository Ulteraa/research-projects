#!/usr/bin/env python3
"""X2: VGGT on all photo sets of X1. Usage: x2_vggt_runs.py <threads>     (writes $EXT_WORK/vggt/<scene>_<set>.npz, resumable)
Sets: s0..s4 = six photos with falling overlap, c12 = twelve consecutive photos. For Courtyard also p12 = the twelve photos of the project,
once with the full frame (518 x 350, as for its depth maps) and once padded to a square (518 x 518, as in its camera step)."""
from exlib import *
from vggt_model import *
from PIL import Image
os.makedirs(f"{WORK}/vggt", exist_ok=True); R = Runner(int(sys.argv[1])); jobs = []
for n in SCENES:
    d = json.load(open(f"{H}/out/x1_{n}.json")); jobs += [(n, f"s{BIN}", s["images"], False) for BIN, s in ((round([0.40, 0.25, 0.15, 0.08, 0.03].index(s["bin"][0])), s) for s in d["subsets"])] + [(n, "c12", d["consecutive"]["images"], False)]
c = Scene("courtyard"); p = [c.names.index(f"DSC_0{i}.JPG") for i in range(286, 298)]; jobs = [("courtyard", "p12", p, False), ("courtyard", "p12sq", p, True)] + sorted(jobs, key=lambda j: (j[1] == "c12", j[0], j[1]))


def square(paths):  # the preparation of the project's camera step: black padding to a square, then 518 x 518
    import torch; T = []
    for q in paths:
        a = Image.open(q).convert("RGB"); m = max(a.size); b = Image.new("RGB", (m, m)); b.paste(a, ((m - a.width) // 2, (m - a.height) // 2)); T.append(torch.from_numpy(np.asarray(b.resize((1024, 1024), Image.BICUBIC).resize((518, 518), Image.BILINEAR)).copy()).permute(2, 0, 1).float() / 255)
    return torch.stack(T)


for n, tag, ix, sq in jobs:
    f = f"{WORK}/vggt/{n}_{tag}.npz"
    if os.path.exists(f): continue
    S = Scene(n); paths = [S.path(i) for i in ix]
    if sq: import vggt_model; keep = vggt_model.load_and_preprocess_images; vggt_model.load_and_preprocess_images = square; o = R(paths); vggt_model.load_and_preprocess_images = keep
    else: o = R(paths)
    np.savez_compressed(f + ".tmp.npz", index=np.array(ix), names=np.array([S.names[i] for i in ix]), **o); os.replace(f + ".tmp.npz", f); print(f"{n:14s} {tag:6s} {len(ix)} photos {o['seconds']:.0f} s", flush=True)
