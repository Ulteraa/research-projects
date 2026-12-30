#!/usr/bin/env python3
"""X3: the classical program (COLMAP through pycolmap) on the photo sets of X1. Usage: x3_classical.py <scene> <threads>      (writes $EXT_WORK/colmap/<scene>/)
SIFT on the CPU (longer side 2400), exhaustive matching inside every set, incremental mapping per set, one camera per photo (SIMPLE_RADIAL): the settings of the project."""
import shutil, time
from exlib import *
import pycolmap
name, th = sys.argv[1], int(sys.argv[2]); S = Scene(name); W = Path(f"{WORK}/colmap/{name}"); W.mkdir(parents=True, exist_ok=True); db = W / "db.db"; imgs = f"{S.root}/images/dslr_images_undistorted"
d = json.load(open(f"{H}/out/x1_{name}.json")); sets = {f"s{[0.40, 0.25, 0.15, 0.08, 0.03].index(s['bin'][0])}": s["images"] for s in d["subsets"]}; sets["c12"] = d["consecutive"]["images"]
if name == "courtyard": sets["p12"] = [S.names.index(f"DSC_0{i}.JPG") for i in range(286, 298)]
used = sorted({i for s in sets.values() for i in s}); pairs = sorted({(a, b) for s in sets.values() for a in s for b in s if a < b}); t0 = time.time()
if not (W / "matched").exists():
    if db.exists(): db.unlink()
    e = pycolmap.FeatureExtractionOptions(); e.max_image_size = 2400; e.num_threads = th; r = pycolmap.ImageReaderOptions(); r.camera_model = "SIMPLE_RADIAL"
    pycolmap.extract_features(str(db), imgs, [S.names[i] for i in used], pycolmap.CameraMode.PER_IMAGE, r, e, pycolmap.Device.cpu); t1 = time.time()
    (W / "pairs.txt").write_text("\n".join(f"{S.names[a]} {S.names[b]}" for a, b in pairs) + "\n"); m = pycolmap.FeatureMatchingOptions(); m.num_threads = th; q = pycolmap.ImportedPairingOptions(); q.match_list_path = str(W / "pairs.txt")
    pycolmap.match_image_pairs(str(db), m, q, device=pycolmap.Device.cpu); (W / "matched").write_text(json.dumps(dict(images=len(used), pairs=len(pairs), extract_s=t1 - t0, match_s=time.time() - t1)))
res = {}
for k, ix in sets.items():
    o = pycolmap.IncrementalPipelineOptions(); o.image_names = [S.names[i] for i in ix]; o.num_threads = th; o.min_model_size = 3; p = W / f"map_{k}"; shutil.rmtree(p, ignore_errors=True); p.mkdir(); t = time.time()
    try: M = pycolmap.incremental_mapping(str(db), imgs, str(p), o)
    except Exception as x: M = {}; print("mapping failed", k, x)
    b = max(M.values(), key=lambda r: (r.num_reg_images(), r.num_points3D())) if M else None; r = dict(images=ix, registered=[], seconds=time.time() - t, models=[m.num_reg_images() for m in M.values()])
    if b:
        r.update(points=b.num_points3D(), reprojection=b.compute_mean_reprojection_error())
        for im in b.images.values():
            if im.has_pose: P = im.cam_from_world().matrix(); r["registered"].append(dict(name=im.name, R=P[:, :3].tolist(), t=P[:, 3].tolist(), focal=float(b.cameras[im.camera_id].params[0])))
    res[k] = r; print(f"{name:14s} {k:4s} registered {len(r['registered'])}/{len(ix)} models {r['models']} points {r.get('points')} {r['seconds']:.1f} s", flush=True)
json.dump(res, open(f"{H}/out/x3_{name}.json", "w"))
