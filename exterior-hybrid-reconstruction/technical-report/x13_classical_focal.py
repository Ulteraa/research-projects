#!/usr/bin/env python3
"""X13: how much does the classical program depend on its first focal length and on chance?
The undistorted photos of ETH3D carry no camera data, so COLMAP starts with its default focal length (1.2 times the image width), about 2.2 times the true value.
Here the same matches are used with three starts and three random seeds each: 'default' (as in X3), 'network' (focal length of VGGT for the same photo in the same set,
free to change), and 'known' (reference calibration, held fixed). For the last two the pairs are verified again with the calibrated model.
Usage: x13_classical_focal.py <scene> <threads>      (needs X2 and X3; writes out/x13_<scene>.json)"""
import shutil, time
from exlib import *
import pycolmap
pycolmap.logging.minloglevel = 3
name, th = sys.argv[1], int(sys.argv[2]); S = Scene(name); src = f"{WORK}/colmap/{name}/db.db"; W = Path(f"{WORK}/colmap13/{name}"); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); imgs = f"{S.root}/images/dslr_images_undistorted"
X3 = json.load(open(f"{H}/out/x3_{name}.json")); out = {}; t0 = time.time()
for tag, old in X3.items():
    if tag == "p12": continue
    ix = old["images"]; names = [S.names[i] for i in ix]; d = np.load(f"{WORK}/vggt/{name}_{tag}.npz"); nn = [str(x) for x in d["names"]]; h, w = d["depth"].shape[1:]
    for start in ("default", "network", "known"):
        db = W / f"{tag}_{start}.db"; shutil.copy(src, db)
        if start != "default":
            D = pycolmap.Database.open(str(db)); im = {i.name: i for i in D.read_all_images()}; ids = {n: im[n].image_id for n in names}
            for k, n in enumerate(names):
                c = D.read_camera(im[n].camera_id); i = ix[k]
                if start == "network": j = nn.index(n) if n in nn else k; c.params = [0.5 * (d["intrinsic"][j, 0, 0] * c.width / w + d["intrinsic"][j, 1, 1] * c.height / h), c.width / 2, c.height / 2, 0.0]
                else: c.model = pycolmap.CameraModelId.PINHOLE; K = S.K[i]; c.params = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
                c.has_prior_focal_length = True; D.update_camera(c)
            P = [(a, b) for a in names for b in names if ids[a] < ids[b]]
            for a, b in P: D.delete_two_view_geometry(ids[a], ids[b])
            D.close(); q = W / "pairs.txt"; q.write_text("\n".join(f"{a} {b}" for a, b in P) + "\n"); pycolmap.set_random_seed(0); g = pycolmap.TwoViewGeometryOptions(); pycolmap.verify_matches(str(db), str(q), g)
        for seed in range(3):
            pycolmap.set_random_seed(seed); o = pycolmap.IncrementalPipelineOptions(); o.image_names = names; o.num_threads = th; o.min_model_size = 3; o.random_seed = seed
            if start == "known": o.ba_refine_focal_length = o.ba_refine_principal_point = o.ba_refine_extra_params = False; o.mapper.abs_pose_refine_focal_length = o.mapper.abs_pose_refine_extra_params = False
            p = W / "map"; shutil.rmtree(p, ignore_errors=True); p.mkdir()
            try: M = pycolmap.incremental_mapping(str(db), imgs, str(p), o)
            except Exception as x: M = {}; print("mapping failed", tag, start, x)
            b = max(M.values(), key=lambda r: (r.num_reg_images(), r.num_points3D())) if M else None; R = []
            if b:
                for m in b.images.values():
                    if m.has_pose: T = m.cam_from_world().matrix(); R.append(dict(name=m.name, R=T[:, :3].tolist(), t=T[:, 3].tolist(), focal=float(b.cameras[m.camera_id].params[0])))
            out.setdefault(tag, dict(images=ix)).setdefault(start, []).append(R)
        db.unlink()
    print(f"{name:14s} {tag:4s} x3 {len(old['registered'])}/{len(ix)} | " + " | ".join(f"{s} {[len(r) for r in out[tag][s]]}" for s in ("default", "network", "known")) + f" | {time.time() - t0:.0f} s", flush=True)
json.dump(out, open(f"{H}/out/x13_{name}.json", "w")); shutil.rmtree(W)
