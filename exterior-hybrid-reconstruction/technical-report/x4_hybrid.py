#!/usr/bin/env python3
"""X4: learned start, classical refinement. Usage: x4_hybrid.py <scene> [set ...]      (needs X2 and X3; writes out/x4_<scene>.json)

The cameras of VGGT are the start. Verified SIFT matches (the same as in X3) are joined to tracks, triangulated from these cameras and refined by bundle
adjustment with a robust loss whose scale falls from 40 to 1 pixel. Photos that no match connects keep the pose of the network, and every refined group is
laid back onto the network's cameras by a similarity. So no photo is ever lost. A group is taken over only if its photos keep enough good observations."""
import collections, sqlite3, time
from exlib import *
import pycolmap
pycolmap.logging.minloglevel = 3
MAX = 2147483647; ROUNDS = [(150, 40, False, False), (60, 15, True, False), (25, 6, True, False), (10, 3, True, True), (4, 1, True, True)]; MIN_OBS, MIN_LINK = 25, 15; KEEP = (0.3, 0.4, 0.5, 0.6, 0.7, 0.7); FOCAL = (0.75, 1.33); TURN = 15.0


def database(db, names):
    c = sqlite3.connect(db).cursor(); idn = {n: i for i, n in c.execute("select image_id, name from images")}; ids = [idn[n] for n in names]; kp = []
    for i in ids: r, w, b = c.execute("select rows, cols, data from keypoints where image_id=?", (i,)).fetchone(); kp.append(np.frombuffer(b, np.float32).reshape(r, w)[:, :2].astype(np.float64) if r else np.zeros((0, 2)))
    M = {}
    for a in range(len(ids)):
        for b in range(len(ids)):
            if ids[a] < ids[b]:
                q = c.execute("select rows, data from two_view_geometries where pair_id=?", (MAX * ids[a] + ids[b],)).fetchone()
                if q and q[0]: M[a, b] = np.frombuffer(q[1], np.uint32).reshape(-1, 2).astype(int)
    return kp, M


def tracks(M):
    P = {}
    def find(x):
        while P.setdefault(x, x) != x: P[x] = P[P[x]]; x = P[x]
        return x
    for (a, b), m in M.items():
        for i, j in m: P[find((a, i))] = find((b, j))
    G = collections.defaultdict(list)
    for x in list(P): G[find(x)].append(x)
    return [sorted(g) for g in G.values() if len(g) > 1 and len({a for a, _ in g}) == len(g)]


def triangulate(T, kp, cams, R, t, thr):
    """Linear triangulation of every track; the worst observation is dropped until all errors are below thr. Returns points and their observations."""
    f = cams[:, 0]; k = cams[:, 3]; pp = cams[:, 1:3]; out = []
    for g in T:
        g = list(g)
        while len(g) > 1:
            a = np.array([x[0] for x in g]); uv = np.array([kp[x[0]][x[1]] for x in g]); n = (uv - pp[a]) / f[a, None]; r2 = (n ** 2).sum(1); n = n / (1 + k[a] * r2)[:, None]
            P = np.concatenate([R[a], t[a][:, :, None]], 2); A = np.concatenate([n[:, :1, None] * P[:, 2:3] - P[:, :1], n[:, 1:, None] * P[:, 2:3] - P[:, 1:2]])[:, 0]; X = np.linalg.svd(A)[2][-1]
            if abs(X[3]) < 1e-12: g = []; break
            X = X[:3] / X[3]; Y = R[a] @ X + t[a]; z = Y[:, 2]; m = Y[:, :2] / z[:, None]; rr = (m ** 2).sum(1); e = np.linalg.norm(m * (1 + k[a] * rr)[:, None] * f[a, None] + pp[a] - uv, axis=1); e[z <= 0] = 1e9
            if e.max() <= thr: break
            g.pop(int(e.argmax()))
        if len(g) < 2: continue
        C = -np.einsum("nji,nj->ni", R[a], t[a]); d = X - C; d /= np.linalg.norm(d, axis=1)[:, None]
        if np.degrees(np.arccos(np.clip((d @ d.T).min(), -1, 1))) < 1.0: continue
        out.append((X, g, e))
    return out


def adjust(pts, names, sizes, kp, cams, R, t, loss, focal, dist):
    rec = pycolmap.Reconstruction()
    for i, n in enumerate(names):
        c = pycolmap.Camera(model="SIMPLE_RADIAL", width=sizes[i][0], height=sizes[i][1], params=cams[i]); c.camera_id = i + 1; rec.add_camera_with_trivial_rig(c); rec.add_image_with_trivial_frame(pycolmap.Image(name=n, keypoints=kp[i], camera_id=i + 1, image_id=i + 1), pycolmap.Rigid3d(np.hstack([R[i], t[i][:, None]])))
    for X, g, _ in pts:
        tr = pycolmap.Track()
        for a, j in g: tr.add_element(a + 1, int(j))
        rec.add_point3D(X, tr)
    o = pycolmap.BundleAdjustmentOptions(); o.refine_focal_length = focal; o.refine_extra_params = dist; o.print_summary = False; o.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY; o.ceres.loss_function_scale = loss; o.ceres.solver_options.max_num_iterations = 60; o.ceres.solver_options.num_threads = 2; pycolmap.bundle_adjustment(rec, o)
    E = np.stack([rec.images[i + 1].cam_from_world().matrix() for i in range(len(names))]); return E[:, :, :3], E[:, :, 3], np.stack([np.array(rec.cameras[i + 1].params) for i in range(len(names))])


def groups(M, n, need):
    G = [{i} for i in range(n)]
    for (a, b), m in M.items():
        if len(m) >= need:
            x, y = next(g for g in G if a in g), next(g for g in G if b in g)
            if x is not y: x |= y; G.remove(y)
    return [sorted(g) for g in G if len(g) > 1]


def refine(d, S, db):
    ix, E = d["index"], d["extrinsic"]; n = len(ix); names = [S.names[i] for i in ix]; sizes = [S.size[i] for i in ix]; h, w = d["size"]; kp, M = database(db, names); R0, t0 = E[:, :, :3].copy(), E[:, :, 3].copy(); R, t = R0.copy(), t0.copy(); info = []
    cams = np.stack([[0.5 * (d["intrinsic"][i, 0, 0] * sizes[i][0] / w + d["intrinsic"][i, 1, 1] * sizes[i][1] / h), sizes[i][0] / 2, sizes[i][1] / 2, 0.0] for i in range(n)]); todo = groups(M, n, MIN_LINK)
    while todo:
        g = todo.pop(0); r, s, c = R0[g], t0[g], cams[g].copy(); why = ""; k = 0
        while not why:
            thr, loss, focal, dist = ROUNDS[min(k, len(ROUNDS) - 1)]; T = tracks({(g.index(a), g.index(b)): v for (a, b), v in M.items() if a in g and b in g}); total = collections.Counter(a for x in T for a, _ in x); P = triangulate(T, [kp[a] for a in g], c, r, s, thr)
            cnt = collections.Counter(a for _, o, _ in P for a, _ in o); share = np.array([cnt.get(i, 0) / max(1, total.get(i, 0)) for i in range(len(g))]); num = np.array([cnt.get(i, 0) for i in range(len(g))]); bad = (num < MIN_OBS) | (share < KEEP[k])
            if bad.any():                                      # the photo with the smallest share of consistent matches leaves the group and keeps the pose of the network
                i = int(np.argmin(np.where(bad, share, 2))); keep = [j for j in range(len(g)) if j != i]
                if len(keep) < 2: why = "no consistent pair"; break
                g, r, s, c = [g[j] for j in keep], r[keep], s[keep], c[keep]; k = min(k, len(ROUNDS) - 1); continue
            if k == len(ROUNDS): break
            r, s, c = adjust(P, [names[a] for a in g], [sizes[a] for a in g], [kp[a] for a in g], c, r, s, loss, focal, dist); k += 1
        if not why:
            foc = c[:, 0] / cams[g][:, 0]
            turn = max(float(angle((r[j] @ r[i].T) @ (R0[g[j]] @ R0[g[i]].T).T)) for i in range(len(g)) for j in range(i)); info.append(dict(photos=[int(ix[a]) for a in g], points=len(P), observations=num.tolist(), share=share.round(3).tolist(), focal=foc.round(3).tolist(), turn=turn))
            if not (FOCAL[0] < foc.min() and foc.max() < FOCAL[1]): why = "focal length"
            elif turn > TURN: why = "rotation changed too much"
            info[-1]["used"] = not why; info[-1]["why"] = why
        if why: continue
        U, _, V = np.linalg.svd(sum(R0[a].T @ r[i] for i, a in enumerate(g))); Q = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V; Cn = np.stack([-R0[a].T @ t0[a] for a in g]); Cb = np.stack([-r[i].T @ s[i] for i in range(len(g))]); f = np.sqrt(((Cn - Cn.mean(0)) ** 2).sum() / ((Cb - Cb.mean(0)) ** 2).sum()); CC = f * (Cb - Cb.mean(0)) @ Q.T + Cn.mean(0)
        for i, a in enumerate(g): R[a] = r[i] @ Q.T; t[a] = -R[a] @ CC[i]; cams[a] = c[i]
    return R, t, cams, info


if __name__ == "__main__":
    name = sys.argv[1]; S = Scene(name); F = f"{H}/out/x4_{name}.json"; out = json.load(open(F)) if os.path.exists(F) else {}
    for f in sorted(Path(f"{WORK}/vggt").glob(f"{name}_*.npz")):
        tag = f.stem[len(name) + 1:]
        if (len(sys.argv) > 2 and tag not in sys.argv[2:]) or "." in tag or tag == "p12sq" or not re.fullmatch(r"s\d|c12|p12", tag): continue
        d = dict(np.load(f)); T0 = time.time(); R, t, cams, info = refine(d, S, f"{WORK}/colmap/{name}/db.db"); ix = d["index"]; ok = np.ones(len(ix), bool); e0 = pair_errors(d["extrinsic"][:, :, :3], d["extrinsic"][:, :, 3], S.R[ix], S.t[ix], ok); e1 = pair_errors(R, t, S.R[ix], S.t[ix], ok)
        out[tag] = dict(images=ix.tolist(), R=R.tolist(), t=t.tolist(), focal=cams[:, 0].tolist(), groups=info, seconds=time.time() - T0); print(f"{name:14s} {tag:4s} network rot {np.median(e0[:,0]):6.2f} dir {np.median(e0[:,1]):6.2f} | refined rot {np.median(e1[:,0]):6.3f} dir {np.median(e1[:,1]):6.3f} deg  {[ (len(g['photos']), g['points'], min(g['observations']), min(g['share']), min(g['focal']), max(g['focal']), round(g['turn'], 1), g['why'] or 'used') for g in info]} {out[tag]['seconds']:.1f} s", flush=True)
    json.dump(out, open(F, "w"))
