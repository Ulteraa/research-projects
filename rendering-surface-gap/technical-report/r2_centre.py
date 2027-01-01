#!/usr/bin/env python3
"""R2: where is the optical centre in the DTU study? Usage: r2_centre.py <folder results/raw of the project> <folder media of the project> ; writes out/r2_centre.json
1. Two photographs are stored (views 0 and 24). Their matches are tested against the epipolar lines of the stored poses, with the optical centre of the DTU calibration, with the middle of the image, with a different choice for each photograph, and with other places.
2. Shift of every stored rendering against its photograph, in patches, and the PSNR of view 0 when the median shift is taken back. Pixels of images with 800 x 600 pixels."""
import json, os, sys
import cv2, numpy as np
RAW, MEDIA = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); CALIB, MIDDLE = (823.205 / 2, 619.071 / 2), (400.0, 300.0); FX, FY = 2892.3306 / 2, 2883.1753 / 2          # DTU calibration at half the size
c = {x["img_name"]: x for x in json.load(open(f"{RAW}/vp0/cameras.json"))}; read = lambda n: cv2.imread(f"{MEDIA}/{n}.png"); s = read("gaugesplat_comparison_000024")[34:]; P0, P24 = read("gt_000000"), s[:, :800]
pose = lambda n: (np.array(c[n]["rotation"]).T, np.array(c[n]["position"]))


def fundamental(p, q=None):
    """p, q: optical centres of view 0 and view 24 (q: the same as p)."""
    K, L = (np.linalg.inv(np.array([[FX, 0, v[0]], [0, FY, v[1]], [0, 0, 1]])) for v in (p, p if q is None else q)); (R0, C0), (R1, C1) = pose("000000"), pose("000024"); t = R1 @ (C0 - C1); return L.T @ np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R1 @ R0.T @ K


def distance(F, a, b): a, b = (np.c_[x, np.ones(len(x))] for x in (a, b)); l, m = a @ F.T, b @ F; v = np.abs((l * b).sum(1)); return np.maximum(v / np.hypot(l[:, 0], l[:, 1]), v / np.hypot(m[:, 0], m[:, 1]))          # larger of the two distances to the epipolar lines


def epipolar(limit=4.0, tries=5000):
    f = cv2.SIFT_create(8000, contrastThreshold=0.01); (k0, d0), (k1, d1) = (f.detectAndCompute(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY), None) for I in (P0, P24)); g = [a for a, b in cv2.BFMatcher().knnMatch(d0, d1, k=2) if a.distance < 0.75 * b.distance]; A, B = np.array([k0[x.queryIdx].pt for x in g]) + 0.5, np.array([k1[x.trainIdx].pt for x in g]) + 0.5
    j = np.unique(np.round(np.c_[A, B]), axis=0, return_index=True)[1]; A, B = A[j], B[j]; E = {n: distance(fundamental(p), A, B) for n, p in (("calibration", CALIB), ("middle", MIDDLE))}; r = np.random.default_rng(0); q = np.array([(distance(fundamental(CALIB), A, B[r.permutation(len(B))]) < limit).sum() for _ in range(tries)]); ok = E["calibration"] < limit
    mixed = {n: int((distance(fundamental(a, b), A, B) < limit).sum()) for n, a, b in (("view 0 calibration, view 24 middle", CALIB, MIDDLE), ("view 0 middle, view 24 calibration", MIDDLE, CALIB))}
    a, d = r.random(tries) * 2 * np.pi, 30 * np.sqrt(r.random(tries)); O = np.c_[MIDDLE[0] + d * np.cos(a), MIDDLE[1] + d * np.sin(a)]; n = np.array([(distance(fundamental(o), A, B) < limit).sum() for o in O]); near = np.hypot(*(O - CALIB).T)
    other = dict(tries=tries, radius_1600=60, share_with_as_many=float((n >= ok.sum()).mean()), largest=int(n.max()), distance_to_calibration_1600=(2 * np.percentile(near[n >= ok.sum()], [0, 50, 100])).tolist(), median_count=float(np.median(n)))
    return dict(mixed=mixed, other_centres=other, matches=len(A), limit_px=limit, inside={n: int((e < limit).sum()) for n, e in E.items()}, distance_of_these={n: np.round(e[ok], 2).tolist() for n, e in E.items()}, shuffled_partners=dict(mean=float(q.mean()), largest=int(q.max()), tries=tries))


def patches(A, B, M, win=48, step=24):
    """Local shift of B against A: enhanced correlation in windows with enough texture -> x, y, shift in x, shift in y."""
    a, b = (cv2.GaussianBlur(cv2.cvtColor(I.astype(np.float32) / 255, cv2.COLOR_BGR2GRAY), (0, 0), 1.0) for I in (A, B)); h, w = a.shape; out = []; n = win // 2
    for y in range(n, h - n, step):
        for x in range(n, w - n, step):
            z = (slice(y - n, y + n), slice(x - n, x + n)); gy, gx = np.gradient(a[z]); T = np.array([[(gx * gx).mean(), (gx * gy).mean()], [(gx * gy).mean(), (gy * gy).mean()]])
            if M[z].mean() < 0.9 or np.linalg.eigvalsh(T)[0] < 2e-5: continue
            try: q, W = cv2.findTransformECC(a[z], b[z], np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, (3, 100, 1e-5), None, 1)
            except cv2.error: continue
            if q > 0.85 and np.abs(W[:, 2]).max() < win / 3: out.append((x, y, float(W[0, 2]), float(W[1, 2])))
    return np.array(out)


def psnr(a, b): return float(-10 * np.log10((((a.astype(float) - b.astype(float)) / 255) ** 2).mean()))


if __name__ == "__main__":
    R = dict(centre=dict(calibration_1600=[823.205, 619.071], middle_1600=[800, 600], distance_1600=float(np.hypot(23.205, 19.071))), epipolar=epipolar(), shift={}); print(json.dumps(R["epipolar"])); fields = {}
    for name, photo, I in (("MILo", P0, read("milo_000000")), ("TraceSplat", P0, read("tracesplat_000000")), ("TSGS", P0, read("tsgs_000000")), ("PGSR", P24, s[:, 800:1600]), ("GaugeSplat", P24, s[:, 1600:2400])):
        f = patches(photo, I, photo.max(2) > 40); d = np.median(f[:, 2:], 0); back = cv2.warpAffine(I, np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (I.shape[1], I.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); fields[name] = f
        R["shift"][name] = dict(view=0 if photo is P0 else 24, patches=len(f), median=d.tolist(), quartiles_x=np.percentile(f[:, 2], [25, 75]).tolist(), quartiles_y=np.percentile(f[:, 3], [25, 75]).tolist(), psnr=psnr(I, photo), psnr_shifted_back=psnr(back, photo)); print(name, R["shift"][name])
    json.dump(R, open(f"{H}/out/r2_centre.json", "w"), indent=1); np.savez_compressed(f"{H}/out/r2_centre.npz", **fields)
