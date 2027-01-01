"""Tests of surface_gap.py. Run them from the project folder with:  python -m unittest discover tests"""
import contextlib
import dataclasses
import importlib.util
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import surface_gap as sg  # noqa: E402
from demo.jar import Truth  # noqa: E402

CAMERAS = ROOT / "results" / "raw" / "vp0" / "cameras.json"
JAR = ROOT / "demo" / "jar"
UNIT = 231.068


def quaternion(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    return np.linalg.eigh(K)[1][[3, 0, 1, 2], 3]


class Cameras(unittest.TestCase):
    """The same cameras in four file formats give the same pixels."""

    def setUp(self):
        self.cams = sg.load_cameras(CAMERAS)
        self.x = np.random.default_rng(0).normal(size=(50, 3)) * 0.2 + sg.common_point(self.cams)[0]

    def same(self, path):
        other = sg.load_cameras(path)
        self.assertEqual([c.name.rsplit("/", 1)[-1] for c in other], [c.name for c in self.cams])
        for a, b in zip(self.cams, other):
            np.testing.assert_allclose(a.project(self.x)[0], b.project(self.x)[0], atol=1e-3)               # the stored focal lengths differ in the last digits

    def test_transforms(self):
        frames = []
        for c in self.cams:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = c.R.T * (1, -1, -1), c.eye
            frames.append(dict(file_path=f"images/{c.name}.png", transform_matrix=T.tolist()))
        c = self.cams[0]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "transforms.json").write_text(json.dumps(dict(fl_x=c.fx, fl_y=c.fy, cx=c.cx, cy=c.cy, w=c.width, h=c.height, frames=frames)))
            self.same(Path(d) / "transforms.json")

    def test_colmap(self):
        c = self.cams[0]
        with tempfile.TemporaryDirectory() as d:
            for kind in ("text", "binary"):
                f = Path(d) / kind / "sparse" / "0"
                f.mkdir(parents=True)
                rows = [(quaternion(c.R), -c.R @ c.eye, c.name + ".png") for c in self.cams]
                if kind == "text":
                    (f / "cameras.txt").write_text(f"# comment\n1 PINHOLE {c.width} {c.height} {c.fx!r} {c.fy!r} {c.cx!r} {c.cy!r}\n")
                    (f / "images.txt").write_text("# comment\n" + "".join(f"{i + 1} {' '.join(map(repr, map(float, (*q, *t))))} 1 {n}\n10.5 20.5 -1\n" for i, (q, t, n) in enumerate(rows)))
                else:
                    (f / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, c.width, c.height, c.fx, c.fy, c.cx, c.cy))
                    b = struct.pack("<Q", len(rows))
                    for i, (q, t, n) in enumerate(rows):
                        b += struct.pack("<i7di", i + 1, *q, *t, 1) + n.encode() + b"\0" + struct.pack("<Qddq", 1, 10.5, 20.5, -1)
                    (f / "images.bin").write_bytes(b)
                self.same(Path(d) / kind)

    def test_hold_out(self):
        """Every eighth image by name. The places in the file do not count: 3DGS writes the test views first."""
        rows = json.loads(CAMERAS.read_text())
        self.assertEqual([r["img_name"] for r in rows[:3]], ["000000", "000008", "000016"])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "cameras.json").write_text(json.dumps(rows[::-1]))
            for cams in (self.cams, sg.load_cameras(Path(d) / "cameras.json")):
                left_out = {c.name for c in cams} - {c.name for c in sg.split(cams, 8)}
                self.assertEqual(left_out, {f"{i:06d}" for i in range(0, 49, 8)})

    def test_warning_if_the_optical_centre_is_not_the_middle(self):
        self.assertEqual(sg.off_centre(self.cams, 600.0, "mm"), [])
        c = self.cams[0]
        moved = dataclasses.replace(c, cx=c.width / 2 + 0.01 * c.fx, cy=c.height / 2)
        text = " ".join(sg.off_centre([moved], 600.0, "mm"))
        self.assertIn("WARNING", text)
        self.assertIn(f"{0.01 * c.fx:+.1f}", text)
        self.assertIn(" 6 mm beside", text)                                          # a hundredth of the distance
        w = c.width - 2 * int(0.01 * c.fx + 1)
        self.assertTrue(any(f"crop the images to {k} x {c.height}" in text for k in (w, w + 2)), text)


class Shift(unittest.TestCase):
    def test_known_shift(self):
        I = sg.read_image(JAR / "renders" / "000020.png")[0]
        s = sg.local_shifts(I, sg.moved(I, 1.3, -2.6))
        self.assertGreater(len(s), 20)
        np.testing.assert_allclose(np.median(s, 0), (1.3, -2.6), atol=0.1)

    def test_recorded_renderings(self):
        """View 0 of DTU Scan 24: MILo lies about 4 pixels too high, TSGS in its place (Section 7.5). View 24: PGSR lies in its place."""
        media = ROOT / "media"
        photo = sg.read_image(media / "gt_000000.png")[0]
        for name, place in (("milo", (0.5, -4.3)), ("tsgs", (0.1, 0.1))):
            np.testing.assert_allclose(np.median(sg.local_shifts(photo, sg.read_image(media / f"{name}_000000.png")[0]), 0), place, atol=0.25)
        strip = sg.read_image(media / "gaugesplat_comparison_000024.png")[0][34:]
        np.testing.assert_allclose(np.median(sg.local_shifts(strip[:, :800], strip[:, 800:1600]), 0), (0, 0.1), atol=0.15)

    def test_command(self):
        media, run = ROOT / "media", lambda *names: sg.main(["shift", "--photos", str(media / "gt_000000.png"), "--renders", *(str(media / n) for n in names)])
        with contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertEqual(run("tsgs_000000.png"), 0)
            self.assertEqual(run("tsgs_000000.png", "milo_000000.png"), 2)
        self.assertIn("in the right place", text.getvalue())
        self.assertIn("pixels beside its photograph", text.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as text:                          # two views that do not belong together
            self.assertEqual(sg.main(["shift", "--photos", str(JAR / "renders" / "000001.png"), "--renders", str(JAR / "renders" / "000030.png")]), 2)
        self.assertIn("NO ANSWER", text.getvalue())


class Mathematics(unittest.TestCase):
    def test_harmonics_are_orthonormal(self):
        z, w = np.polynomial.legendre.leggauss(12)
        a = np.arange(24) * 2 * np.pi / 24
        r = np.sqrt(1 - z ** 2)
        d = np.stack([np.outer(r, np.cos(a)), np.outer(r, np.sin(a)), np.outer(z, np.ones(24))], -1).reshape(-1, 3)
        H = sg.harmonics(d, 3)
        np.testing.assert_allclose(H.T @ (H * np.repeat(w * 2 * np.pi / 24, 24)[:, None]), np.eye(16), atol=1e-12)

    def test_variogram_is_the_mean_over_pairs(self):
        r = np.random.default_rng(1)
        I, M = r.random((40, 50, 3)), r.random((40, 50)) < 0.7
        g = sg.variogram([I], [M], lags=5, shading=1e4)
        J = I - I[M].mean(0)
        for h in (1, 4):
            rows, columns = M[:-h] & M[h:], M[:, :-h] & M[:, h:]
            direct = 0.25 * (((J[:-h] - J[h:])[rows] ** 2).mean() + ((J[:, :-h] - J[:, h:])[columns] ** 2).mean())
            self.assertAlmostEqual(g[h], direct, places=4)

    def test_steps(self):
        ok = sg.feasible((0.01, 0.001, 0.01), (0.1, 0.01, 0.1), loss_limit=0.008, gain_limit=0.02)
        self.assertEqual(ok["answer"], "yes")
        self.assertAlmostEqual(ok["needed"]["power"], 0.02)
        self.assertAlmostEqual(ok["allowed"]["line"], 0.08)
        self.assertEqual(sg.feasible((0.01, 0.001, 0.01), (0.1, 0.01, 0.1), 0.002, 0.05)["answer"], "no")


class Width(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        I, _ = sg.read_image(ROOT / "media" / "gt_000000.png")
        cls.photo = ([I], [sg.white_background(I)])
        cls.cams = sg.load_cameras(CAMERAS)
        cls.w, = sg.width(cls.cams, *cls.photo, hold_out=8)

    def test_numbers_of_the_report(self):
        for db, expected in ((29.1, (0.43, 1.09, 1.80, 2.69)), (40, (0.10, 0.39, 0.72, 1.10))):
            for q, mm in enumerate(expected):
                self.assertAlmostEqual(self.w.hidden(10 ** (-db / 20), q) * UNIT, mm, delta=0.0051)
        for q, share in ((1, 0.157), (2, 0.025), (3, 0.003)):
            self.assertAlmostEqual(self.w.left(q), share, delta=0.0006)

    def test_error_is_linear_for_constant_colours(self):
        e = [self.w.error(D / UNIT, 0) for D in (0.01, 0.02)]
        self.assertAlmostEqual(e[1] / e[0], 2, delta=0.02)

    def test_sixteen_cameras_hide_everything(self):
        w, = sg.width(self.cams[:16], *self.photo)
        self.assertTrue(math.isinf(w.hidden(0.001, 3)))
        self.assertTrue(math.isfinite(w.hidden(0.001, 2)))

    def test_cameras_all_around(self):
        cams = []
        for a in np.arange(40) * 2 * np.pi / 40:
            f = -np.array([math.cos(a), math.sin(a), 0.0])
            r = np.array([-f[1], f[0], 0.0])
            cams.append(sg.Camera(f"{a:.3f}", np.stack([r, np.cross(f, r), f]), -4 * f, 800, 800, 400, 300, 800, 600))
        W = sg.width(cams, *self.photo)
        self.assertGreater(len(W), 10)
        h = [w.hidden(0.03, 1) for w in W]
        self.assertLess(max(h) / min(h), 1.05)


class Read(unittest.TestCase):
    """A model of the jar: its centres lie too deep, and its renderings know where the surface is."""

    @classmethod
    def setUpClass(cls):
        cls.cams = sg.split(sg.load_cameras(JAR / "cameras.json"), 8)
        cls.images = [sg.read_image(f)[0] for f in sg.match(cls.cams, JAR / "renders")]
        x, o = sg.load_splats(JAR / "point_cloud.ply")
        cls.x, cls.o = x[o > 0.05], o[o > 0.05]
        cls.R = sg.read_surface(cls.x, cls.o, cls.cams, cls.images)
        cls.truth = Truth()

    def test_finds_the_surface(self):
        R, ok = self.R, self.R["valid"]
        before, after = (np.abs(self.truth.distance((R["layer"] + k * R["offset"][:, None] * R["normal"])[ok])).mean() for k in (0, 1))
        self.assertGreater(before, 1.8)
        self.assertLess(after, 0.3)

    def test_a_known_shift_comes_back(self):
        ok = self.R["valid"]
        x = self.x + (self.R["offset"] + 1.5)[:, None] * self.R["normal"]                   # 1.5 mm outside the surface that was found
        again = sg.read_surface(x[ok], self.o[ok], self.cams, self.images)
        d = again["offset"][again["valid"]]
        self.assertAlmostEqual(float(np.median(d)), -1.5, delta=0.15)

    def test_wrong_pairs_get_no_answer(self):
        """The command refuses if the images belong to other cameras."""
        with tempfile.TemporaryDirectory() as d:
            files = sg.match(self.cams, JAR / "renders")
            for a, b in zip(files, files[1:] + files[:1]):
                (Path(d) / a.name).write_bytes(b.read_bytes())
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                code = sg.main(["read", "--ply", str(JAR / "point_cloud.ply"), "--cameras", str(JAR / "cameras.json"), "--images", d, "--hold-out", "8"])
        self.assertEqual(code, 2)
        self.assertIn("NO ANSWER", text.getvalue())

    def test_ply(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.random.default_rng(0).normal(size=(20, 2)).astype(np.float32)
            sg.write_ply(Path(d) / "a.ply", x=a[:, 0], opacity=a[:, 1])
            p = sg.read_ply(Path(d) / "a.ply")
            np.testing.assert_array_equal(np.stack([p["x"], p["opacity"]], 1), a)


@unittest.skipUnless(importlib.util.find_spec("open3d"), "the mesh needs Open3D")
class Mesh(unittest.TestCase):
    def test_mesh_of_the_demo(self):
        """read and mesh together: the mesh lies 0.31 mm from the true surface of the jar, a mesh through the layer of the splats 1.91 mm."""
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            points, out = f"{d}/surface.ply", f"{d}/mesh.ply"
            sg.main(["read", "--ply", str(JAR / "point_cloud.ply"), "--cameras", str(JAR / "cameras.json"), "--images", str(JAR / "renders"), "--hold-out", "8", "--out", points])
            self.assertEqual(sg.main(["mesh", "--points", points, "--out", out]), 0)
            import open3d as o3d
            mesh, p = o3d.io.read_triangle_mesh(out), sg.read_ply(points)
        truth, off = Truth(), lambda m: float(np.abs(truth.distance(np.asarray(m.sample_points_uniformly(20000).points))).mean())
        y, n = (np.stack([p[k] for k in v], 1).astype(float) for v in (("x", "y", "z"), ("nx", "ny", "nz")))
        self.assertAlmostEqual(off(mesh), 0.31, delta=0.01)
        self.assertAlmostEqual(off(sg.poisson(y - p["offset"][:, None] * n, n)[0]), 1.91, delta=0.02)


class WrongInput(unittest.TestCase):
    """Files that do not fit get a message: no wrong number and no traceback."""

    READ = ["read", "--ply", JAR / "point_cloud.ply", "--cameras", JAR / "cameras.json", "--hold-out", 8, "--images"]
    WIDTH = ["width", "--cameras", CAMERAS, "--image", ROOT / "media" / "gt_000000.png"]

    def run_it(self, *words):
        """Exit code or last message, and the output."""
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                code = sg.main([str(w) for w in words])
            except SystemExit as e:
                code = e.code
        return code, out.getvalue() + err.getvalue()

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)

    def test_missing_files(self):
        for words in (["width", "--cameras", "nowhere.json", *self.WIDTH[3:]], [*self.READ, "nowhere"], ["mesh", "--points", "nowhere.ply", "--out", "m.ply"],
                      ["read", "--ply", "nowhere.ply", *self.READ[3:], JAR / "renders"], ["shift", "--photos", "nowhere.png", "--renders", "nowhere.png"]):
            code, _ = self.run_it(*words)
            self.assertIn("nowhere", str(code), words)

    def test_names(self):
        """Pairs by name, also in folders; by order only for images that are numbered; never with a part of the names."""
        cams = sg.split(sg.load_cameras(JAR / "cameras.json"), 8)
        for f in (JAR / "renders").iterdir():
            (self.folder / ("extra.png" if f.stem == "000001" else f.name)).write_bytes(f.read_bytes())
        code, _ = self.run_it(*self.READ, self.folder)
        self.assertIn("for 000001.", str(code))
        numbered = self.folder / "numbered"
        numbered.mkdir()
        for i in range(len(cams)):
            (numbered / f"{i:06d}.png").touch()                                            # render.py of 3DGS: the numbers are no names
        self.assertEqual([f.stem for f in sg.match(cams, numbered)], [f"{i:06d}" for i in range(42)])
        (numbered / "000041.png").unlink()
        self.assertIn("41 images for 42 cameras", self.run_it(*self.READ, numbered)[0])
        two = [dataclasses.replace(cams[0], name=sg.label(n)) for n in ("left/1.png", "right/1.png")]
        for c in two:
            (self.folder / "pairs" / c.name).parent.mkdir(parents=True)
            (self.folder / "pairs" / f"{c.name}.JPG").touch()
        self.assertEqual([f.parent.name for f in sg.match(two, self.folder / "pairs")], ["left", "right"])
        with self.assertRaisesRegex(SystemExit, "same name"):
            sg.match([two[0], two[0]], self.folder / "pairs")

    def test_depth_maps(self):
        """A depth map has the name and the folder of its image, and its shape."""
        np.save(self.folder / "a.npy", np.ones((1, 30, 40)))
        self.assertEqual(sg.depth_map(self.folder / "a.npy", (30, 40, 3)).shape, (30, 40))
        with self.assertRaisesRegex(SystemExit, "shape"):
            sg.depth_map(self.folder / "a.npy", (40, 30, 3))
        self.assertIn("000001.npy", str(self.run_it(*self.READ, JAR / "renders", "--depths", self.folder)[0]))

    def test_cropped_images(self):
        c = sg.load_cameras(JAR / "cameras.json")[0]
        self.assertEqual(c.resized(100, 75).cx, 50)
        with self.assertRaisesRegex(SystemExit, "190 x 150"):
            c.resized(190, 150)

    def test_lens_and_centre(self):
        """A camera file with lens distortion, one without the optical centre and one without the focal length."""
        line, one = "1 1 0 0 0 0 0 4 1 a.png\n\n", "1 0 0 0  0 1 0 0  0 0 1 4  0 0 0 1".split()
        for model, kind in (("OPENCV 800 600 900 900 400 300 0.1 0 0 0", "lens"), ("OPENCV 800 600 900 900 400 300 0 0 0 0", ""), ("SIMPLE_RADIAL 800 600 900 400 300 0.1", "lens"),
                            ("PINHOLE 800 600 900 900 400 300", "")):
            (self.folder / "cameras.txt").write_text(f"1 {model}\n")
            (self.folder / "images.txt").write_text(line)
            self.assertEqual(sg.load_cameras(self.folder)[0].note, kind, model)
        self.assertEqual(sg.load_cameras(CAMERAS)[0].note, "centre")
        self.assertIn("no optical centre", self.run_it(*self.WIDTH)[1])
        (self.folder / "other.json").write_text('[{"id": 0}]')
        for wrong in (self.WIDTH[4], self.folder / "other.json"):
            with self.assertRaisesRegex(SystemExit, "not a camera file"):
                sg.load_cameras(wrong)
        file = self.folder / "transforms.json"
        file.write_text(json.dumps(dict(w=800, h=600, frames=[dict(file_path="a", transform_matrix=np.array(one, float).reshape(4, 4).tolist())])))
        with self.assertRaisesRegex(SystemExit, "focal length"):
            sg.load_cameras(file)

    def test_width(self):
        """Lengths without a unit, photographs of two sizes, an image without texture, and cameras that look outwards."""
        code, text = self.run_it(*self.WIDTH, "--white-background", "--hold-out", 8, "--psnr", 29.1)
        self.assertEqual(code, 0)
        self.assertIn(f" {2.69 / UNIT:.3g} units", text)
        import cv2
        small, grey = self.folder / "small.png", self.folder / "grey.png"
        cv2.imwrite(str(small), cv2.resize(cv2.imread(str(self.WIDTH[4])), (400, 300)))
        cv2.imwrite(str(grey), np.full((600, 800, 3), 128, np.uint8))
        self.assertIn("different sizes", str(self.run_it(*self.WIDTH, small)[0]))
        self.assertIn("no texture", str(self.run_it(*self.WIDTH[:4], grey)[0]))
        cv2.imwrite(str(small), cv2.resize(cv2.imread(str(self.WIDTH[4])), (80, 60)))
        self.assertIn("smaller than 80 pixels", str(self.run_it(*self.WIDTH[:4], small)[0]))
        rows = json.loads(CAMERAS.read_text())
        for r in rows:
            r["rotation"] = (np.array(r["rotation"]) * (-1, 1, -1)).tolist()               # every camera turns its back
        (self.folder / "out.json").write_text(json.dumps(rows))
        self.assertIn("--point", str(self.run_it("width", "--cameras", self.folder / "out.json", *self.WIDTH[3:])[0]))

    def test_steps_without_a_measured_loss(self):
        """Zero or a negative loss is noise. No power law goes through it, so the answer stays open."""
        for loss in (0.0, -0.002):
            self.assertEqual(sg.feasible((0.02347, loss, 0.00545), (0.6932, 0.3261, 0.1761), 0.1, 0.06573)["answer"], "open")
        self.assertEqual(sg.feasible((0.1, 0.0, 0.07), (0.7, 0.3, 0.2), 0.1, 0.06)["answer"], "yes")        # the short trial meets both limits itself
        self.assertEqual(sg.feasible((0.1, 0.0, -0.01), (0.7, 0.3, 0.0), 0.1, 0.06)["answer"], "no")

    def test_shift(self):
        """Renderings that cannot be judged are counted, and a search range that is too small is named."""
        photo = sg.read_image(ROOT / "media" / "gt_000000.png")[0]
        import cv2
        far, empty = self.folder / "far.png", self.folder / "empty.png"
        cv2.imwrite(str(far), (255 * sg.moved(photo, 20, 0))[..., ::-1])
        cv2.imwrite(str(empty), np.full(photo.shape, 255, np.uint8))
        call = lambda *names: self.run_it("shift", "--photos", ROOT / "media" / "gt_000000.png", "--renders", *names)
        code, text = call(ROOT / "media" / "tsgs_000000.png", empty, empty)
        self.assertEqual(code, 2)
        self.assertIn("could not be judged", text)
        self.assertEqual(call(ROOT / "media" / "tsgs_000000.png", empty)[0], 0)
        code, text = call(far)
        self.assertEqual(code, 2)
        self.assertIn("--reach", text)
        self.assertIn("20.0 pixels beside", call(far, "--reach", 40)[1])

    def test_small_things(self):
        self.assertEqual(self.run_it(*self.READ[:-2], 1, "--images", JAR / "renders")[0], 2)              # --hold-out 1 would leave no view
        sg.write_ply(self.folder / "few.ply", x=np.zeros(9), y=np.zeros(9), z=np.arange(9.0))
        self.assertIn("only 9 splats", str(self.run_it("read", "--ply", self.folder / "few.ply", *self.READ[3:], JAR / "renders")[0]))
        sg.write_ply(self.folder / "new" / "a.ply", x=np.zeros(3))                            # the folder is made
        self.assertIn("no normals", str(self.run_it("mesh", "--points", self.folder / "new" / "a.ply", "--out", self.folder / "m.ply")[0]))
        self.assertIn("no normals", str(self.run_it("mesh", "--points", JAR / "point_cloud.ply", "--out", self.folder / "m.ply")[0]))     # 3DGS writes zeros
        self.assertIn(".stl", str(self.run_it("mesh", "--points", self.folder / "new" / "a.ply", "--out", self.folder / "m.abc")[0]))


class CommandLine(unittest.TestCase):
    def test_steps(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = sg.main("steps --small 0.02347 0.001017 0.00545 --large 0.6932 0.3261 0.1761 --max-loss 0.1 --min-gain 0.06573".split())
        self.assertEqual(code, 2)
        self.assertIn("ANSWER: open", text.getvalue())


if __name__ == "__main__":
    unittest.main()
