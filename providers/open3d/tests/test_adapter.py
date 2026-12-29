"""Provider tests for the open3d adapter."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import open3d as o3d

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
RING = os.path.join(ROOT, "conformance", "fixtures", "pointcloud", "ring.ply")      # a torus, radii 1 and 0.4


class ReconstructTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def invoke(self, path=RING, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "3d.pointcloud.reconstruct-surface@1", "inputs": {"cloud": {"path": path}},
            "settings": {"detail": 6, "fill_gaps": False, "format": "ply", **settings}, "output_dir": out_dir}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        lines = done.stdout.splitlines()
        self.assertEqual(len(lines), 1, done.stdout + done.stderr)       # nothing but the reply on stdout
        return json.loads(lines[0])

    def mesh(self, reply):
        self.assertIn("result", reply, reply)
        return o3d.io.read_triangle_mesh(reply["result"]["outputs"]["mesh"]["path"])

    def scan(self, name, points):
        path = os.path.join(self.tmp, name)
        o3d.io.write_point_cloud(path, o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)))
        return path

    def test_a_ring_keeps_its_shape_size_hole_and_colours(self):
        mesh = self.mesh(self.invoke(detail=7))
        self.assertEqual(mesh.euler_poincare_characteristic(), 0)       # one hole through the middle
        self.assertAlmostEqual(mesh.get_volume(), 2 * np.pi ** 2 * 0.4 ** 2, delta=0.1)      # and right side out
        points, colors = np.asarray(mesh.vertices), np.asarray(mesh.vertex_colors)
        off = np.abs(np.hypot(np.hypot(points[:, 0], points[:, 1]) - 1, points[:, 2]) - 0.4)
        self.assertLess(off.max(), 0.05)
        red = 0.5 + 0.5 * np.cos(np.arctan2(points[:, 1], points[:, 0]))
        self.assertLess(np.abs(colors[:, 0] - red).mean(), 0.05)

    def test_gaps_stay_open_unless_asked(self):
        points = np.asarray(o3d.io.read_point_cloud(RING).points)
        half = self.scan("half.ply", points[points[:, 0] > 0])
        left_open, filled = self.mesh(self.invoke(half)), self.mesh(self.invoke(half, fill_gaps=True))
        self.assertGreater(np.asarray(left_open.vertices)[:, 0].min(), -0.2)
        self.assertFalse(left_open.is_edge_manifold(allow_boundary_edges=False))
        self.assertTrue(filled.is_edge_manifold(allow_boundary_edges=False))

    def test_same_scan_same_file(self):
        for fmt in ("glb", "obj", "stl", "ply"):
            files = [self.invoke(format=fmt)["result"]["outputs"]["mesh"]["path"] for _ in range(2)]
            with open(files[0], "rb") as a, open(files[1], "rb") as b:
                self.assertEqual(a.read(), b.read(), fmt)

    def test_other_scan_formats(self):
        points = np.asarray(o3d.io.read_point_cloud(RING).points)
        for ext in ("pcd", "xyz", "pts"):
            with self.subTest(ext):
                self.assertGreater(len(self.mesh(self.invoke(self.scan(f"ring.{ext}", points))).triangles), 100)

    def test_unusable_scans_say_why(self):
        few = self.scan("few.ply", np.eye(3))
        self.assertIn("too few", self.invoke(few)["error"]["message"])
        splat = os.path.join(self.tmp, "splat.ply")
        with open(splat, "w", encoding="ascii") as f:
            f.write("ply\nformat ascii 1.0\nelement vertex 1\n" + "".join(
                f"property float {name}\n" for name in ("x", "y", "z", "f_dc_0", "rot_0")) + "end_header\n0 0 0 0 0\n")
        self.assertIn("Gaussian splat", self.invoke(splat)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
