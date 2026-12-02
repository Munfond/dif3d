import tempfile
import unittest
from pathlib import Path

import numpy as np

from ad3d.contracts import read_manifest, write_manifest
from ad3d.detector import geometry_features
from ad3d.fixtures import make_patch
from ad3d.forward import Action, geometric_depth, match_depth, paired_cloud, severity, weighted_quantile
from ad3d.metrics import statistic


class PipelineContracts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.patch = make_patch(self.rng, (0.04, 0.0))
        self.action = Action(11, 4, 0.8, 0.8)

    def test_depth_sign_and_alignment(self):
        depth = geometric_depth(self.patch, self.action)
        case = paired_cloud(self.patch, depth, 0.035, self.rng, noise_mm=0.025)
        offset = case["input_xyz"] - case["clean_xyz"]
        normal_depth = -(offset * self.patch.normals).sum(axis=1)
        np.testing.assert_allclose(normal_depth, depth, atol=2e-6)
        np.testing.assert_array_equal(case["mask"], depth > 0.035)
        np.testing.assert_array_equal(offset[depth == 0], 0)

    def test_fixed_core_and_unreachable_severity(self):
        previous = 0
        for target in (0.24, 0.38, 0.52):
            action, depth, status = match_depth(
                self.patch, self.action, geometric_depth, target, core_mm=2, tolerance_mm=0.02,
            )
            self.assertEqual(status, "ok")
            self.assertAlmostEqual(severity(self.patch, depth, 2), target, delta=0.02)
            self.assertGreater(action.travel, previous)
            previous = action.travel
        action, _, status = match_depth(
            self.patch, self.action, geometric_depth, 4.0, core_mm=2, tolerance_mm=0.02,
        )
        self.assertEqual(status, "unreachable")
        self.assertIsNone(action)

    def test_weighted_quantile(self):
        self.assertEqual(weighted_quantile(np.array([1., 6., 3.]), np.array([1., 8., 1.]), 0.5), 6)

    def test_graph_matches_point_indices(self):
        xyz = self.patch.xyz
        _, features, graph, _ = geometry_features(xyz)
        self.assertEqual(features.shape, (len(xyz), 15))
        self.assertEqual(graph.shape, (len(xyz), 16))
        self.assertFalse((graph == np.arange(len(xyz))[:, None]).any())
        _, rotated, _, _ = geometry_features(xyz[:, [1, 0, 2]] + [3, -5, 9])
        np.testing.assert_allclose(features, rotated, atol=1e-6)

    def test_group_leakage_detected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "manifest.json"
            row = {"group_id": "plate-A", "category": "coupon", "units": "mm", "path": "plate.npz"}
            write_manifest(path, [{**row, "id": "A1", "split": "train"}, {**row, "id": "A2", "split": "val"}])
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                read_manifest(path, {"train", "val"})

    def test_pr_integrals_are_explicit(self):
        result = statistic([0, 1, 0, 0], [0.5, 0.5, 0.5, 0.5])
        self.assertEqual(result["AP"], 0.25)
        self.assertEqual(result["AUPR_trap"], 0.625)
        self.assertIsNone(statistic([0, 0], [0., 0.])["AUROC"])


if __name__ == "__main__":
    unittest.main()
