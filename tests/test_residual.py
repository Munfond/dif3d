import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ad3d.contracts import load_npz, read_detector_manifest, read_manifest, resolve, save_npz
from ad3d_residual.configs.settings import Settings
from ad3d_residual.data.episodes import Episodes, SPLITS, UNITS, episode_arrays
from ad3d_residual.evaluation.metrics import evaluate, generate
from ad3d_residual.evaluation.po3ad import collate_offsets, export_bank
from ad3d_residual.geometry.patch import align_corresponding, build_chart, signed_depth
from ad3d_residual.synthetic.build import build_synthetic, fixture_objects


class ResidualPipelineTests(unittest.TestCase):
    def test_paired_alignment_and_signed_inward_depth(self):
        x, y = np.meshgrid(np.linspace(-1, 1, 23), np.linspace(-1, 1, 23))
        clean = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        center = (clean[:, 0]**2 + clean[:, 1]**2) < 0.27**2
        modified = clean.copy()
        modified[center, 2] -= 0.1
        angle = 0.7
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        observed = modified @ rotation + [1, 2, 3]
        np.testing.assert_allclose(align_corresponding(observed, clean, ~center), modified, atol=1e-6)
        chart = build_chart(clean, [0, 0, 0], [0, 0, 1], grid_size=32)
        depth = signed_depth(chart, observed, stable=~center)
        self.assertGreater(depth.max(), 0.08)
        self.assertGreaterEqual(depth.min(), -1e-6)

    def test_episode_splits_shots_and_no_query_truth_in_conditions(self):
        settings = replace(Settings.load(smoke=True), shots=[1, 3, 5])
        with tempfile.TemporaryDirectory() as directory:
            manifest = build_synthetic(
                fixture_objects(12), Path(directory), settings, seed=42, morphologies=1, patch_points=384,
            )
            rows = read_manifest(manifest, SPLITS, UNITS)
            train_groups = {row["group_id"] for row in rows if row["split"] == "train"}
            val_groups = {row["group_id"] for row in rows if row["split"] == "val"}
            self.assertFalse(train_groups & val_groups)
            for k in settings.shots:
                episode = Episodes(manifest, "val", settings, shots=k, seed=0, count=1)
                row, refs, query, patches = episode.sample(0)
                self.assertEqual(len({ref["group_id"] for ref in refs}), k)
                self.assertTrue(all(ref["group_id"] != row["group_id"] for ref in refs))
                condition, features, mask, _ = episode_arrays(query, patches, settings)
                changed = {**query, "depth": np.zeros_like(query["depth"])}
                np.testing.assert_array_equal(condition, episode_arrays(changed, patches, settings)[0])
                self.assertEqual(mask.sum(), k)
                self.assertTrue(np.all(features[k:] == 0))

    def test_resample_copy_and_bank(self):
        settings = Settings.load(smoke=True)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest = build_synthetic(fixture_objects(8), out / "patches", settings,
                                       seed=42, morphologies=1, patch_points=384)
            predictions = [
                generate(manifest, out / split, settings, method="resample", model=None,
                         split=split, shots=1, count=2, draws=2, seed=41)
                for split in ("train", "val")
            ]
            result = evaluate(manifest, predictions[1], out / "metrics.json", settings)
            self.assertAlmostEqual(result["summary"]["near_copy"], 1)
            self.assertEqual(result["summary"]["outside_mask_max_offset"], 0)
            bank = export_bank(predictions, out / "bank")
            records = read_detector_manifest(bank, {"train", "val"})
            self.assertEqual(len(records), 16)
            for row in records:
                pair = load_npz(resolve(bank, row["path"]))
                np.testing.assert_array_equal(pair["input_xyz"][~pair["mask"]], pair["clean_xyz"][~pair["mask"]])

    def test_po3ad_batch_indices_and_offsets(self):
        class Array(np.ndarray):
            def float(self):
                return self.astype(np.float32)

        def quantize(xyz, features, *, quantization_size, **unused):
            voxel = np.floor(xyz / quantization_size).astype(np.int32)
            unique, positions, inverse = np.unique(voxel, axis=0, return_index=True, return_inverse=True)
            return unique, features[positions], positions, inverse

        def collate(coords, features):
            packed = [np.column_stack((np.full(len(x), i), x)) for i, x in enumerate(coords)]
            return np.concatenate(packed), np.concatenate(features)

        torch = SimpleNamespace(as_tensor=np.asarray, int32=np.int32, float32=np.float32, long=np.int64,
                                from_numpy=lambda x: x.view(Array), cat=np.concatenate, tensor=np.asarray)
        minkowski = SimpleNamespace(utils=SimpleNamespace(sparse_quantize=quantize, sparse_collate=collate))
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.npz", Path(directory) / "b.npz"
            observed = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.2, 0, 0], [0.21, 0, 0]], dtype=np.float32)
            for path, offset in ((a, 0.1), (b, 0.2)):
                save_npz(path, input_xyz=observed, clean_xyz=observed + [0, 0, offset],
                         mask=np.ones(4, dtype=bool), valid=np.ones(4, dtype=bool), corr_valid=np.ones(4, dtype=bool))
            sample = collate_offsets([a, b], 0.1, minkowski, torch)
            np.testing.assert_array_equal(sample["v2p_index"], [0, 0, 1, 1, 2, 2, 3, 3])
            np.testing.assert_array_equal(sample["batch_count"], [0, 4, 8])
            np.testing.assert_allclose(sample["batch_offset"][:, 2], [-0.1] * 4 + [-0.2] * 4)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch is not installed")
    def test_diffusion_train_and_sample_cpu(self):
        import torch
        from ad3d_residual.models.train import Predictor, train

        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        settings = Settings.load(smoke=True)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest = build_synthetic(fixture_objects(8), out / "patches", settings,
                                       seed=42, morphologies=1, patch_points=384)
            status = train(manifest, out / "weights", settings, seed=42, workers=0, device_name="cpu", resume=None)
            model = Predictor(Path(status["checkpoint"]), "cpu")
            episodes = Episodes(manifest, "val", settings, seed=42, count=1, shots=1)
            _, _, query, refs = episodes.sample(0)
            samples = model(query, refs, seed=42)
            self.assertEqual(samples.shape, (settings.grid_size, settings.grid_size))
            self.assertTrue(np.isfinite(samples).all())
            self.assertTrue(np.all(samples[~query["support"]] == 0))


if __name__ == "__main__":
    unittest.main()
