import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ad3d.benchmark import discover, inspect, prepare_test, prepare_training
from ad3d.contracts import load_npz, read_detector_manifest
from ad3d.pointio import _lzf_decompress, read_points


def surface(bend=0.07):
    u, v = (axis.ravel() for axis in np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 20)))
    return np.column_stack([u, v, -bend * (u**2 + 0.2 * v**2)]).astype(np.float32)


def write_pcd(path, xyz, mode="ascii"):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"VERSION .7\nFIELDS z intensity x y\nSIZE 4 1 4 4\nTYPE F U F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {len(xyz)}\nHEIGHT 1\nPOINTS {len(xyz)}\nDATA {mode}\n"
    ).encode()
    fields = np.empty(len(xyz), dtype=[("z", "<f4"), ("i", "u1"), ("x", "<f4"), ("y", "<f4")])
    for i, name in enumerate("xyz"):
        fields[name] = xyz[:, i]
    fields["i"] = 139
    with path.open("wb") as stream:
        stream.write(header)
        if mode == "ascii":
            np.savetxt(stream, np.column_stack([fields[name] for name in ("z", "i", "x", "y")]), fmt="%.9g")
        elif mode == "binary":
            stream.write(fields.tobytes())
        else:
            raw = b"".join(fields[name].tobytes() for name in fields.dtype.names)
            blocks = [raw[i:i + 32] for i in range(0, len(raw), 32)]
            compressed = b"".join(bytes([len(chunk) - 1]) + chunk for chunk in blocks)
            stream.write(struct.pack("<II", len(compressed), len(raw)))
            stream.write(compressed)


def write_ply(path, xyz):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
        f"property float x\nproperty float y\nproperty float z\n"
        f"element face 0\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode()
    path.write_bytes(header + xyz.astype("<f4").tobytes())


def populate(root, dataset):
    asn = dataset == "AnomalyShapeNet"
    category = "cup0" if asn else "airplane"
    test = root / ("datasets/AnomalyShapeNet/dataset/pcd" if asn else "datasets/Real3D/Real3D-AD-PCD") / category
    xyz = surface()
    for i in range(3):
        template = surface(0.05 + 0.02 * i)
        if asn:
            write_pcd(test / "train" / f"template{i}.pcd", template)
        else:
            write_ply(root / "datasets/Real3D/Real3D-AD-PLY" / category / f"template{i}.ply", template)
    write_pcd(test / "test" / f"{category}_{'positive' if asn else 'good'}0.pcd", xyz, mode="binary")
    marked = (xyz[:, 0]**2 + xyz[:, 1]**2 < 0.25)
    damaged = xyz.copy()
    damaged[marked, 2] -= 0.14
    stem = category + "_dent001"
    write_pcd(test / "test" / f"{stem}.pcd", damaged[::-1][::2], mode="binary_compressed")
    annotation = test / ("GT" if asn else "gt") / f"{stem}.txt"
    annotation.parent.mkdir()
    np.savetxt(annotation, np.column_stack((damaged, marked)), delimiter="," if asn else " ", fmt="%.9g")
    return category, damaged, marked


class BenchmarkTests(unittest.TestCase):
    def test_pcd_and_lzf_conventions(self):
        self.assertEqual(_lzf_decompress(b"\x02abc\x80\x02", 9), b"abcabcabc")
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            original = surface()
            for mode in ("ascii", "binary", "binary_compressed"):
                sample = base / f"{mode}.pcd"
                write_pcd(sample, original, mode)
                np.testing.assert_array_equal(read_points(sample), original)

    def test_gt_order_and_bank_splits(self):
        for name in ("AnomalyShapeNet", "Real3D"):
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                category, original, mask = populate(root, name)
                layout = discover(name, root)
                counts = inspect(layout, [category], "train")["categories"][0]
                self.assertEqual((counts["train_normal"], counts["test_normal"], counts["test_anomaly"]), (3, 1, 1))
                out = root / "prepared"
                prepare_test(layout, [category], out)
                rows = read_detector_manifest(out / "detector_test.json", {"test"})
                row = next(row for row in rows if row["object_label"])
                data = load_npz(out / row["path"])
                np.testing.assert_array_equal(data["input_xyz"], original)
                np.testing.assert_array_equal(data["mask"], mask)
                banks = []
                for mode in ("dent", "normal-offset"):
                    dest = out / mode
                    options = dict(
                        seed=42, generator=mode, train_patches=8, val_patches=4, patch_points=96,
                    )
                    prepare_training(layout, [category], "train", dest, **options)
                    self.assertTrue(prepare_training(layout, [category], "train", dest, **options)["cached"])
                    bank = read_detector_manifest(dest / "detector_bank.json", {"train", "val"})
                    self.assertEqual(len(bank), 12)
                    self.assertEqual(len({row["group_id"] for row in bank if row["split"] == "val"}), 1)
                    banks.append([(row["id"], load_npz(dest / row["path"])["clean_xyz"]) for row in bank])
                for (id_a, clean_a), (id_b, clean_b) in zip(*banks):
                    self.assertEqual(id_a, id_b)
                    np.testing.assert_array_equal(clean_a, clean_b)

    def test_native_cli_train_eval_both_layouts(self):
        for name in ("AnomalyShapeNet", "Real3D"):
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                category, _, _ = populate(root, name)
                out = root / "run"
                result = subprocess.run(
                    [
                        sys.executable, "-m", "ad3d", "train-benchmark", "--dataset", name,
                        "--data-root", str(root), "--categories", category,
                        "--model", "gbdt", "--iterations", "4", "--eval",
                        "--train-patches", "12", "--val-patches", "4", "--patch-points", "96",
                        "--out", str(out),
                    ],
                    capture_output=True, text=True, env={**os.environ, "LOKY_MAX_CPU_COUNT": "2"}, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                summary = json.loads(result.stdout)
                self.assertTrue((out / "detector.joblib").is_file())
                report = json.loads((out / "eval" / "metrics.json").read_text())
                self.assertEqual(report["categories"][category]["P"]["n"], 840)
                self.assertIsNotNone(summary["metrics"]["macro"]["P-AP"])

    def test_upstream_launcher_dispatches_generator_and_flags(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            category, _, _ = populate(base, "AnomalyShapeNet")
            meshes = base / "datasets/AnomalyShapeNet/dataset/obj" / category
            meshes.mkdir(parents=True)
            (meshes / "template0.obj").write_text("v 0 0 0\n", encoding="utf-8")
            repo = base / "upstream"
            module = repo / "datasets/AnomalyShapeNet/dataset_preprocess.py"
            module.parent.mkdir(parents=True)
            module.write_text(
                "class Dataset:\n    def generate_pseudo_anomaly(self, points, normals, center):\n"
                "        return points\n",
                encoding="utf-8",
            )
            (repo / "train.py").write_text(
                "import json, os, sys\nfrom pathlib import Path\nimport numpy as np\n"
                "from datasets.AnomalyShapeNet.dataset_preprocess import Dataset\n"
                "x, y = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))\n"
                "p = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]).astype('float32')\n"
                "n = np.tile([0., 0., 1.], (len(p), 1))\n"
                "q = Dataset().generate_pseudo_anomaly(p, n, np.zeros(3))\n"
                "linked = Path('datasets/AnomalyShapeNet/dataset/obj/cup0/template0.obj').is_file()\n"
                "print(json.dumps({'moved': bool(np.any(q != p)), 'flags': sys.argv[1:], 'linked': linked, "
                "'gpu': os.environ['CUDA_VISIBLE_DEVICES']}))\n",
                encoding="utf-8",
            )
            for generator in ("norm-as", "dent"):
                result = subprocess.run(
                    [sys.executable, "-m", "ad3d.po3ad_runner", "train", "--repo", str(repo),
                     "--dataset", "AnomalyShapeNet", "--data-root", str(base), "--category", category,
                     "--generator", generator, "--gpu-id", "1", "--epochs", "1", "--batch", "1",
                     "--data-repeat", "1", "--out", str(base / generator)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(result.stdout)
                self.assertEqual(data["moved"], generator == "dent")
                self.assertTrue(data["linked"])
                self.assertEqual(data["gpu"], "1")
                self.assertEqual(data["flags"][data["flags"].index("--epochs") + 1], "2")


if __name__ == "__main__":
    unittest.main()
