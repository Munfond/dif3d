from __future__ import annotations

import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from scipy.spatial import cKDTree

from ad3d.benchmark import discover, select_categories
from ad3d.contracts import save_npz, write_manifest
from ad3d.pointio import read_points
from ad3d_residual.geometry.patch import DentPreset, build_chart, grid_uv, patch_arrays


def benchmark_objects(dataset, data_root, categories, train_folder="train"):
    layout = discover(dataset, data_root)
    items = []
    paths = set()
    for category in select_categories(layout, categories):
        for path in layout.normal_sources(category, train_folder):
            resolved = path.resolve()
            if resolved in paths:
                raise ValueError(f"Duplicate training specimen {path}")
            paths.add(resolved)
            items.append((f"{layout.dataset}:{category}:{path.stem}", category, path))
    return items


def fixture_objects(count):
    return [(f"fixture-{index:02d}", "fixture", None) for index in range(count)]


def _fixture(radius, rng):
    uv = grid_uv(51).reshape(-1, 2)
    uv += rng.normal(0, 0.004, uv.shape).astype(np.float32)
    xyz = np.column_stack((uv, -radius * (uv[:, 0]**2 + 0.7 * uv[:, 1]**2)))
    return xyz.astype(np.float32)


def _morphologies(count, rng):
    return [
        (
            DentPreset(float(rng.uniform(0.07, 0.17)), float(rng.uniform(0.55, 0.82)),
                       float(rng.uniform(0.36, 0.54)), float(rng.uniform(0, np.pi))),
            rng.uniform(-1, 1, size=5),
        )
        for _ in range(count)
    ]


def _morphology_depth(chart, preset, factors):
    uv = grid_uv(chart.valid.shape[0])
    base, r2 = preset.profile(uv)
    x, y = uv[..., 0], uv[..., 1]
    gate = np.maximum(1 - r2, 0)
    lean = 2 * (factors[0] * x + factors[1] * y) * gate**2
    rim = factors[2] * 0.6 * gate * np.exp(-((r2 - 0.65) / 0.16)**2)
    ripple = factors[3] * 0.3 * gate**2 * np.sin(12 * x + 8 * y)
    response = factors[4] * 0.35 * np.tanh(7 * chart.height) * gate**2
    return (base + preset.depth * (0.40 * lean + rim + ripple + response)).astype(np.float32)


def _choose_chart(xyz, tree, patch_points, grid_size, rng):
    for _ in range(40):
        center = xyz[int(rng.integers(len(xyz)))]
        indices = tree.query(center, k=min(patch_points, len(xyz)))[1]
        try:
            outward = center if np.linalg.norm(center) > 1e-6 else [0, 0, 1]
            return build_chart(xyz[indices], center, outward, grid_size=grid_size)
        except ValueError:
            continue
    raise ValueError("Could not find an adequately observed training chart after 40 sites")


def build_synthetic(objects, out: Path, settings, *, seed, morphologies, patch_points):
    if morphologies < 1 or patch_points < 64 or seed < 0:
        raise ValueError("Use positive morphology count, >=64 patch points and a nonnegative seed")
    minimum = max(settings.shots) + 1
    if len(objects) < 2 * minimum:
        raise ValueError(f"Use at least {2 * minimum} normal objects, or choose a config with fewer shots")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(objects))
    val_count = max(minimum, math.ceil(len(objects) * 0.25))
    val_count = min(val_count, len(objects) - minimum)
    val_indices = set(order[:val_count])
    designs = {part: _morphologies(morphologies, rng) for part in ("train", "val")}
    out.mkdir(parents=True, exist_ok=True)
    build = Path(mkdtemp(prefix="synthetic-", dir=out))
    records = []
    for i, (object_id, category, source) in enumerate(objects):
        xyz = read_points(source) if source else _fixture(0.025 + i * 0.014, rng)
        centered = xyz - xyz.mean(axis=0, dtype=np.float64)
        scale = float(np.quantile(np.linalg.norm(centered, axis=1), 0.95))
        if scale < 1e-7:
            raise ValueError(f"Degenerate normal object {object_id}")
        xyz = (centered / scale).astype(np.float32)
        tree = cKDTree(xyz)
        split = "val" if i in val_indices else "train"
        for j, (preset, coefficients) in enumerate(designs[split]):
            chart = _choose_chart(xyz, tree, patch_points, settings.grid_size, rng)
            depth = _morphology_depth(chart, preset, coefficients)
            path = build / f"{i:04d}-{j:03d}.npz"
            save_npz(path, **patch_arrays(chart, preset, depth))
            records.append({
                "id": f"{object_id}:{j}", "group_id": object_id, "category": category, "split": split,
                "units": "normalized", "path": str(path.relative_to(out)),
                "morphology": f"{split}:{j}", "preset": vars(preset), "has_truth": True,
            })
    manifest = out / "patches.json"
    write_manifest(manifest, records, grid_size=settings.grid_size, seed=seed, synthetic=True)
    return manifest
