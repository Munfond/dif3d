from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .contracts import load_json, save_npz, write_manifest
from .dents import GENERATORS, benchmark_pair
from .pointio import POINT_SUFFIXES, read_annotation, read_points


DATASET_ALIASES = {
    "anomalyshapenet": "anomaly-shapenet",
    "real3d": "real3d-ad",
    "real3dad": "real3d-ad",
}
ROOTS = {
    "anomaly-shapenet": (
        "dataset/pcd", "pcd", "Anomaly-ShapeNet-v2/dataset/pcd",
        "AnomalyShapeNet/dataset/pcd", "datasets/AnomalyShapeNet/dataset/pcd",
    ),
    "real3d-ad": (
        "Real3D-AD-PCD", "Real3D/Real3D-AD-PCD",
        "datasets/Real3D/Real3D-AD-PCD", "Real3D-AD/Real3D-AD-PCD",
    ),
}


def dataset_name(name: str) -> str:
    key = name.lower().replace("-", "").replace("_", "")
    if key not in DATASET_ALIASES:
        raise ValueError(f"Unknown dataset {name}. Use AnomalyShapeNet or Real3D.")
    return DATASET_ALIASES[key]


def point_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in POINT_SUFFIXES)


def _layout_classes(root):
    if not root.is_dir():
        return []
    return sorted(
        path.name for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
        and ((path / "train").is_dir() or (path / "test").is_dir() or (path / "train_cut").is_dir())
    )


@dataclass(frozen=True)
class TestCloud:
    path: Path
    annotation: Path | None


@dataclass(frozen=True)
class DatasetLayout:
    dataset: str
    point_root: Path
    mesh_root: Path
    categories: tuple[str, ...]

    def normal_sources(self, category: str, train_folder: str) -> list[Path]:
        sources = point_files(self.point_root / category / train_folder)
        if sources:
            return sources
        if train_folder == "train":
            suffix = ".obj" if self.dataset == "anomaly-shapenet" else ".ply"
            sources = sorted(
                path for path in (self.mesh_root / category).glob(f"*{suffix}")
                if "template" in path.stem.lower() and path.is_file()
            )
        if not sources:
            raise ValueError(f"No normal train files for {category} in {self.point_root / category / train_folder}")
        return sources

    def test_cases(self, category: str) -> list[TestCloud]:
        category_root = self.point_root / category
        tag, gt_name = ("positive", "GT") if self.dataset == "anomaly-shapenet" else ("good", "gt")
        folder = category_root / gt_name
        if not folder.is_dir():
            folder = category_root / ("GT" if gt_name == "gt" else "gt")
        sources = point_files(category_root / "test")
        if not sources:
            raise ValueError(f"No test clouds in {category_root / 'test'}")
        cases = []
        for path in sources:
            annotation = None if tag in path.stem.lower() else folder / f"{path.stem}.txt"
            if annotation is not None and not annotation.is_file():
                raise ValueError(f"Missing GT for {path.name}: expected {annotation}")
            cases.append(TestCloud(path, annotation))
        if not any(sample.annotation is None for sample in cases):
            raise ValueError(f"No normal test stems containing {tag!r} for category {category}")
        if not any(sample.annotation is not None for sample in cases):
            raise ValueError(f"No annotated anomalous test scans for category {category}")
        return cases


def discover(dataset: str, data_root: Path, mesh_root: Path | None = None) -> DatasetLayout:
    dataset = dataset_name(dataset)
    base = data_root.expanduser().absolute()
    # Check the conventional paths before treating a generic folder as the point root.
    for possible in [*(base / child for child in ROOTS[dataset]), base]:
        categories = _layout_classes(possible)
        if categories:
            mesh_name = "obj" if dataset == "anomaly-shapenet" else "Real3D-AD-PLY"
            meshes = mesh_root.expanduser().absolute() if mesh_root else possible.parent / mesh_name
            return DatasetLayout(dataset, possible, meshes, tuple(categories))
    expected = "dataset/pcd/<category>/train" if dataset == "anomaly-shapenet" else "Real3D-AD-PCD/<category>/train"
    raise ValueError(f"Could not find {dataset} under {base}. Expected {expected} or its point-cloud root.")


def select_categories(layout: DatasetLayout, selected: list[str] | None) -> list[str]:
    if not selected or selected == ["all"]:
        return list(layout.categories)
    unknown = set(selected) - set(layout.categories)
    if unknown:
        raise ValueError(f"Unknown categories {sorted(unknown)}. Found {', '.join(layout.categories)}")
    return sorted(set(selected))


def inspect(layout, categories, train_folder):
    data = []
    for category in categories:
        normal_sources = layout.normal_sources(category, train_folder)
        cases = layout.test_cases(category)
        data.append({
            "category": category, "train_normal": len(normal_sources),
            "train_source_dir": str(normal_sources[0].parent),
            "test_normal": sum(item.annotation is None for item in cases),
            "test_anomaly": sum(item.annotation is not None for item in cases),
        })
    return {"dataset": layout.dataset, "point_root": str(layout.point_root), "categories": data}


def _file_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _bank_key(settings):
    data = json.dumps(settings, sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(data).hexdigest()[:20]


def _cached_manifest(path, key):
    if path.is_file():
        document = load_json(path)
        if document.get("bank_key") == key and all((path.parent / row["path"]).is_file() for row in document["rows"]):
            return len(document["rows"])
    return 0


def _counts(total, categories):
    each, remainder = divmod(total, len(categories))
    if each < 2:
        raise ValueError("Allocate at least two train and two validation patches per selected category")
    return {category: each + int(index < remainder) for index, category in enumerate(categories)}


def _template(path, patch_points):
    xyz = read_points(path)
    if len(xyz) < patch_points:
        raise ValueError(f"{path} contains {len(xyz)} points. Lower --patch-points below that count.")
    centered = xyz - xyz.mean(axis=0, dtype=np.float64)
    scale = float(np.quantile(np.linalg.norm(centered, axis=1), 0.95))
    if scale <= 1e-7:
        raise ValueError(f"Degenerate template {path}")
    centered = (centered / scale).astype(np.float32)
    return centered, cKDTree(centered)


def _sample_patch(xyz, tree, patch_points, is_clean, generator, rng):
    for _ in range(40):
        site = xyz[rng.integers(len(xyz))]
        index = tree.query(site, k=patch_points)[1]
        clean = xyz[index]
        if is_clean:
            return clean, clean, np.zeros(len(clean), dtype=bool)
        generated = benchmark_pair(clean, site, generator, rng)
        if generated is not None:
            observed, mask = generated
            return clean, observed, mask
    raise ValueError("Could not find a stable surface patch in 40 attempts. Try a smaller --patch-points.")


def prepare_training(layout, categories, train_folder, out, *, seed, generator, train_patches, val_patches, patch_points):
    if generator not in GENERATORS or patch_points < 33:
        raise ValueError("Choose a supported generator and at least 33 points per patch")
    counts = {"train": _counts(train_patches, categories), "val": _counts(val_patches, categories)}
    sources = {category: layout.normal_sources(category, train_folder) for category in categories}
    for category, files in sources.items():
        specimens = {path.stem.casefold() for path in files}
        if len(files) < 2 or len(specimens) != len(files) or len({path.resolve() for path in files}) != len(files):
            raise ValueError(f"{category} needs distinct normal specimens for train and validation")
    settings = {
        "version": 1, "dataset": layout.dataset, "train_folder": train_folder,
        "sources": {name: [_file_identity(p) for p in files] for name, files in sources.items()},
        "train_patches": train_patches, "val_patches": val_patches, "patch_points": patch_points,
        "seed": seed, "generator": generator, "validation": "last sorted normal specimen per category",
    }
    key = _bank_key(settings)
    manifest = out / "detector_bank.json"
    if total := _cached_manifest(manifest, key):
        return {"manifest": str(manifest), "patches": total, "cached": True}

    rng = np.random.default_rng(seed)
    rows = []
    for class_index, (category, files) in enumerate(sources.items()):
        for split, group in (("train", files[:-1]), ("val", files[-1:])):
            templates = [_template(path, patch_points) for path in group]
            for patch_index in range(counts[split][category]):
                source_index = patch_index % len(group)
                xyz, tree = templates[source_index]
                clean, observed, mask = _sample_patch(
                    xyz, tree, patch_points, patch_index % 4 == 0, generator, rng,
                )
                source = group[source_index]
                relative = f"benchmark-bank/{key}/{class_index:03d}/{split}/{patch_index:06d}.npz"
                annotated = np.ones(len(mask), dtype=bool)
                save_npz(out / relative, clean_xyz=clean, input_xyz=observed, mask=mask,
                         valid=annotated, corr_valid=annotated, point_id=np.arange(len(mask), dtype=np.int32))
                rows.append({
                    "id": f"{layout.dataset}:{category}:{split}:{patch_index:06d}",
                    "group_id": f"{layout.dataset}:{category}:train-source:{source.stem}",
                    "category": category, "split": split, "units": "normalized",
                    "path": relative, "object_label": int(mask.any()), "source": str(source),
                })
    write_manifest(manifest, rows, bank_key=key, **settings)
    return {"manifest": str(manifest), "train_patches": train_patches, "val_patches": val_patches, "categories": categories}


def prepare_test(layout, categories, out):
    cases = {category: layout.test_cases(category) for category in categories}
    settings = {
        "version": 1, "dataset": layout.dataset,
        "point_order": "normal cloud or annotated XYZ, matching PO3AD",
        "inputs": {
            category: [
                [_file_identity(case.path), _file_identity(case.annotation) if case.annotation else None]
                for case in group
            ]
            for category, group in cases.items()
        },
    }
    key = _bank_key(settings)
    manifest = out / "detector_test.json"
    if total := _cached_manifest(manifest, key):
        return {"manifest": str(manifest), "objects": total, "cached": True}

    rows = []
    for class_index, (category, group) in enumerate(cases.items()):
        for file_index, case in enumerate(group):
            if case.annotation is None:
                xyz = read_points(case.path)
                mask = np.zeros(len(xyz), dtype=bool)
            else:
                xyz, mask = read_annotation(case.annotation)
            relative = f"benchmark-test/{key}/{class_index:03d}/{file_index:06d}.npz"
            save_npz(out / relative, input_xyz=xyz, mask=mask, valid=np.ones(len(mask), dtype=bool))
            rows.append({
                "id": f"{layout.dataset}:{category}:test:{case.path.stem}",
                "group_id": f"{layout.dataset}:{category}:test:{case.path.stem}",
                "category": category, "split": "test", "units": "native",
                "path": relative, "object_label": int(case.annotation is not None),
                "source": str(case.annotation or case.path),
            })
    write_manifest(manifest, rows, bank_key=key, **settings)
    return {"manifest": str(manifest), "objects": len(rows), "categories": categories}
