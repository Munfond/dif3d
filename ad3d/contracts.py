from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_json(path: Path, document) -> None:
    payload = json.dumps(document, indent=2, allow_nan=False).encode("utf-8")
    atomic_write(path, lambda stream: stream.write(payload + b"\n"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_npz(path: Path, **arrays) -> None:
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def resolve(manifest: Path, relative: str) -> Path:
    return (manifest.parent / relative).resolve()


def read_manifest(path: Path, allowed_splits: set[str], allowed_units=frozenset({"mm"})) -> list[dict]:
    document = load_json(path)
    if document.get("schema_version") != 1 or not isinstance(document.get("rows"), list):
        raise ValueError(f"Expected manifest schema_version 1 and rows in {path}")
    rows = document["rows"]
    if not rows:
        raise ValueError(f"Empty manifest {path}")
    ids = set()
    group_splits = {}
    for row in rows:
        for field in ("id", "group_id", "category", "path", "split"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"Manifest row needs a nonempty {field}: {row}")
        if row["split"] not in allowed_splits or row.get("units") not in allowed_units:
            raise ValueError(f"Unsupported split or unit for row {row['id']}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate row ID {row['id']}")
        ids.add(row["id"])
        split = group_splits.setdefault(row["group_id"], row["split"])
        if split != row["split"]:
            raise ValueError(f"Group crosses splits: {row['group_id']}")
    return rows


def read_detector_manifest(path: Path, allowed_splits: set[str]) -> list[dict]:
    return read_manifest(path, allowed_splits, {"mm", "native", "normalized"})


def write_manifest(path: Path, rows: list[dict], **metadata) -> None:
    save_json(path, {"schema_version": 1, "rows": rows, **metadata})


def relative_to_manifest(path: Path, manifest: Path) -> str:
    return os.path.relpath(path.resolve(), manifest.parent.resolve())


@dataclass(frozen=True)
class Patch:
    xyz: np.ndarray
    uv: np.ndarray
    normals: np.ndarray
    area: np.ndarray
    curvature: np.ndarray
    context: np.ndarray

    @classmethod
    def from_arrays(cls, arrays: dict) -> Patch:
        patch = cls(*(np.asarray(arrays[key], dtype=np.float64) for key in (
            "xyz", "uv", "normals", "area", "curvature", "context"
        )))
        count = len(patch.xyz)
        expected = ((count, 3), (count, 2), (count, 3), (count,), (2,), (5,))
        if count < 4 or any(
            value.shape != size or not np.isfinite(value).all()
            for value, size in zip(patch.arrays().values(), expected)
        ):
            raise ValueError("Invalid patch array shape or values")
        if np.any(patch.area <= 0) or not np.allclose(np.linalg.norm(patch.normals, axis=1), 1, atol=1e-4):
            raise ValueError("Area weights must be positive and normals must be unit vectors")
        if np.any(patch.normals[:, 2] <= 0):
            raise ValueError("Patch requires an outward height-field side with positive normal z")
        return patch

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "xyz": self.xyz,
            "uv": self.uv,
            "normals": self.normals,
            "area": self.area,
            "curvature": self.curvature,
            "context": self.context,
        }


def observation(arrays: dict, count: int) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(arrays["depth"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool)
    if depth.shape != (count,) or valid.shape != (count,) or not valid.any():
        raise ValueError("Invalid depth or visibility shape")
    if not np.isfinite(depth[valid]).all():
        raise ValueError("Non-finite valid depth measurement")
    return depth, valid


def observation_xyz(arrays: dict) -> np.ndarray:
    xyz = np.asarray(arrays["input_xyz"], dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 4 or not np.isfinite(xyz).all():
        raise ValueError("input_xyz must be a finite N × 3 array with at least four points")
    return xyz


def load_detection_case(path: Path, *, require_pair: bool = False) -> dict:
    arrays = load_npz(path)
    xyz = observation_xyz(arrays)
    mask = np.asarray(arrays["mask"])
    valid = np.asarray(arrays["valid"], dtype=bool)
    count = len(xyz)
    if (mask.shape != (count,) or not np.isin(mask, [0, 1]).all()
            or valid.shape != (count,) or not valid.any()):
        raise ValueError(f"Invalid point cloud, annotation or visibility in {path}")
    data = {"input_xyz": xyz, "mask": mask.astype(bool), "valid": valid}
    if require_pair:
        clean = np.asarray(arrays["clean_xyz"], dtype=np.float32)
        corr = np.asarray(arrays["corr_valid"], dtype=bool)
        if clean.shape != xyz.shape or corr.shape != valid.shape or not np.isfinite(clean[corr]).all():
            raise ValueError(f"Invalid paired coordinates in {path}")
        data.update(clean_xyz=clean, corr_valid=corr)
    return data
