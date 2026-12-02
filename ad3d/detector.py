from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .contracts import (
    atomic_write, digest, load_detection_case, load_npz, observation_xyz, read_detector_manifest, resolve, save_json, save_npz,
)
from .metrics import summarize, top_fraction


def geometry_features(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return normalized XYZ, 15 local descriptors, k=16 graph and spatial scale."""
    centered = xyz.astype(np.float64) - xyz.mean(axis=0, dtype=np.float64)
    scale = float(np.quantile(np.linalg.norm(centered, axis=1), 0.95))
    if scale < 1e-7:
        raise ValueError("Point cloud has degenerate spatial extent")
    p = centered / scale
    count = len(p)
    neighborhoods = min(count - 1, 32)
    distances, indices = cKDTree(p).query(p, k=neighborhoods + 1)
    # Explicitly exclude the center even if nearest-neighbor ties change its rank.
    self_index = indices == np.arange(count)[:, None]
    order = np.argsort(self_index, axis=1, kind="stable")[:, :neighborhoods]
    indices = np.take_along_axis(indices, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    descriptors = []
    for k in (8, 16, 32):
        width = min(k, neighborhoods)
        q = p[indices[:, :width]]
        center = q.mean(axis=1)
        local = q - center[:, None]
        covariance = np.einsum("nki,nkj->nij", local, local) / width
        values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, :, 0]
        trace = np.clip(values.sum(axis=1), 1e-12, None)
        height = np.abs(np.einsum("ni,ni->n", p - center, normal))
        descriptors.extend([
            height * 20, np.clip(values[:, 0], 0, None) / trace,
            values[:, 1] / trace, np.sqrt(trace), distances[:, width - 1],
        ])
    return (
        p.astype(np.float32), np.column_stack(descriptors).astype(np.float32),
        indices[:, :min(16, neighborhoods)].astype(np.int64), scale,
    )


def evaluate_rows(rows, manifest, scorer, fraction, *, output=None):
    records = []
    predictions = []
    for index, row in enumerate(rows):
        data = load_detection_case(resolve(manifest, row["path"]))
        score = np.asarray(scorer(data["input_xyz"]), dtype=np.float32)
        obj_score = top_fraction(score, fraction)
        records.append((row, data["mask"], data["valid"], score, obj_score))
        if output is not None:
            file = f"predictions/{index:06d}.npz"
            save_npz(output / file, score=score, mask=data["mask"], valid=data["valid"])
            predictions.append({"id": row["id"], "group_id": row["group_id"], "score": obj_score, "path": file})
    summary = summarize(records)
    if output is not None:
        save_json(output / "index.json", predictions)
    return summary


def train_cpu(manifest: Path, checkpoint: Path, *, seed: int, iterations: int, fraction: float) -> dict:
    rows = read_detector_manifest(manifest, {"train", "val"})
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Detector requires separate train and validation groups")
    features, masks = [], []
    for row in train_rows:
        data = load_detection_case(resolve(manifest, row["path"]))
        local = geometry_features(data["input_xyz"])[1]
        features.append(local[data["valid"]])
        masks.append(data["mask"][data["valid"]])
    y = np.concatenate(masks)
    if not 0 < y.sum() < len(y):
        raise ValueError("Detector training requires both positive and negative points")
    positive_weight = float(np.clip(np.sqrt((~y).sum() / y.sum()), 1, 10))
    model = HistGradientBoostingClassifier(
        max_iter=iterations, max_leaf_nodes=31, learning_rate=0.10, min_samples_leaf=30,
        l2_regularization=0.5, early_stopping=False, random_state=seed,
    )
    with threadpool_limits(limits=2):
        model.fit(np.concatenate(features), y, sample_weight=np.where(y, positive_weight, 1.0))
        scores = evaluate_rows(val_rows, manifest, lambda xyz: model.predict_proba(geometry_features(xyz)[1])[:, 1], fraction)
    metadata = {
        "architecture": "gbdt-local-geometry", "train_cases": len(train_rows), "val_cases": len(val_rows),
        "training_groups": sorted({row["group_id"] for row in rows}), "manifest_sha256": digest(manifest),
        "seed": seed, "iterations": iterations, "positive_weight": positive_weight, "top_fraction": fraction,
        "val": scores,
    }
    atomic_write(checkpoint, lambda stream: joblib.dump({"model": model, "metadata": metadata}, stream))
    save_json(checkpoint.with_suffix(".metrics.json"), metadata)
    return metadata


def restore_cpu(checkpoint: Path):
    saved = joblib.load(checkpoint)

    def score(xyz):
        return saved["model"].predict_proba(geometry_features(xyz)[1])[:, 1]

    return score, saved["metadata"]


def evaluate_cpu(manifest: Path, checkpoint: Path, out: Path) -> dict:
    rows = read_detector_manifest(manifest, {"test"})
    score, metadata = restore_cpu(checkpoint)
    if set(metadata["training_groups"]) & {row["group_id"] for row in rows}:
        raise ValueError("Detector train/validation specimens overlap test specimens")
    with threadpool_limits(limits=2):
        result = evaluate_rows(rows, manifest, score, metadata["top_fraction"], output=out)
    result.update(
        checkpoint_sha256=digest(checkpoint), test_manifest_sha256=digest(manifest),
        seed=metadata["seed"], architecture=metadata["architecture"], top_fraction=metadata["top_fraction"],
    )
    save_json(out / "metrics.json", result)
    return result


def predict_one(input_path: Path, output: Path, scorer, fraction: float) -> dict:
    xyz = observation_xyz(load_npz(input_path))
    with threadpool_limits(limits=2):
        point_scores = np.asarray(scorer(xyz), dtype=np.float32)
    if point_scores.shape != (len(xyz),) or not np.isfinite(point_scores).all():
        raise ValueError("Detector needs a finite prediction for every observed point")
    object_score = top_fraction(point_scores, fraction)
    save_npz(output, point_score=point_scores, object_score=np.array(object_score))
    return {"points": len(xyz), "object_score": object_score, "prediction_file": str(output)}
