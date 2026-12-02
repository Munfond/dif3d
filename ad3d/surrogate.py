from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .contracts import Patch, atomic_write, digest, load_npz, observation, read_manifest, resolve, save_json
from .forward import Action, features, geometric_depth


class ResidualSurrogate:
    def __init__(self, model):
        self.model = model

    def __call__(self, patch, action):
        if action.travel == 0:
            return np.zeros(len(patch.xyz))
        x, base, gate = features(patch, action)
        interior = gate > 0
        correction = np.zeros(len(base))
        if interior.any():
            correction[interior] = self.model.predict(x[interior])
        return base + gate * correction


def train(manifest: Path, checkpoint: Path, *, seed: int, iterations: int) -> dict:
    rows = read_manifest(manifest, {"train", "val"})
    groups = {split: [row for row in rows if row["split"] == split] for split in ("train", "val")}
    if not all(groups.values()):
        raise ValueError("Surrogate training requires separate train and val simulation groups")
    x, y, sample_weights = [], [], []
    for row in groups["train"]:
        arrays = load_npz(resolve(manifest, row["path"]))
        patch = Patch.from_arrays(arrays)
        depth, valid = observation(arrays, len(patch.xyz))
        action = Action.from_array(arrays["action"])
        design, base, gate = features(patch, action)
        use = valid & (gate >= 0.15)
        if not use.any():
            raise ValueError(f"No supported training points in {row['id']}")
        weight = np.where(np.abs(depth[use]) >= 0.035, 5., 1.) * patch.area[use] * gate[use]
        x.append(design[use])
        y.append((depth[use] - base[use]) / gate[use])
        sample_weights.append(weight / weight.sum())
    weight = np.concatenate(sample_weights)
    regressor = HistGradientBoostingRegressor(
        loss="absolute_error", max_leaf_nodes=31, max_iter=iterations, learning_rate=0.10,
        min_samples_leaf=20, l2_regularization=0.1, early_stopping=False, random_state=seed,
    )
    with threadpool_limits(limits=2):
        regressor.fit(np.concatenate(x), np.concatenate(y), sample_weight=weight / weight.mean())
    model = ResidualSurrogate(regressor)
    errors = []
    with threadpool_limits(limits=1):
        for row in groups["val"]:
            arrays = load_npz(resolve(manifest, row["path"]))
            patch = Patch.from_arrays(arrays)
            depth, valid = observation(arrays, len(patch.xyz))
            action = Action.from_array(arrays["action"])
            use = valid & (np.linalg.norm(patch.uv, axis=1) <= 8)
            if not use.any():
                raise ValueError(f"No observed validation points in {row['id']}")
            errors.append([
                np.average(np.abs(prediction(patch, action)[use] - depth[use]), weights=patch.area[use])
                for prediction in (geometric_depth, model)
            ])
    baseline, learned = np.mean(errors, axis=0)
    summary = {
        "val_geometric_mae_mm": float(baseline), "val_surrogate_mae_mm": float(learned),
        "train_cases": len(groups["train"]), "val_cases": len(groups["val"]),
        "train_val_groups": sorted({row["group_id"] for row in rows}),
        "manifest_sha256": digest(manifest), "seed": seed, "iterations": iterations,
    }
    atomic_write(checkpoint, lambda stream: joblib.dump({"regressor": regressor, "summary": summary}, stream))
    save_json(checkpoint.with_suffix(".metrics.json"), summary)
    return summary


def restore(checkpoint: Path) -> ResidualSurrogate:
    return ResidualSurrogate(joblib.load(checkpoint)["regressor"])
