from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ad3d.contracts import load_npz, read_manifest, resolve, save_json, save_npz, write_manifest
from ad3d_residual.baselines.residual import baseline, transferred_residual
from ad3d_residual.data.episodes import Episodes, SPLITS, UNITS, load_patch
from ad3d_residual.geometry.patch import deform_points


def generate(
    manifest, out, settings, *, method, model, split, shots, count, draws, seed,
):
    if count < 1 or draws < 1:
        raise ValueError("Generation requires positive query and draw counts")
    episodes = Episodes(manifest, split, settings, seed=seed, count=count, shots=shots)
    out.mkdir(parents=True, exist_ok=True)
    build = Path(mkdtemp(prefix=f"{method}-", dir=out))
    rows = []
    for index in range(len(episodes)):
        row, ref_rows, query, references = episodes.sample(index)
        for draw in range(draws):
            draw_seed = int(np.random.SeedSequence([seed, index, draw]).generate_state(1)[0])
            depth = model(query, references, draw_seed) if model else baseline(method, query, references, draw_seed)
            if depth.shape != query["support"].shape or not np.isfinite(depth).all():
                raise RuntimeError(f"Invalid prediction for {row['id']}")
            depth = np.where(query["support"], depth, 0)
            case = deform_points(query, depth, settings.mask_threshold)
            path = build / f"{index:05d}-{draw:03d}.npz"
            save_npz(path, **case, depth=depth.astype(np.float32))
            rows.append({
                "id": f"{row['id']}:{index}:{draw}", "query_id": row["id"],
                "group_id": row["group_id"], "category": row["category"], "units": row["units"],
                "split": row["split"], "path": str(path.relative_to(out)), "episode": index, "draw": draw,
                "reference_ids": [ref["id"] for ref in ref_rows], "seed": draw_seed,
            })
    output = out / "predictions.json"
    write_manifest(output, rows, method=method, shots=shots, draws=draws)
    return output


def score_shape(query, estimate, references, threshold):
    valid, roi = query["valid"], query["support"]
    truth = query["depth"]
    predicted_mask = (np.abs(estimate) > threshold) & valid
    truth_mask = (np.abs(truth) > threshold) & valid
    union = np.count_nonzero(truth_mask | predicted_mask)
    residue = estimate - query["preset_depth"]
    nearest = []
    for ref in references:
        transfer, common = transferred_residual(query, ref)
        if common.sum() >= max(12, int(np.ceil(roi.sum() * 0.50))):
            nearest.append(float(np.sqrt(np.mean((residue[common] - transfer[common])**2))))
    return {
        "mae_valid": float(np.abs(truth[valid] - estimate[valid]).mean()),
        "mae_roi": float(np.abs(truth[roi] - estimate[roi]).mean()),
        "mask_iou": float(np.count_nonzero(truth_mask & predicted_mask) / union) if union else 1.0,
        "p95_depth_error": float(abs(np.quantile(np.maximum(truth[roi], 0), 0.95)
                                     - np.quantile(np.maximum(estimate[roi], 0), 0.95))),
        "nearest_reference_rmse": min(nearest) if nearest else None,
        "near_copy": float(min(nearest) <= threshold * 0.25) if nearest else None,
    }


def evaluate(manifest, predictions, out, settings):
    source = {row["id"]: row for row in read_manifest(manifest, SPLITS, UNITS)}
    results, per_episode = [], defaultdict(list)
    for row in read_manifest(predictions, SPLITS, UNITS):
        truth = source[row["query_id"]]
        if not truth.get("has_truth", True):
            raise ValueError(f"Query {truth['id']} has no observed target depth")
        query = load_patch(manifest, truth, settings.grid_size)
        references = [load_patch(manifest, source[ref], settings.grid_size) for ref in row["reference_ids"]]
        result = load_npz(resolve(predictions, row["path"]))
        estimate = result["depth"]
        if estimate.shape != query["depth"].shape or not np.isfinite(estimate).all():
            raise ValueError(f"Invalid predicted depth for {row['id']}")
        metrics = score_shape(query, estimate, references, settings.mask_threshold)
        outside = ~result["mask"].astype(bool)
        metrics["outside_mask_max_offset"] = (
            float(np.max(np.linalg.norm((result["input_xyz"] - result["clean_xyz"])[outside], axis=1)))
            if outside.any() else 0.0
        )
        results.append({"id": row["id"], **metrics})
        per_episode[row["episode"]].append(metrics["mae_roi"])
    summary = {}
    for key in results[0]:
        if key != "id":
            numbers = [case[key] for case in results if case[key] is not None]
            summary[key] = float(np.mean(numbers)) if numbers else None
    summary["coverage_at_mask_threshold"] = float(np.mean(
        [min(values) <= settings.mask_threshold for values in per_episode.values()]
    ))
    output = {"summary": summary, "cases": results, "episodes": len(per_episode)}
    save_json(out, output)
    return output
