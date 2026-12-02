from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import surrogate
from .contracts import (
    Patch, digest, load_json, load_npz, observation, read_manifest,
    relative_to_manifest, resolve, save_json, save_npz, write_manifest,
)
from .forward import (
    Action, copy_profile, fit_actions, geometric_depth, match_depth,
    paired_cloud, profile_mae, proxy_depth, severity,
)


def get_backend(name: str, checkpoint: Path | None):
    if name == "surrogate":
        if checkpoint is None:
            raise ValueError("Surrogate needs --surrogate-checkpoint")
        return surrogate.restore(checkpoint)
    return {"geometric": geometric_depth, "proxy": proxy_depth, "prior": geometric_depth}[name]


def fit(manifest: Path, output: Path, backend: str, checkpoint: Path | None, *, keep: int, tau: float) -> dict:
    predict = get_backend(backend, checkpoint)
    rows = read_manifest(manifest, {"reference"})
    references = []
    with threadpool_limits(limits=1):
        for row in rows:
            path = resolve(manifest, row["path"])
            arrays = load_npz(path)
            patch = Patch.from_arrays(arrays)
            depth, valid = observation(arrays, len(patch.xyz))
            candidates = fit_actions(patch, depth, valid, predict, keep=keep, tau=tau)
            references.append({
                **row, "path": relative_to_manifest(path, output), "sha256": digest(path),
                "candidates": candidates,
            })
    document = {
        "schema_version": 1, "backend": backend, "tau_mm": tau, "requested_keep": keep,
        "reference_manifest_sha256": digest(manifest),
        "surrogate_sha256": digest(checkpoint) if checkpoint else None, "rows": references,
    }
    save_json(output, document)
    return {"references": len(references), "best_source_errors_mm": {
        row["id"]: row["candidates"][0]["fit_mae_mm"] for row in references
    }}


def read_references(path: Path, method: str, checkpoint: Path | None) -> dict:
    rows = read_manifest(path, {"reference"})
    document = load_json(path)
    if method in {"surrogate", "geometric", "proxy"} and document["backend"] != method:
        raise ValueError("Candidate fit and prediction must use the same backend")
    if method == "surrogate" and (checkpoint is None or digest(checkpoint) != document["surrogate_sha256"]):
        raise ValueError("Surrogate checkpoint differs from the source-fit checkpoint")
    references = {}
    for row in rows:
        artifact = resolve(path, row["path"])
        if digest(artifact) != row["sha256"]:
            raise ValueError(f"Reference content has changed: {row['id']}")
        arrays = load_npz(artifact)
        patch = Patch.from_arrays(arrays)
        depth, valid = observation(arrays, len(patch.xyz))
        references[row["id"]] = (row, patch, depth, valid)
    return references


def make_prediction(method, predict, target, reference, request_mm, *, core_mm, tolerance_mm, rank=0):
    row, source, source_depth, source_valid = reference
    if method == "copy":
        depth = copy_profile(source, source_depth, source_valid, target)
        if request_mm is not None:
            current = severity(target, depth, core_mm)
            if current <= 0:
                return None, None, "unreachable"
            depth *= request_mm / current
        return None, depth, "ok"
    action = Action(7., 7., 0., 0.8) if method == "prior" else Action.from_array(row["candidates"][rank]["action"])
    if request_mm is None:
        return action, predict(target, action), "ok"
    return match_depth(target, action, predict, request_mm, core_mm=core_mm, tolerance_mm=tolerance_mm)


def synthesize(
    backgrounds: Path, candidates: Path, out: Path, method: str, checkpoint: Path | None,
    *, seed: int, levels: list[float], threshold_mm: float, core_mm: float, tolerance_mm: float,
) -> dict:
    rows = read_manifest(backgrounds, {"train", "val"})
    references = read_references(candidates, method, checkpoint)
    if {row["group_id"] for row in rows} & {r[0]["group_id"] for r in references.values()}:
        raise ValueError("Background and reference specimen groups overlap")
    predict = None if method == "copy" else get_backend(method, checkpoint)
    provenance = {
        "backgrounds_sha256": digest(backgrounds), "candidate_sha256": digest(candidates),
        "background_contents": [digest(resolve(backgrounds, row["path"])) for row in rows],
        "method": method, "seed": seed, "levels_mm": levels, "mask_threshold_mm": threshold_mm,
        "core_mm": core_mm, "depth_tolerance_mm": tolerance_mm,
    }
    run_key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    manifest = out / "detector_bank.json"
    emitted, status = [], []

    def emit(row, id, depth, rng, **extra):
        file_key = hashlib.sha256(id.encode()).hexdigest()[:24]
        path = out / "pairs" / run_key / f"{file_key}.npz"
        save_npz(path, **paired_cloud(patch, depth, threshold_mm, rng, noise_mm=0.025))
        emitted.append({
            **row, "id": id, "path": relative_to_manifest(path, manifest),
            "object_label": int(np.any(np.abs(depth) > threshold_mm)), **extra,
        })

    streams = np.random.SeedSequence(seed).spawn(len(rows) * (1 + len(references) * len(levels)))
    stream_iter = iter(streams)
    with threadpool_limits(limits=1):
        for row in rows:
            patch = Patch.from_arrays(load_npz(resolve(backgrounds, row["path"])))
            emit(row, f"{row['id']}--clean", np.zeros(len(patch.xyz)), np.random.default_rng(next(stream_iter)))
            for ref_id, ref in references.items():
                for level_index, level in enumerate(levels):
                    rng = np.random.default_rng(next(stream_iter))
                    id = f"{row['id']}--{ref_id}--{level_index:02d}"
                    action, depth, flag = make_prediction(
                        method, predict, patch, ref, level, core_mm=core_mm, tolerance_mm=tolerance_mm,
                    )
                    if flag == "ok" and (not np.isfinite(depth).all() or not (np.abs(depth) > threshold_mm).any()):
                        flag = "invalid-or-empty-mask"
                    if flag == "ok" and np.any(np.abs(depth[np.linalg.norm(patch.uv, axis=1) >= 9.0]) > threshold_mm):
                        flag = "support-leakage"
                    if flag == "ok":
                        attained = severity(patch, depth, core_mm)
                        emit(
                            row, id, depth, rng, ref_id=ref_id, requested_mm=level,
                            attained_mm=attained, action=action.array() if action else None,
                        )
                    status.append({"id": id, "status": flag})
    failure = [case for case in status if case["status"] != "ok"]
    summary = {
        "scheduled_anomalies": len(status), "generated_anomalies": len(status) - len(failure),
        "failures": failure, "normal_examples": len(rows), "run_key": run_key,
    }
    save_json(out / f"generation-{run_key}.json", {**summary, "provenance": provenance, "status": status})
    write_manifest(manifest, emitted, generation=summary, provenance=provenance)
    return summary


def evaluate_geometry(
    truth_manifest: Path, candidates: Path, out: Path, method: str, checkpoint: Path | None,
    *, protocol: str, core_mm: float, tolerance_mm: float, threshold_mm: float,
) -> dict:
    rows = read_manifest(truth_manifest, {"test"})
    references = read_references(candidates, method, checkpoint)
    if {row["group_id"] for row in rows} & {r[0]["group_id"] for r in references.values()}:
        raise ValueError("Geometry test and reference groups overlap")
    predict = None if method == "copy" else get_backend(method, checkpoint)
    outcomes = []
    with threadpool_limits(limits=1):
        for row in rows:
            arrays = load_npz(resolve(truth_manifest, row["path"]))
            patch = Patch.from_arrays(arrays)
            truth, valid = observation(arrays, len(patch.xyz))
            actual = severity(patch, truth, core_mm, valid=valid)
            request = actual if protocol == "controlled" else None
            action, depth, flag = make_prediction(
                method, predict, patch, references[row["ref_id"]], request,
                core_mm=core_mm, tolerance_mm=tolerance_mm,
            )
            result = {"id": row["id"], "status": flag, "gt_severity_mm": actual}
            if flag == "ok":
                roi = valid & (np.linalg.norm(patch.uv, axis=1) <= 8.0)
                pred_mask = np.abs(depth[roi]) > threshold_mm
                true_mask = np.abs(truth[roi]) > threshold_mm
                area = patch.area[roi]
                union = area[pred_mask | true_mask].sum()
                attained = severity(patch, depth, core_mm, valid=valid)
                result.update(
                    profile_mae_mm=profile_mae(patch, depth, truth, valid, 8.0),
                    severity_abs_error_mm=abs(attained - actual),
                    mask_iou=float(area[pred_mask & true_mask].sum() / union) if union else None,
                    action=action.array() if action else None,
                )
            outcomes.append(result)
    ok = [result for result in outcomes if result["status"] == "ok"]
    mean = {}
    for metric in ("profile_mae_mm", "severity_abs_error_mm", "mask_iou"):
        values = [result[metric] for result in ok if result[metric] is not None]
        mean[metric] = float(np.mean(values)) if values else None
    summary = {
        "method": method, "protocol": protocol, "test_cases": len(rows), "successful_cases": len(ok),
        "mean": mean, "outcomes": outcomes, "truth_manifest_sha256": digest(truth_manifest),
        "candidates_sha256": digest(candidates),
    }
    save_json(out, summary)
    return summary
