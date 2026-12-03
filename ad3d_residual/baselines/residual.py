from __future__ import annotations

import numpy as np


BASELINES = ("preset", "resample", "interpolate")


def transferred_residual(query, reference):
    common = query["support"] & reference["support"]
    desired = float(np.max(query["preset_depth"]))
    source = float(np.max(reference["preset_depth"]))
    residual = (reference["depth"] - reference["preset_depth"]) * (desired / max(source, 1e-6))
    return np.where(common, residual, 0), common


def baseline(method, query, refs, seed):
    base = query["preset_depth"]
    if method == "preset":
        return base.copy()
    if method == "resample":
        index = int(np.random.default_rng(seed).integers(len(refs)))
        residual, _ = transferred_residual(query, refs[index])
        return base + residual
    if method != "interpolate":
        raise ValueError(f"Unknown baseline {method}")
    total, count = np.zeros_like(base), np.zeros_like(base)
    for reference in refs:
        residual, common = transferred_residual(query, reference)
        if common.any():
            distance = np.mean((query["height"][common] - reference["height"][common])**2)**0.5
            weight = 1 / (float(distance) + 0.02)
            total += residual * weight
            count += common * weight
    return base + np.divide(total, count, out=np.zeros_like(total), where=count > 0)
