from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import brentq

from .contracts import Patch


@dataclass(frozen=True)
class Action:
    rx: float
    ry: float
    yaw: float
    travel: float

    @classmethod
    def from_array(cls, values) -> Action:
        action = cls(*(float(value) for value in values))
        if not np.isfinite(action.array()).all() or min(action.rx, action.ry) <= 0 or action.travel < 0:
            raise ValueError(f"Invalid action {action}")
        return action

    def array(self) -> list[float]:
        return [self.rx, self.ry, self.yaw, self.travel]

    def at_travel(self, travel: float) -> Action:
        return Action(self.rx, self.ry, self.yaw, float(travel))


PredictDepth = Callable[[Patch, Action], np.ndarray]


def tool_coordinates(uv: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    cosine, sine = np.cos(yaw), np.sin(yaw)
    u, v = uv.T
    return cosine * u + sine * v, -sine * u + cosine * v


def support_gate(patch: Patch) -> np.ndarray:
    # This compact support belongs to the 20 mm reference patch.
    radius = np.linalg.norm(patch.uv, axis=1)
    taper = np.clip((9.0 - radius) / 1.5, 0, 1)
    return taper**2 * (3 - 2 * taper)


def geometric_depth(patch: Patch, action: Action) -> np.ndarray:
    """Clipping against a paraboloid in the local chart, in millimetres."""
    x, y = tool_coordinates(patch.uv, action.yaw)
    clearance = patch.xyz[:, 2] - x**2 / (2 * action.rx) - y**2 / (2 * action.ry)
    contact_level = clearance.max()
    overlap = np.maximum(action.travel + clearance - contact_level, 0)
    # Project the vertical displacement onto outward normals for the demo profile.
    return overlap * patch.normals[:, 2]


def proxy_depth(patch: Patch, action: Action) -> np.ndarray:
    """Analytic fixture teacher with geometry-dependent depth and an outward rim."""
    x, y = tool_coordinates(patch.uv, action.yaw)
    kx, ky = patch.curvature
    c, s = np.cos(action.yaw), np.sin(action.yaw)
    ku, kv = kx * c**2 + ky * s**2, kx * s**2 + ky * c**2
    if action.travel == 0:
        return np.zeros(len(patch.xyz))
    footprint_x = np.sqrt(2 * action.travel / (1 / action.rx + ku))
    footprint_y = np.sqrt(2 * action.travel / (1 / action.ry + kv))
    shift = 0.15 * (ku - kv) * action.travel * action.rx
    rho = np.sqrt(((x - shift) / footprint_x)**2 + (y / footprint_y)**2)
    residual_fraction = np.clip(0.76 - 2.4 * ku + 0.04 * (action.rx - action.ry), 0.4, 0.9)
    bowl = action.travel * residual_fraction * np.maximum(1 - rho**2, 0)**1.55
    rim = 0.055 * action.travel * np.exp(-((rho - 1.07) / 0.16)**2)
    return (bowl - rim) * support_gate(patch)


def features(patch: Patch, action: Action) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y = tool_coordinates(patch.uv, action.yaw)
    base = geometric_depth(patch, action)
    gate = support_gate(patch)
    static = np.array([
        patch.curvature[0] * 10, patch.curvature[1] * 10,
        action.rx / 10, action.ry / 10, action.travel,
        np.cos(2 * action.yaw), np.sin(2 * action.yaw),
        *(patch.context / [1.0, 210000.0, 400.0, 2000.0, 1.0]),
    ])
    model_input = np.column_stack([
        patch.uv / 10, x / 10, y / 10, patch.xyz[:, 2] / 10,
        patch.normals[:, 2], base, gate,
        np.broadcast_to(static, (len(x), len(static))),
    ]).astype(np.float32)
    return model_input, base, gate


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if not len(values) or not 0 <= quantile <= 1:
        raise ValueError("Invalid weighted quantile inputs")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, quantile * cumulative[-1], side="left")
    return float(values[order[index]])


def severity(patch: Patch, depth: np.ndarray, core_mm: float, *, valid=None) -> float:
    core = np.linalg.norm(patch.uv, axis=1) <= core_mm
    if valid is not None:
        depth_coverage = patch.area[core & valid].sum() / max(patch.area[core].sum(), 1e-12)
        if depth_coverage < 0.9:
            raise ValueError("Insufficient area coverage in the severity core")
        core &= valid
    return weighted_quantile(np.maximum(depth[core], 0), patch.area[core], 0.95)


def profile_mae(patch: Patch, depth, truth, valid, roi_mm: float) -> float:
    region = valid & (np.linalg.norm(patch.uv, axis=1) <= roi_mm)
    if not region.any() or not np.isfinite(depth[region]).all():
        raise ValueError("Prediction needs full finite coverage in the observed ROI")
    return float(np.average(np.abs(depth[region] - truth[region]), weights=patch.area[region]))


def fit_actions(patch, truth, valid, predict: PredictDepth, *, keep: int, tau: float) -> list[dict]:
    if keep < 1 or tau <= 0:
        raise ValueError("keep and tau must be positive")
    roi = np.linalg.norm(patch.uv, axis=1) <= 8
    if patch.area[roi & valid].sum() / max(patch.area[roi].sum(), 1e-12) < 0.9:
        raise ValueError("Reference ROI fails minimum observed area coverage")
    weight = patch.area[roi & valid] * np.where(np.abs(truth[roi & valid]) >= 0.035, 5.0, 1.0)
    region = roi & valid
    candidates = []
    tools = [(7.0, 7.0), (11.0, 4.0)]
    for rx, ry in tools:
        angles = np.array([0.0]) if rx == ry else np.arange(12) * np.pi / 12
        for yaw, travel in product(angles, np.linspace(0.18, 1.3, 18)):
            action = Action(rx, ry, float(yaw), float(travel))
            predicted = predict(patch, action)
            if predicted.shape == truth.shape and np.isfinite(predicted[region]).all():
                error = np.average(np.abs(predicted[region] - truth[region]), weights=weight)
                candidates.append({"action": action.array(), "fit_mae_mm": float(error)})
    candidates.sort(key=lambda row: (row["fit_mae_mm"], row["action"]))
    best = candidates[:keep]
    if not best:
        raise ValueError("No valid predictions on the fixed reference ROI")
    energy = np.array([row["fit_mae_mm"] for row in best])
    weights = np.exp(-(energy - energy[0]) / tau)
    for row, weight in zip(best, weights / weights.sum()):
        row["weight"] = float(weight)
    return best


def match_depth(patch, action, predict: PredictDepth, target_mm: float, *, core_mm: float, tolerance_mm: float):
    if target_mm <= 0 or tolerance_mm <= 0:
        raise ValueError("Target and tolerance must be positive")

    def residual(travel):
        return severity(patch, predict(patch, action.at_travel(travel)), core_mm) - target_mm

    travel_grid = np.linspace(0.18, 1.3, 15)
    values = np.array([residual(value) for value in travel_grid])
    nearest = int(np.abs(values).argmin())
    if abs(values[nearest]) <= tolerance_mm:
        travel = travel_grid[nearest]
    else:
        lower = np.flatnonzero((values[:-1] < 0) & (values[1:] > 0))
        if not len(lower):
            return None, None, "unreachable"
        left = int(lower[0])
        travel = brentq(residual, travel_grid[left], travel_grid[left + 1], xtol=1e-5)
    achieved = action.at_travel(travel)
    depth = predict(patch, achieved)
    if abs(severity(patch, depth, core_mm) - target_mm) > tolerance_mm:
        return None, None, "unresolved"
    return achieved, depth, "ok"


def copy_profile(source: Patch, depth: np.ndarray, valid: np.ndarray, target: Patch) -> np.ndarray:
    """Interpolate the source chart and fail if the target needs extrapolation."""
    sampler = LinearNDInterpolator(source.uv[valid], depth[valid], fill_value=np.nan)
    result = sampler(target.uv)
    region = np.linalg.norm(target.uv, axis=1) <= 8
    if not np.isfinite(result[region]).all():
        raise ValueError("Missing source chart coverage for copy profile")
    return np.nan_to_num(result, nan=0.0) * support_gate(target)


def paired_cloud(patch: Patch, depth: np.ndarray, threshold: float, rng, *, noise_mm: float) -> dict:
    # Use common acquisition perturbation for the aligned pair.
    jitter = rng.normal(0, noise_mm, patch.xyz.shape)
    clean = patch.xyz + jitter
    defect = clean - depth[:, None] * patch.normals
    count = len(clean)
    return {
        "input_xyz": defect.astype(np.float32),
        "clean_xyz": clean.astype(np.float32),
        "mask": (np.abs(depth) > threshold).astype(np.uint8),
        "valid": np.ones(count, dtype=bool),
        "corr_valid": np.ones(count, dtype=bool),
        "point_id": np.arange(count, dtype=np.int32),
        "depth_mm": depth.astype(np.float32),
    }
