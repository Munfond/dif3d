from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ad3d.dents import tangent_axes


def grid_uv(size: int) -> np.ndarray:
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis), axis=-1)


@dataclass(frozen=True)
class DentPreset:
    depth: float = 0.10
    radius_u: float = 0.67
    radius_v: float = 0.49
    yaw: float = 0.0

    def __post_init__(self):
        if not np.isfinite([self.depth, self.radius_u, self.radius_v, self.yaw]).all():
            raise ValueError("Preset parameters must be finite")
        if self.depth <= 0 or not 0 < self.radius_v <= self.radius_u <= 0.95:
            raise ValueError("Use positive depth and 0 < radius_v <= radius_u <= 0.95")

    def profile(self, uv):
        x, y = uv[..., 0], uv[..., 1]
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        radius2 = ((c * x + s * y) / self.radius_u)**2 + ((-s * x + c * y) / self.radius_v)**2
        return (self.depth * np.maximum(1 - radius2, 0)**2).astype(np.float32), radius2


def fit_preset(depth: np.ndarray, valid: np.ndarray) -> DentPreset:
    """Fit the preset to an observed reference in the fixed site-centered chart."""
    coords = grid_uv(depth.shape[0])[valid]
    observed = depth[valid]
    if not len(observed) or observed.max() <= 0:
        raise ValueError("Reference needs observed points with positive inward depth")
    best_error, best = float("inf"), None
    for radius_u in (0.40, 0.55, 0.70, 0.85):
        for ratio in (0.60, 0.82, 1.0):
            for angle in np.arange(6) * np.pi / 6:
                preset = DentPreset(1.0, radius_u, radius_u * ratio, float(angle))
                template, _ = preset.profile(coords)
                amplitude = float(template @ observed / max(float(template @ template), 1e-12))
                if amplitude <= 0:
                    continue
                error = float(np.mean((observed - amplitude * template)**2))
                if error < best_error:
                    best_error = error
                    best = DentPreset(amplitude, preset.radius_u, preset.radius_v, preset.yaw)
    if best is None:
        raise ValueError("Could not fit a centered inward dent to the given signed depth")
    return best


def align_corresponding(observed, clean, stable):
    """Align a paired scan using supplied stable correspondences."""
    source, target = observed[stable], clean[stable]
    if len(source) < 3:
        raise ValueError("Rigid alignment requires at least three stable corresponding points")
    src_mean, dst_mean = source.mean(axis=0), target.mean(axis=0)
    h = (source - src_mean).T @ (target - dst_mean)
    u, singular, vt = np.linalg.svd(h)
    if singular[1] < max(1e-12, 1e-8 * singular[0]):
        raise ValueError("Stable correspondences are collinear")
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return (observed - src_mean) @ (u @ vt) + dst_mean


@dataclass(frozen=True)
class Chart:
    xyz: np.ndarray
    uv: np.ndarray
    normal: np.ndarray
    radius: float
    valid: np.ndarray
    point_valid: np.ndarray
    raster_indices: np.ndarray
    raster_weights: np.ndarray
    height: np.ndarray

    def raster(self, values):
        grid = (np.asarray(values)[self.raster_indices] * self.raster_weights).sum(axis=-1)
        grid = grid.reshape(self.valid.shape)
        return np.where(self.valid, grid, 0).astype(np.float32)


def build_chart(xyz, center, outward, *, grid_size):
    xyz = np.asarray(xyz, dtype=np.float32)
    center, outward = np.asarray(center), np.asarray(outward)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 48 or not np.isfinite(xyz).all():
        raise ValueError("A chart needs at least 48 finite XYZ points")
    if center.shape != (3,) or outward.shape != (3,) or not np.isfinite([center, outward]).all():
        raise ValueError("Site and outward orientation need finite XYZ vectors")
    delta = xyz.astype(np.float64) - center
    nearby = delta[np.argsort(np.linalg.norm(delta, axis=1))[:48]]
    values, axes = np.linalg.eigh(np.cov(nearby.T))
    if values[1] < 1e-12 or values[0] > 0.25 * values[1]:
        raise ValueError("The site does not define a stable local surface")
    normal = axes[:, 0]
    normal *= -1 if np.dot(normal, outward) < 0 else 1
    u, v = tangent_axes(normal)
    coordinates = np.column_stack((delta @ u, delta @ v))
    radius = float(np.quantile(np.linalg.norm(coordinates, axis=1), 0.82))
    if radius < 1e-7:
        raise ValueError("Degenerate patch radius")
    uv = coordinates / radius
    height = delta @ normal / radius
    point_valid = (np.abs(height) < 0.55) & (np.abs(uv).max(axis=1) <= 1)
    candidate = np.flatnonzero(point_valid)
    if len(candidate) < 32:
        raise ValueError("The chart contains too few nearby surface points")
    tree = cKDTree(uv[candidate])
    distances, indices = tree.query(grid_uv(grid_size).reshape(-1, 2), k=3)
    weights = 1 / np.maximum(distances, 1e-4)
    weights /= weights.sum(axis=1, keepdims=True)
    valid = (distances[:, 0] < max(4 / (grid_size - 1), 0.10)).reshape(grid_size, grid_size)
    center_pixels = grid_uv(grid_size)
    core = (center_pixels**2).sum(axis=-1) < 0.38**2
    if valid[core].mean() < 0.75:
        raise ValueError("The local surface has limited coverage near the selected site")
    grid_height = (height[candidate[indices]] * weights).sum(axis=-1).reshape(grid_size, grid_size)
    return Chart(
        xyz, uv.astype(np.float32), normal.astype(np.float32), radius, valid,
        point_valid, candidate[indices], weights, np.where(valid, grid_height, 0).astype(np.float32),
    )


def signed_depth(chart: Chart, observed: np.ndarray, *, stable=None):
    observed = np.asarray(observed)
    if observed.shape != chart.xyz.shape or not np.isfinite(observed).all():
        raise ValueError("Expected a finite observed point for every clean point")
    if stable is not None:
        stable = np.asarray(stable, dtype=bool)
        if stable.shape != (len(observed),):
            raise ValueError("Stable mask needs one flag per correspondence")
        observed = align_corresponding(observed, chart.xyz, stable)
    return chart.raster(((chart.xyz - observed) @ chart.normal) / chart.radius)


def patch_arrays(chart: Chart, preset: DentPreset, depth: np.ndarray) -> dict:
    base, radius2 = preset.profile(grid_uv(chart.valid.shape[0]))
    support = chart.valid & (radius2 < 1)
    if support.sum() < 12:
        raise ValueError("Preset footprint has limited raster coverage")
    return {
        "xyz": chart.xyz, "uv": chart.uv, "normal": chart.normal, "radius": np.array(chart.radius, np.float32),
        "point_valid": chart.point_valid, "height": chart.height, "valid": chart.valid, "support": support,
        "preset_depth": np.where(support, base, 0), "depth": np.where(chart.valid, depth, 0).astype(np.float32),
    }


def deform_points(patch, depth, threshold):
    """Sample inward signed depth at original point indices and emit PO3AD offsets."""
    xy = (patch["uv"] + 1) * ((depth.shape[0] - 1) / 2)
    coords = np.stack((xy[:, 1], xy[:, 0]))
    zone = map_coordinates(patch["support"].astype(np.uint8), coords, order=0, mode="constant", cval=0).astype(bool)
    displacement = map_coordinates(np.where(patch["support"], depth, 0), coords, order=1, mode="constant", cval=0)
    mask = patch["point_valid"] & zone & (np.abs(displacement) > threshold)
    displacement = np.where(mask, displacement * patch["radius"], 0).astype(np.float32)
    before = patch["xyz"]
    observed = before - displacement[:, None] * patch["normal"]
    return {"clean_xyz": before, "input_xyz": observed, "mask": mask,
            "valid": np.ones(len(before), dtype=bool), "corr_valid": np.ones(len(before), dtype=bool)}
