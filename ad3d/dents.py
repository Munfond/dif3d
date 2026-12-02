from __future__ import annotations

import numpy as np


GENERATORS = ("dent", "normal-offset")


def tangent_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def radius_squared(delta, normal, major, minor, angle):
    u, v = tangent_axes(normal)
    x, y = delta @ u, delta @ v
    cosine, sine = np.cos(angle), np.sin(angle)
    a, b = x * cosine + y * sine, -x * sine + y * cosine
    return (a / major)**2 + (b / minor)**2


def curvature_profile(radius2, elevation, travel, support):
    # The local tool surface has an elliptical paraboloid cross section.
    clearance = elevation - travel * radius2
    contact = clearance[support].max()
    overlap = np.maximum(travel + clearance - contact, 0)
    return np.where(support, overlap * np.sqrt(np.maximum(1 - radius2, 0)), 0)


def benchmark_pair(clean: np.ndarray, site: np.ndarray, generator: str, rng):
    """Return a paired patch, or None if the site cannot support the edit."""
    delta = clean.astype(np.float64) - site
    distance = np.linalg.norm(delta, axis=1)
    scale = float(np.quantile(distance, 0.85))
    if scale <= 1e-7:
        return None
    local = delta[:min(48, len(delta))]
    local = local - local.mean(axis=0)
    values, vectors = np.linalg.eigh(local.T @ local / len(local))
    if values[1] <= 1e-12 or values[0] > 0.22 * values[1]:
        return None
    normal = vectors[:, 0]
    if normal @ site < 0:
        normal = -normal
    major = scale * rng.uniform(0.36, 0.59)
    minor = major * rng.uniform(0.60, 0.95)
    travel = scale * rng.uniform(0.04, 0.12)
    radius2 = radius_squared(delta, normal, major, minor, rng.uniform(0, np.pi))
    elevation = delta @ normal
    support = (radius2 < 1) & (np.abs(elevation) < min(scale * 0.26, minor * 0.65))
    if support.sum() < max(4, int(0.01 * len(clean))):
        return None
    profiles = {
        "dent": curvature_profile(radius2, elevation, travel, support),
        "normal-offset": travel * np.where(support, np.maximum(1 - radius2, 0)**2, 0),
    }
    threshold = max(1e-7, travel * 0.02)
    # Using the same admissible sites makes the two generators comparable.
    for depth in profiles.values():
        fraction = (depth > threshold).mean()
        if not 0.01 <= fraction <= 0.40:
            return None
    depth = profiles[generator]
    mask = depth > threshold
    depth = np.where(mask, depth, 0)
    observed = clean - depth[:, None] * normal
    return observed.astype(np.float32), mask


def upstream_dent(points, normals, center, travel):
    """Replacement for the PO3AD generator on its selected, normalized region."""
    if len(points) < 4:
        return points.copy()
    delta = points - center
    distances = np.linalg.norm(delta, axis=1)
    scale = float(np.quantile(distances, 0.95))
    nearest = np.argsort(distances, kind="stable")[:min(32, len(points))]
    normal = normals[nearest].mean(axis=0).astype(np.float64)
    norm = np.linalg.norm(normal)
    if scale <= 1e-7 or norm <= 1e-7:
        return points.copy()
    normal /= norm
    travel = min(float(travel), 0.30 * scale)
    radius2 = radius_squared(delta, normal, scale, scale * np.random.uniform(0.65, 0.95), np.random.uniform(0, np.pi))
    elevation = delta @ normal
    support = (radius2 < 1) & (np.abs(elevation) < 0.4 * scale)
    if support.sum() < 3:
        return points.copy()
    depth = curvature_profile(radius2, elevation, travel, support)
    observed = points - depth[:, None] * normal
    return observed.astype(points.dtype, copy=False)
