from __future__ import annotations

from pathlib import Path

import numpy as np

from .contracts import Patch, save_npz, write_manifest
from .forward import Action, paired_cloud, proxy_depth


TOOLS = ((7.0, 7.0), (11.0, 4.0))


def make_patch(rng, curvature, *, size=29) -> Patch:
    axis = np.linspace(-10, 10, size)
    spacing = axis[1] - axis[0]
    uv = np.column_stack([grid.ravel() for grid in np.meshgrid(axis, axis)])
    uv += rng.normal(0, 0.085 * spacing, uv.shape)
    kx, ky = curvature
    u, v = uv.T
    z = -0.5 * (kx * u**2 + ky * v**2)
    gradient = np.column_stack([kx * u, ky * v, np.ones(len(u))])
    factor = np.linalg.norm(gradient, axis=1)
    return Patch(
        xyz=np.column_stack([uv, z]),
        uv=uv,
        normals=gradient / factor[:, None],
        area=spacing**2 * factor,
        curvature=np.array(curvature),
        context=np.array([1.0, 210000.0, 350.0, 1500.0, 0.12]),
    )


def make_fixtures(out: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)

    def emit(id, group_id, split, **arrays):
        relative = f"cases/{id}.npz"
        save_npz(out / relative, **arrays)
        return {
            "id": id, "group_id": group_id, "split": split,
            "units": "mm", "category": "coupon", "path": relative,
        }

    simulations = []
    for split, count in [("train", 17), ("val", 5)]:
        for i in range(count):
            group = f"sim-{split}-{i:02d}"
            curvature = (0., 0.) if i == 0 else (rng.uniform(0.012, 0.1), rng.uniform(0, 0.025))
            patch = make_patch(rng, curvature, size=23)
            for j, travel in enumerate(np.linspace(0.18, 1.3, 8)):
                rx, ry = TOOLS[j % len(TOOLS)]
                action = Action(rx, ry, 0.0 if rx == ry else rng.uniform(0, np.pi), float(travel))
                simulations.append(emit(
                    f"{group}-{j:02d}", group, split, **patch.arrays(),
                    depth=proxy_depth(patch, action), action=action.array(), valid=np.ones(len(patch.xyz), bool),
                ))
    write_manifest(out / "simulations.json", simulations, source="analytic-proxy", seed=seed)

    references = []
    actions = [Action(7.0, 7.0, 0.0, 0.83), Action(11.0, 4.0, np.pi / 3, 0.92)]
    for i, action in enumerate(actions):
        patch = make_patch(rng, (0., 0.))
        truth = proxy_depth(patch, action)
        observed = truth + rng.normal(0, 0.009, len(truth))
        id = f"source-{i:02d}"
        references.append(emit(id, id, "reference", **patch.arrays(), depth=observed, valid=np.ones(len(truth), bool)))
    write_manifest(out / "references.json", references, source="analytic-proxy-with-noise", seed=seed)

    backgrounds = []
    for split, count in [("train", 12), ("val", 4)]:
        for i in range(count):
            id = f"background-{split}-{i:02d}"
            patch = make_patch(rng, (rng.uniform(0, 0.080), rng.uniform(0, 0.020)))
            backgrounds.append(emit(id, id, split, **patch.arrays()))
    write_manifest(out / "backgrounds.json", backgrounds, seed=seed)

    geometry = []
    for i, curvature in enumerate([(0.045, 0.015), (0.089, 0.022)]):
        for ref, action in zip(references, actions):
            id = f"transfer-{i:02d}-{ref['id']}"
            patch = make_patch(rng, curvature)
            geometry.append({
                **emit(
                    id, id, "test", **patch.arrays(), depth=proxy_depth(patch, action),
                    valid=np.ones(len(patch.xyz), bool),
                ),
                "ref_id": ref["id"],
            })
    write_manifest(out / "geometry_test.json", geometry, source="analytic-proxy", seed=seed)

    detection = []
    for i in range(10):
        group = f"detector-test-{i:02d}"
        patch = make_patch(rng, (rng.uniform(0.042, 0.11), rng.uniform(0, 0.023)))
        rx, ry = TOOLS[i % len(TOOLS)]
        action = Action(rx, ry, rng.uniform(0, np.pi), rng.uniform(0.5, 1.12))
        for variant, profile in [("clean", np.zeros(len(patch.xyz))), ("dent", proxy_depth(patch, action))]:
            cloud = paired_cloud(patch, profile, 0.035, rng, noise_mm=0.025)
            # Only the observed scan and its annotation go into the evaluation file.
            test_cloud = {field: cloud[field] for field in ("input_xyz", "mask", "valid")}
            detection.append({
                **emit(f"{group}-{variant}", group, "test", **test_cloud),
                "object_label": int(variant == "dent"),
            })
    write_manifest(out / "detector_test.json", detection, source="analytic-proxy", seed=seed)
