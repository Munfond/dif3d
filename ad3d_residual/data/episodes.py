from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ad3d.contracts import load_npz, read_manifest, resolve, save_npz, write_manifest
from ad3d_residual.geometry.patch import DentPreset, build_chart, fit_preset, patch_arrays, signed_depth


SPLITS = {"train", "val", "reference", "test"}
UNITS = {"mm", "normalized", "native"}


def load_patch(manifest, row, grid_size):
    patch = load_npz(resolve(manifest, row["path"]))
    for name in ("height", "valid", "support", "preset_depth", "depth"):
        if patch[name].shape != (grid_size, grid_size) or not np.isfinite(patch[name]).all():
            raise ValueError(f"{row['id']} has an invalid {name} raster")
    patch["valid"] = patch["valid"].astype(bool)
    patch["support"] = patch["support"].astype(bool)
    if np.any(patch["support"] & ~patch["valid"]) or not patch["support"].any():
        raise ValueError(f"{row['id']} has an invalid support mask")
    return patch


def episode_arrays(query, references, settings):
    condition = np.stack((
        query["height"], query["preset_depth"], query["valid"], query["support"],
    )).astype(np.float32)
    members = np.zeros((max(settings.shots), 3, settings.grid_size, settings.grid_size), dtype=np.float32)
    for i, patch in enumerate(references):
        members[i] = np.stack((
            (patch["depth"] - patch["preset_depth"]) * patch["support"] / settings.residual_scale,
            patch["height"], patch["support"],
        ))
    member_valid = np.arange(len(members)) < len(references)
    residual = ((query["depth"] - query["preset_depth"]) * query["support"] / settings.residual_scale)[None]
    return condition, members, member_valid, residual.astype(np.float32)


class Episodes:
    def __init__(self, manifest: Path, split: str, settings, *, seed: int, count: int, shots=None):
        self.manifest = manifest
        self.settings = settings
        self.seed = seed
        self.count = count
        rows = read_manifest(manifest, SPLITS, UNITS)
        reference_split = "reference" if split == "test" else split
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if not row.get("morphology"):
                raise ValueError(f"{row['id']} needs a morphology identifier")
            if row["split"] == reference_split and row.get("has_truth", True):
                groups[row["morphology"]][row["group_id"]].append(row)
        self.queries = []
        self.shots = [shots] if shots is not None else settings.shots
        if not set(self.shots) <= set(settings.shots):
            raise ValueError("Requested shot count was not configured for this model")
        for row in rows:
            if row["split"] != split:
                continue
            candidates = groups[row["morphology"]]
            objects = [key for key in sorted(candidates) if key != row["group_id"]]
            if len(objects) < max(self.shots):
                raise ValueError(
                    f"{row['id']} has {len(objects)} other reference objects for "
                    f"{max(self.shots)} requested shots in morphology {row['morphology']}"
                )
            self.queries.append((row, tuple(candidates[key] for key in objects)))
        if not self.queries:
            raise ValueError(f"No {split} queries in {manifest}")
        self.queries.sort(key=lambda pair: pair[0]["id"])

    def __len__(self):
        return self.count

    def sample(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))
        row, candidates = self.queries[index % len(self.queries)]
        k = int(rng.choice(self.shots))
        refs = [
            candidates[i][rng.integers(len(candidates[i]))]
            for i in rng.choice(len(candidates), k, replace=False)
        ]
        query = load_patch(self.manifest, row, self.settings.grid_size)
        references = [load_patch(self.manifest, ref, self.settings.grid_size) for ref in refs]
        return row, refs, query, references

    def __getitem__(self, index):
        row, _, query, refs = self.sample(index)
        if not row.get("has_truth", True):
            raise ValueError("Training episodes require paired query depth")
        return episode_arrays(query, refs, self.settings)


def prepare_pairs(source, out, settings):
    """Convert local, point-corresponding NPZ observations into episode patches."""
    records = read_manifest(source, SPLITS, UNITS)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    build = Path(mkdtemp(prefix="paired-", dir=out))
    for index, row in enumerate(records):
        arrays = load_npz(resolve(source, row["path"]))
        xyz = arrays["clean_xyz"]
        if "site" not in arrays or "outward" not in arrays:
            raise ValueError(f"{row['id']} needs site and outward vectors")
        chart = build_chart(xyz, arrays["site"], arrays["outward"], grid_size=settings.grid_size)
        paired = "input_xyz" in arrays
        if not paired and row["split"] != "test":
            raise ValueError(f"{row['id']} needs an observed counterpart")
        depth = signed_depth(chart, arrays["input_xyz"], stable=arrays.get("stable")) if paired else np.zeros_like(chart.height)
        if "preset" in row:
            preset = DentPreset(**row["preset"])
        elif row["split"] == "reference":
            preset = fit_preset(depth, chart.valid)
        else:
            raise ValueError(f"{row['id']} needs preset settings chosen independently of its target depth")
        path = build / f"{index:06d}.npz"
        save_npz(path, **patch_arrays(chart, preset, depth))
        rows.append({**row, "path": str(path.relative_to(out)), "has_truth": paired, "preset": vars(preset)})
    manifest = out / "patches.json"
    write_manifest(manifest, rows, grid_size=settings.grid_size, paired_source=str(source))
    return manifest
