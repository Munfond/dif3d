from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ad3d.contracts import load_detection_case, read_detector_manifest, read_manifest, resolve, save_npz, write_manifest
from ad3d_residual.data.episodes import UNITS


def export_bank(predictions, out):
    all_rows = []
    group_split = {}
    ids = set()
    for manifest in predictions:
        for row in read_manifest(manifest, {"train", "val"}, UNITS):
            if row["id"] in ids or group_split.setdefault(row["group_id"], row["split"]) != row["split"]:
                raise ValueError(f"Duplicate case or train/val object leakage: {row['id']}")
            ids.add(row["id"])
            all_rows.append((manifest, row))
    if {row["split"] for _, row in all_rows} != {"train", "val"}:
        raise ValueError("Provide both train and validation predictions")
    out.mkdir(parents=True, exist_ok=True)
    build = Path(mkdtemp(prefix="offset-bank-", dir=out))
    rows = []
    for index, (manifest, row) in enumerate(all_rows):
        data = load_detection_case(resolve(manifest, row["path"]), require_pair=True)
        if not data["mask"].any():
            raise ValueError(f"Generated anomaly has an empty mask: {row['id']}")
        for kind in ("generated", "clean"):
            if kind == "clean":
                data = {**data, "input_xyz": data["clean_xyz"], "mask": np.zeros_like(data["mask"], dtype=bool)}
            path = build / f"{index:06d}-{kind}.npz"
            save_npz(path, **data)
            rows.append({
                **row, "id": row["id"] + ":" + kind, "path": str(path.relative_to(out)),
                "object_label": int(kind == "generated"),
            })
    target = out / "detector_bank.json"
    write_manifest(target, rows, predictions=[str(path) for path in predictions])
    return target


def bank_paths(manifest, category):
    rows = read_detector_manifest(manifest, {"train", "val"})
    selected = [resolve(manifest, row["path"]) for row in rows
                if row["split"] == "train" and row["category"] == category]
    if not selected:
        raise ValueError(f"No train patches for {category} in {manifest}")
    return selected


def collate_offsets(paths, voxel_size, minkowski, torch):
    coords, features, reverse, offsets, counts = [], [], [], [], [0]
    seen_voxels = 0
    for path in paths:
        patch = load_detection_case(path, require_pair=True)
        use = patch["valid"] & patch["corr_valid"]
        clean, observed = patch["clean_xyz"][use], patch["input_xyz"][use]
        if len(observed) < 4:
            raise ValueError(f"Too few corresponding points for PO3AD: {path}")
        voxel, feature, _, inverse = minkowski.utils.sparse_quantize(
            observed, observed, quantization_size=voxel_size, return_index=True, return_inverse=True,
        )
        coords.append(torch.as_tensor(voxel, dtype=torch.int32))
        features.append(torch.as_tensor(feature, dtype=torch.float32))
        reverse.append(torch.as_tensor(inverse, dtype=torch.long) + seen_voxels)
        offsets.append(torch.from_numpy(observed - clean).float())
        seen_voxels += len(voxel)
        counts.append(counts[-1] + len(observed))
    xyz_voxel, feat_voxel = minkowski.utils.sparse_collate(coords, features)
    return {
        "xyz_voxel": xyz_voxel, "feat_voxel": feat_voxel,
        "v2p_index": torch.cat(reverse), "batch_count": torch.tensor(counts, dtype=torch.long),
        "batch_offset": torch.cat(offsets),
    }


def attach_bank(module, paths):
    import MinkowskiEngine as ME
    import torch

    original = module.Dataset

    class BankDataset(original):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.train_file_list = paths * cfg.data_repeat

        def trainMerge(self, id):
            return collate_offsets([self.train_file_list[index] for index in id], self.voxel_size, ME, torch)

    module.Dataset = BankDataset
