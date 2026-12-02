from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .contracts import atomic_write, digest, load_detection_case, read_detector_manifest, resolve, save_json
from .detector import evaluate_rows, geometry_features


def select_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("This PyTorch installation cannot access CUDA")
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Specify cpu or cuda:N")
    return device


def block(input_dim: int, output_dim: int):
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim), nn.SiLU())


class EdgeBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.edge = nn.Sequential(block(2 * in_dim + 3, out_dim), block(out_dim, out_dim))
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, feature, xyz, neighbors):
        b = torch.arange(len(xyz), device=xyz.device)[:, None, None]
        local = feature[b, neighbors] - feature[:, :, None, :]
        relative = xyz[b, neighbors] - xyz[:, :, None, :]
        central = feature[:, :, None, :].expand_as(local)
        feature_out = self.edge(torch.cat((central, local, relative), dim=-1)).amax(dim=2)
        return F.silu(self.norm(feature_out + self.skip(feature)))


class PointDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = block(15, 48)
        self.local1 = EdgeBlock(48, 48)
        self.local2 = EdgeBlock(48, 64)
        self.local3 = EdgeBlock(64, 96)
        self.fusion = nn.Sequential(block(48 + 64 + 96 + 96, 128), block(128, 64))
        self.mask_head = nn.Linear(64, 1)
        self.offset_head = nn.Linear(64, 3)

    def forward(self, xyz, features, neighbors):
        h1 = self.local1(self.stem(features), xyz, neighbors)
        h2 = self.local2(h1, xyz, neighbors)
        h3 = self.local3(h2, xyz, neighbors)
        global_feature = h3.amax(dim=1, keepdim=True).expand_as(h3)
        fused = self.fusion(torch.cat((h1, h2, h3, global_feature), dim=-1))
        return self.mask_head(fused).squeeze(-1), self.offset_head(fused)


def per_point_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def detector_loss(logits, offset, mask, valid, expected, corr_valid, *, offset_weight):
    logits, offset = logits.float(), offset.float()
    positive = valid & mask
    example_weight = torch.where(positive, 4., 1.)
    bce = F.binary_cross_entropy_with_logits(logits, mask.float(), reduction="none")
    bce = (bce * example_weight * valid).sum() / (example_weight * valid).sum().clamp_min(1)
    probability = logits.sigmoid() * valid
    intersection = (probability * positive).sum(dim=1)
    dice = 1 - (2 * intersection + 1e-6) / (probability.sum(dim=1) + positive.sum(dim=1) + 1e-6)
    dice = per_point_mean(dice, positive.any(dim=1))

    positive_corr = corr_valid & positive
    negative_corr = corr_valid & valid & ~mask
    diff = F.smooth_l1_loss(offset, expected, beta=0.005, reduction="none").mean(dim=-1)
    magnitude = per_point_mean(diff, positive_corr) + 0.5 * per_point_mean(diff, negative_corr)
    directional = positive_corr & (expected.norm(dim=-1) > 1e-5)
    direction = per_point_mean(1 - F.cosine_similarity(offset, expected, dim=-1, eps=1e-6), directional)
    return bce + 0.5 * dice + offset_weight * (magnitude + 0.05 * direction)


class TrainingClouds(Dataset):
    def __init__(self, rows, manifest, *, points, seed, epoch):
        self.rows = rows
        self.manifest = manifest
        self.points = points
        self.seed = seed
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        data = load_detection_case(resolve(self.manifest, row["path"]), require_pair=True)
        xyz = data["input_xyz"]
        if len(xyz) < self.points:
            raise ValueError(f"{row['id']} has fewer than {self.points} points. Lower --points.")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        # Pick from the observed surface without using the anomaly label.
        anchor = int(rng.integers(len(xyz)))
        idx = cKDTree(xyz).query(xyz[anchor], k=self.points)[1]
        yaw = rng.uniform(0, 2 * np.pi)
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        observed = xyz[idx] @ rotation.T
        p, f, graph, scale = geometry_features(observed)
        corr = data["corr_valid"][idx]
        clean = data["clean_xyz"][idx]
        offset = np.zeros_like(observed)
        offset[corr] = (xyz[idx][corr] - clean[corr]) @ rotation.T / scale
        return p, f, graph, data["mask"][idx], data["valid"][idx], offset, corr


def make_scorer(model, device, points, use_bf16):
    @torch.inference_mode()
    def predict(xyz):
        tree = cKDTree(xyz)
        count = len(xyz)
        covered = np.zeros(count, dtype=bool)
        scores, votes = np.zeros(count), np.zeros(count)
        for anchor in range(count):
            if covered[anchor]:
                continue
            distance, idx = tree.query(xyz[anchor], k=min(count, points))
            if anchor not in idx:
                idx[-1] = anchor
                distance[-1] = 0
            p, f, graph, _ = geometry_features(xyz[idx])
            values = [torch.from_numpy(x)[None].to(device) for x in (p, f, graph)]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(*values)
            score = logits[0].float().sigmoid().cpu().numpy()
            weights = np.clip(1 - distance / max(distance.max(), 1e-8), 0.15, 1)
            scores[idx] += score * weights
            votes[idx] += weights
            covered[idx] = True
        return scores / votes

    return predict


def train(
    manifest: Path, output: Path, *, seed: int, device_name: str, points: int, epochs: int,
    batch: int, workers: int, lr: float, fraction: float, offset_weight: float, resume: Path | None,
) -> dict:
    if points < 33 or min(epochs, batch) < 1 or workers < 0 or lr <= 0 or offset_weight < 0:
        raise ValueError("Invalid neural training settings")
    rows = read_detector_manifest(manifest, {"train", "val"})
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Detector requires separate train and validation groups")

    torch.manual_seed(seed)
    device = select_device(device_name)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = PointDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    config = {
        "architecture": "point-graph", "manifest_sha256": digest(manifest), "seed": seed, "points": points,
        "epochs": epochs, "batch": batch, "lr": lr, "top_fraction": fraction, "offset_weight": offset_weight,
        "training_groups": sorted({row["group_id"] for row in rows}),
    }
    history, best, start = [], -1.0, 0
    best_path = output / "best.pt"
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume needs the same training manifest and schedule")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, history, best = state["epoch"] + 1, state["history"], state["best"]
        if not best_path.is_file():
            raise ValueError("Resume in the original output directory containing best.pt")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start, epochs):
        started = time.perf_counter()
        dataset = TrainingClouds(train_rows, manifest, points=points, seed=seed, epoch=epoch)
        loader = DataLoader(
            dataset, batch_size=batch, shuffle=True, num_workers=workers,
            generator=torch.Generator().manual_seed(seed + epoch), pin_memory=device.type == "cuda",
        )
        model.train()
        total, examples = 0.0, 0
        for values in loader:
            xyz, features, graph, mask, valid, expected, corr = [
                value.to(device, non_blocking=True) for value in values
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, offset = model(xyz, features, graph)
            loss = detector_loss(logits, offset, mask, valid, expected, corr, offset_weight=offset_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(xyz)
            examples += len(xyz)
        scheduler.step()
        model.eval()
        val = evaluate_rows(val_rows, manifest, make_scorer(model, device, points, use_bf16), fraction)
        p_ap = val["macro"]["P-AP"]
        if p_ap is None:
            raise ValueError("Validation macro P-AP needs positive and negative annotated points")
        epoch_seconds = time.perf_counter() - started
        history.append({
            "epoch": epoch, "loss": total / examples, "val_macro": val["macro"],
            "seconds": epoch_seconds, "steps": len(loader),
        })
        improved = p_ap > best
        best = max(best, p_ap)
        state = {
            "config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history, "best": best,
        }
        if improved:
            atomic_write(best_path, lambda stream: torch.save(state, stream))
        atomic_write(output / "last.pt", lambda stream: torch.save(state, stream))
        save_json(output / "history.json", history)
        print(
            f"Epoch {epoch + 1}/{epochs} | loss {total / examples:.5f} | val P-AP {p_ap:.5f} | {epoch_seconds:.1f}s",
            file=sys.stderr, flush=True,
        )
    summary = {"best_val_p_ap": best, "epochs_complete": len(history), "config": config}
    if device.type == "cuda":
        summary["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        summary["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    save_json(output / "train_summary.json", summary)
    return summary


def restore(checkpoint: Path, device_name: str):
    device = select_device(device_name)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    config = state["config"]
    model = PointDetector().to(device)
    model.load_state_dict(state["model"])
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return make_scorer(model, device, config["points"], use_bf16), config


def evaluate(manifest: Path, checkpoint: Path, out: Path, *, device_name: str) -> dict:
    rows = read_detector_manifest(manifest, {"test"})
    scorer, config = restore(checkpoint, device_name)
    if set(config["training_groups"]) & {row["group_id"] for row in rows}:
        raise ValueError("Detector train/validation specimens overlap test specimens")
    result = evaluate_rows(
        rows, manifest, scorer, config["top_fraction"], output=out,
    )
    result.update(
        checkpoint_sha256=digest(checkpoint), test_manifest_sha256=digest(manifest),
        architecture=config["architecture"], top_fraction=config["top_fraction"], seed=config["seed"],
    )
    save_json(out / "metrics.json", result)
    return result
