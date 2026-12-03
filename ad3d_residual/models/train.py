from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ad3d.contracts import atomic_write, digest, save_json
from ad3d.neural import select_device
from ad3d_residual.configs.settings import Settings
from ad3d_residual.data.episodes import Episodes, episode_arrays
from ad3d_residual.models.diffusion import DiffusionScheduler, ResidualUNet


def train(manifest, out: Path, settings, *, seed, workers, device_name, resume):
    device = select_device(device_name)
    torch.manual_seed(seed)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = ResidualUNet(settings.width).to(device)
    scheduler = DiffusionScheduler(settings.diffusion_steps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    val = Episodes(manifest, "val", settings, seed=seed + 1, count=settings.val_episodes)
    config = {"settings": asdict(settings), "manifest_sha256": digest(manifest), "seed": seed}
    start, best, history = 0, float("inf"), []
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume requires the same config, seed and training manifest")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, history = state["epoch"] + 1, state["best"], state["history"]
        if not (out / "best.pt").is_file():
            raise ValueError("Resume in the original output directory containing best.pt")
    elif (out / "last.pt").exists():
        raise ValueError("Choose a new run directory or resume from last.pt")

    def loss_for(batch, generator=None):
        arrays = [array.to(device, non_blocking=True) for array in batch]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            return scheduler.training_loss(model, *arrays, generator=generator)

    for epoch in range(start, settings.epochs):
        started = time.perf_counter()
        data = Episodes(manifest, "train", settings, seed=seed + 2 + epoch, count=settings.train_episodes)
        loader = DataLoader(
            data, batch_size=settings.batch_size, num_workers=workers, shuffle=True,
            generator=torch.Generator().manual_seed(seed + epoch), pin_memory=device.type == "cuda",
        )
        model.train()
        train_mse = 0.0
        train_noise = torch.Generator(device=device).manual_seed(seed + 1000 + epoch)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(batch, train_noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_mse += loss.detach().item() * len(batch[0])
        model.eval()
        val_mse = 0.0
        noise = torch.Generator(device=device).manual_seed(seed + 7)
        with torch.no_grad():
            for batch in DataLoader(val, batch_size=settings.batch_size, shuffle=False):
                val_mse += loss_for(batch, noise).item() * len(batch[0])
        value = val_mse / len(val)
        if not np.isfinite(value):
            raise RuntimeError("Validation diffusion loss is non-finite")
        record = {"epoch": epoch + 1, "train_mse": train_mse / len(data), "val_mse": value,
                  "seconds": time.perf_counter() - started}
        history.append(record)
        improved = value < best
        best = min(best, value)
        state = {"config": config, "epoch": epoch, "history": history, "best": best,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict()}
        if improved:
            atomic_write(out / "best.pt", lambda output: torch.save(state, output))
        atomic_write(out / "last.pt", lambda output: torch.save(state, output))
        save_json(out / "history.json", history)
        print(f"Epoch {epoch + 1}/{settings.epochs} | train {record['train_mse']:.5f} | val {value:.5f}", file=sys.stderr)
    return {"checkpoint": str(out / "best.pt"), "epochs_complete": len(history), "best_val_mse": best}


class Predictor:
    def __init__(self, checkpoint, device_name):
        self.device = select_device(device_name)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.settings = Settings(**state["config"]["settings"])
        self.model = ResidualUNet(self.settings.width).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.scheduler = DiffusionScheduler(self.settings.diffusion_steps).to(self.device)

    def __call__(self, patch, refs, seed):
        arrays = episode_arrays(patch, refs, self.settings)[:3]
        tensors = [torch.as_tensor(array, device=self.device).unsqueeze(0) for array in arrays]
        sampled = self.scheduler.sample(
            self.model, *tensors, steps=self.settings.sampling_steps, seed=seed,
        )
        return patch["preset_depth"] + sampled[0, 0].cpu().numpy() * self.settings.residual_scale
