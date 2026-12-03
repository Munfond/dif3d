from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    grid_size: int
    shots: list[int]
    width: int
    diffusion_steps: int
    sampling_steps: int
    residual_scale: float
    mask_threshold: float
    batch_size: int
    learning_rate: float
    train_episodes: int
    val_episodes: int
    epochs: int

    def __post_init__(self):
        if self.grid_size < 16 or self.grid_size % 4 or self.width < 8 or self.width % 8:
            raise ValueError("grid_size must be >=16 and divisible by 4, width must be a multiple of 8")
        if sorted(set(self.shots)) != self.shots or not self.shots or not set(self.shots) <= {1, 3, 5}:
            raise ValueError("shots must be a sorted, nonempty subset of [1, 3, 5]")
        if not 2 <= self.sampling_steps <= self.diffusion_steps:
            raise ValueError("Use 2 <= sampling_steps <= diffusion_steps")
        if min(self.batch_size, self.train_episodes, self.val_episodes, self.epochs) < 1:
            raise ValueError("Training counts must be positive")
        if min(self.residual_scale, self.mask_threshold, self.learning_rate) <= 0:
            raise ValueError("Training scales must be positive")

    @classmethod
    def load(cls, path: Path | None = None, *, smoke: bool = False):
        name = "smoke.json" if smoke else "default.json"
        source = path or files("ad3d_residual").joinpath("configs", name)
        return cls(**json.loads(source.read_text(encoding="utf-8")))
