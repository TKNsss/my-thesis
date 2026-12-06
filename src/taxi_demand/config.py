"""Load configs/config.yaml and resolve project paths."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    # ---- paths -------------------------------------------------------------
    def path(self, key: str) -> Path:
        return PROJECT_ROOT / self.raw["paths"][key]

    @property
    def raw_csv(self) -> Path:
        return self.path("raw_csv")

    @property
    def interim_dir(self) -> Path:
        return self.path("interim_dir")

    @property
    def processed_dir(self) -> Path:
        return self.path("processed_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self.path("artifacts_dir")

    def artifact(self, *parts: str) -> Path:
        p = self.artifacts_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # ---- shortcuts -----------------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def slots_per_day(self) -> int:
        return 24 * 60 // int(self.raw["time"]["slot_minutes"])

    @property
    def slot_freq(self) -> str:
        return f"{int(self.raw['time']['slot_minutes'])}min"


def load_config(path: str | Path | None = None) -> Config:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
