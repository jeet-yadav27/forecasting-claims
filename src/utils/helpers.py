"""Shared helpers: config loading, seeds, date utils."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(cfg: dict[str, Any]) -> None:
    for key in ("raw_dir", "processed_dir", "sample_dir"):
        (ROOT / cfg["data"][key]).mkdir(parents=True, exist_ok=True)
    for key in ("figures_dir", "models_dir", "predictions_dir"):
        (ROOT / cfg["outputs"][key]).mkdir(parents=True, exist_ok=True)


def month_range(start: str, end: str) -> list[str]:
    """Inclusive YYYY-MM range."""
    import pandas as pd

    periods = pd.period_range(start=start, end=end, freq="M")
    return [str(p) for p in periods]


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
