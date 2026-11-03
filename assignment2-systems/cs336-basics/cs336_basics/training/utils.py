from __future__ import annotations

import random
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from cs336_basics.data.dataloader import DataLoader
from cs336_basics.nn.nn_utils import cross_entropy
from cs336_basics.nn.transformer_lm import TransformerLM


TORCH_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML mapping at its top level: {path}")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokens(path: str | Path, dtype: str) -> np.memmap:
    token_path = Path(path).expanduser()
    return np.memmap(token_path, dtype=np.dtype(dtype), mode="r")


def peak_memory_gb(device: torch.device) -> float:
    if device.type == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
    return peak_bytes / (1024**3)


@torch.no_grad()
def validate(tokens: torch.Tensor, targets: torch.Tensor, model: TransformerLM) -> torch.Tensor:
    logits = model(tokens)
    return cross_entropy(logits, targets)


@torch.no_grad()
def validate_full_dataset(validation_dataloader: DataLoader, model: TransformerLM) -> float:
    total_loss = 0.0
    total_tokens = 0

    for validation_sequence, validation_targets in validation_dataloader:
        batch_tokens = validation_targets.numel()
        batch_loss = validate(validation_sequence, validation_targets, model)
        total_loss += batch_loss.item() * batch_tokens
        total_tokens += batch_tokens

    return total_loss / total_tokens
