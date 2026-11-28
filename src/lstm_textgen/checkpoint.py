"""Saving and loading self-contained checkpoints (weights + tokenizer + config)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from lstm_textgen.model import LSTMLanguageModel
from lstm_textgen.tokenizer import BaseTokenizer


def save_checkpoint(
    path: str | Path,
    model: LSTMLanguageModel,
    tokenizer: BaseTokenizer,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    metrics: dict[str, float] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model_state": model.state_dict(),
        "model_hparams": model.hparams,
        "tokenizer": tokenizer.to_dict(),
        "config": config,
        "epoch": epoch,
        "metrics": metrics or {},
    }
    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic: never leave a half-written checkpoint


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[LSTMLanguageModel, BaseTokenizer, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    model = LSTMLanguageModel(**state["model_hparams"])
    model.load_state_dict(state["model_state"])
    model.to(device).eval()
    tokenizer = BaseTokenizer.from_dict(state["tokenizer"])
    return model, tokenizer, state
